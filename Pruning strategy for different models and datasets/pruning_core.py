"""Shared filter pruning and checkpoint rules for the image classifiers."""
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageNet
from torchvision.datasets.imagenet import load_meta_file


def is_depthwise_conv(module):
    return (isinstance(module, nn.Conv2d) and module.in_channels > 1
            and module.groups == module.in_channels)


def convolution_weights(model):
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Conv2d) and not is_depthwise_conv(layer):
            yield name, layer.weight


@torch.no_grad()
def prune_similar_filters(model, threshold_c=0.1, threshold_b=1.0):
    """Count close unordered pairs among live filters, excluding depthwise layers."""
    total = 0
    for name, weight in convolution_weights(model):
        vectors = weight.flatten(1)
        active = torch.where(vectors.abs().sum(1) > 1e-8)[0]
        n = active.numel()
        if n < 2:
            continue

        # pdist lists the strict upper triangle in row-major order. Use the
        # population standard deviation, as in the original np.var calculation.
        distances = torch.pdist(vectors[active], p=2).double()
        cutoff = (distances.mean() - threshold_b * distances.std(unbiased=False)).clamp_min(0)
        pairs = torch.triu_indices(n, n, offset=1, device=weight.device)
        close = pairs[:, distances < cutoff]
        counts = torch.bincount(close.flatten(), minlength=n)
        prune = active[(counts > 0) & (counts > threshold_c * (n - 1))]
        # A layer can consist entirely of close pairs. Keep it intact
        # when applying the proposed mask would erase its last live filters.
        if prune.numel() == n:
            print(f"  Skipping {name}: pruning would remove all {n} live filters")
            continue
        if prune.numel():
            weight.index_fill_(0, prune, 0)
            total += prune.numel()
            print(f"  Pruning {prune.numel()} filters in layer: {name}")
    print(f"  Total filters pruned this epoch: {total}")


class PrunedFilterFreezer:
    """Freeze zero filters and discard their momentum when they are pruned."""

    def __init__(self, model):
        self.masks = {p: None for _, p in convolution_weights(model) if p.requires_grad}
        self.update_masks_after_pruning()
        self.hooks = [
            p.register_hook(lambda grad, p=p: grad * self.masks[p])
            for p in self.masks
        ]

    @torch.no_grad()
    def update_masks_after_pruning(self, optimizer=None):
        # Also rebuild when restoring an earlier checkpoint: its filters may
        # differ from the ones that survived the last epoch.
        for param in self.masks:
            active = param.abs().sum(dim=(1, 2, 3), keepdim=True) > 1e-8
            self.masks[param] = active.expand_as(param)
            param.masked_fill_(~active, 0)
            if optimizer is not None:
                momentum = optimizer.state.get(param, {}).get("momentum_buffer")
                if momentum is not None:
                    momentum.masked_fill_(~active, 0)

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


class BestCheckpoint:
    """Track only the weights produced in this run and this training phase."""

    def __init__(self, path):
        self.path = Path(path)
        self.accuracy = None

    def consider(self, model, accuracy):
        if self.accuracy is None or accuracy > self.accuracy:
            torch.save(model.state_dict(), self.path)
            self.accuracy = accuracy
            print(f"  Saved {self.path}")

    def restore(self, model, device):
        if self.accuracy is not None:
            model.load_state_dict(torch.load(self.path, map_location=device))
            print(f"  Loaded {self.path} (accuracy {self.accuracy:.2f}%)")


def imagenet_split(root, split, transform):
    dataset = ImageNet(root=root, split=split, transform=transform)
    # A partial extraction has local folder IDs. Keep its labels aligned with
    # the 1,000-way classifier by looking up the original WordNet IDs.
    if len(dataset.wnids) < 1000:
        names, _ = load_meta_file(root)
        class_ids = {name: i for i, name in enumerate(sorted(names))}
        mapping = [class_ids[name] for name in dataset.wnids]
        dataset.target_transform = mapping.__getitem__
    return dataset


def _subset(dataset, limit):
    if limit is None or limit >= len(dataset):
        return dataset
    if limit <= 0:
        raise ValueError("Sample limits must be positive")
    # Spread a short run across the split, including class-sorted ImageNet.
    return Subset(dataset, [i * len(dataset) // limit for i in range(limit)])


def make_loaders(train, test, batch_size, workers, max_train_samples=None,
                 max_test_samples=None, persistent=False):
    train = _subset(train, max_train_samples)
    test = _subset(test, max_test_samples)
    options = dict(num_workers=workers, pin_memory=torch.cuda.is_available(),
                   persistent_workers=persistent and workers > 0)
    print(f"Training samples: {len(train)}, evaluation samples: {len(test)}")
    return (DataLoader(train, batch_size=batch_size, shuffle=True, **options),
            DataLoader(test, batch_size=batch_size * 2, shuffle=False, **options))
