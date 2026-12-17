# vgg16_full_pruning_pipeline.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import argparse
import math
import sys
from pathlib import Path

# Allow direct invocation of this script from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pruning_core import (
    BestCheckpoint, PrunedFilterFreezer, make_loaders, prune_similar_filters,
)


# ----------------------------
# 1. VGG16 with BatchNorm (CIFAR version)
# ----------------------------
class VGG16(nn.Module):
    def __init__(self, num_classes=10):
        super(VGG16, self).__init__()
        cfg = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M']
        layers = []
        in_channels = 3
        for v in cfg:
            if v == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                in_channels = v
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(4096, num_classes),
        )
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("VGG16 evaluation loss is not finite. Check the learning rate and checkpoint.")
        total_loss += loss.item()
        _, pred = outputs.max(1)
        total += targets.size(0)
        correct += pred.eq(targets).sum().item()
    acc = 100. * correct / total
    return total_loss / len(dataloader), acc


# ----------------------------
# 5. Structured Pruning Ratio (by filter removal)
# ----------------------------
def count_pruned_ratio(model, input_size=(3, 32, 32)):
    model.eval()
    total_params_original = 0
    total_params_pruned = 0
    total_flops_original = 0
    total_flops_pruned = 0
    info_per_layer = []

    modules = list(model.modules())
    conv_layers = [(i, m) for i, m in enumerate(modules) if isinstance(m, nn.Conv2d)]
    current_in_channels = input_size[0]

    for idx, (layer_idx, conv) in enumerate(conv_layers):
        weight = conv.weight.data
        out_channels_orig = weight.shape[0]
        in_channels_orig = weight.shape[1]
        kH, kW = weight.shape[2], weight.shape[3]

        is_filter_zero = (weight.abs().sum(dim=(1, 2, 3)) == 0)
        num_pruned_filters = is_filter_zero.sum().item()
        num_remaining_filters = out_channels_orig - num_pruned_filters
        effective_in_channels = current_in_channels

        params_orig = out_channels_orig * effective_in_channels * kH * kW
        params_pruned = num_remaining_filters * effective_in_channels * kH * kW
        flops_orig = out_channels_orig * effective_in_channels * kH * kW
        flops_pruned = num_remaining_filters * effective_in_channels * kH * kW

        total_params_original += params_orig
        total_params_pruned += params_pruned
        total_flops_original += flops_orig
        total_flops_pruned += flops_pruned

        info_per_layer.append({
            'layer': f'conv{idx+1}',
            'out_channels_orig': out_channels_orig,
            'pruned_filters': num_pruned_filters,
            'pruned_ratio': num_pruned_filters / out_channels_orig if out_channels_orig > 0 else 0,
        })

        current_in_channels = num_remaining_filters

    param_reduction = (1 - total_params_pruned / total_params_original) * 100 if total_params_original > 0 else 0
    flops_reduction = (1 - total_flops_pruned / total_flops_original) * 100 if total_flops_original > 0 else 0

    return {
        'total_params_original': total_params_original,
        'total_params_pruned': total_params_pruned,
        'param_reduction_percent': param_reduction,
        'total_flops_original': total_flops_original,
        'total_flops_pruned': total_flops_pruned,
        'flops_reduction_percent': flops_reduction,
        'layers_detail': info_per_layer,
    }


# ----------------------------
# 6. Element-wise Zero Weight Counter (as requested)
# ----------------------------
def count_zero_weights_in_conv_layers(model):
    """
    统计所有卷积层中权重值严格等于 0 的元素数量及占比。
    """
    zero_count = 0
    total_count = 0
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            param = module.weight
            zero_count += torch.sum(param == 0).item()
            total_count += param.numel()
    zero_percentage = 100 * zero_count / total_count if total_count > 0 else 0
    print(f"Total convolution weights: {total_count}, Zero weights: {zero_count}, Percentage: {zero_percentage:.2f}%")
    return zero_count, total_count, zero_percentage


# ----------------------------
# 7. Data Loaders
# ----------------------------
def get_dataloaders(dataset='cifar10', batch_size=128, num_workers=4,
                    max_train_samples=None, max_test_samples=None):
    if dataset == 'cifar10':
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        num_classes = 10
        trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]))
        testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]))
    else:
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        num_classes = 100
        trainset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]))
        testset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]))

    trainloader, testloader = make_loaders(
        trainset, testset, batch_size, num_workers, max_train_samples, max_test_samples
    )
    return trainloader, testloader, num_classes


# ----------------------------
# 8. Main Training Pipeline
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'])
    parser.add_argument('--pretrain_epochs', type=int, default=100)
    parser.add_argument('--pretrain_lr', type=float, default=0.01,
                        help='Initial SGD learning rate for pretraining (default 0.01)')
    parser.add_argument('--prune_start', type=int, default=100)
    parser.add_argument('--prune_end', type=int, default=150)
    parser.add_argument('--finetune_epochs', type=int, default=50)
    parser.add_argument('--threshold_c', type=float, default=0.1)
    parser.add_argument('--threshold_b', type=float, default=1.0)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max_train_samples', type=int, help='Optional training subset size')
    parser.add_argument('--max_test_samples', type=int, help='Optional evaluation subset size')
    args = parser.parse_args()
    if not math.isfinite(args.pretrain_lr) or args.pretrain_lr <= 0:
        parser.error("--pretrain_lr must be positive and finite")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    trainloader, testloader, num_classes = get_dataloaders(
        args.dataset, args.batch_size, args.workers, args.max_train_samples, args.max_test_samples
    )

    # Model
    model = VGG16(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()

    # === Phase 1: Pre-training ===
    print(f"\n=== Phase 1: Pre-training (Epochs 0-{args.pretrain_epochs}) ===")
    print(f"Initial pretraining learning rate: {args.pretrain_lr}")
    optimizer = optim.SGD(model.parameters(), lr=args.pretrain_lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.pretrain_epochs)

    pretrained = BestCheckpoint(f'vgg16_{args.dataset}_pretrained_best.pth')
    for epoch in range(args.pretrain_epochs):
        model.train()
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("VGG16 pretraining loss is not finite. Try a smaller --pretrain_lr.")
            loss.backward()
            optimizer.step()
        scheduler.step()
        _, test_acc = evaluate(model, testloader, criterion, device)
        pretrained.consider(model, test_acc)
        print(f"[Pretrain] Epoch {epoch+1}, Test Acc: {test_acc:.2f}%")

    pretrained.restore(model, device)

    # === Initialize Freezer BEFORE pruning ===
    freezer = PrunedFilterFreezer(model)

    # === Phase 2: Pruning with Freezing ===
    print(f"\n=== Phase 2: Pruning with Frozen Pruned Filters (Epochs {args.prune_start}-{args.prune_end}) ===")
    optimizer = optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.prune_end - args.prune_start)

    pruned = BestCheckpoint(f'vgg16_{args.dataset}_pruned_best.pth')
    for epoch in range(args.prune_start, args.prune_end):
        model.train()
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Prune
        prune_similar_filters(model, threshold_c=args.threshold_c, threshold_b=args.threshold_b)
        # Freeze newly pruned filters
        freezer.update_masks_after_pruning(optimizer)

        # Evaluate
        _, test_acc = evaluate(model, testloader, criterion, device)
        # Structured pruning rate (filter-level)
        stats = count_pruned_ratio(model, input_size=(3, 32, 32))
        prune_rate = stats['param_reduction_percent']
        # ✅ Element-wise zero count (as requested)
        zero_count, total_count, zero_pct = count_zero_weights_in_conv_layers(model)

        pruned.consider(model, test_acc)

        print(f"[Pruning] Epoch {epoch+1}, Test Acc: {test_acc:.2f}%, "
              f"Structural Prune Rate: {prune_rate:.2f}%, "
              f"Weight Zero %: {zero_pct:.2f}%")

    pruned.restore(model, device)
    freezer.update_masks_after_pruning()

    # === Phase 3: Fine-tuning (already frozen) ===
    print(f"\n=== Phase 3: Fine-tuning (Pruned Filters Frozen) ===")
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.finetune_epochs)

    finetuned = BestCheckpoint(f'vgg16_{args.dataset}_finetuned_best.pth')
    for epoch in range(args.finetune_epochs):
        model.train()
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        scheduler.step()
        _, test_acc = evaluate(model, testloader, criterion, device)
        finetuned.consider(model, test_acc)
        print(f"[Finetune] Epoch {epoch+1}, Test Acc: {test_acc:.2f}%")

    finetuned.restore(model, device)

    print("\n📊 Final Structured Pruning Statistics:")
    stats = count_pruned_ratio(model, input_size=(3, 32, 32))
    print(f"  Original Params: {stats['total_params_original'] / 1e6:.2f} M")
    print(f"  Pruned Params:   {stats['total_params_pruned'] / 1e6:.2f} M")
    print(f"  Param Reduction: {stats['param_reduction_percent']:.2f}%")
    print(f"  FLOPs Reduction: {stats['flops_reduction_percent']:.2f}%")

    print("\n🔍 Final Element-wise Zero Statistics:")
    count_zero_weights_in_conv_layers(model)

    # Cleanup
    freezer.remove_hooks()


if __name__ == '__main__':
    main()
