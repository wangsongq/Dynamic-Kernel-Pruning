# efficientnet_b0_pruning.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import argparse
import sys
from pathlib import Path

# Allow direct invocation of this script from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pruning_core import (
    BestCheckpoint, PrunedFilterFreezer, make_loaders, prune_similar_filters, imagenet_split, is_depthwise_conv,
)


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
        total_loss += loss.item()
        _, pred = outputs.max(1)
        total += targets.size(0)
        correct += pred.eq(targets).sum().item()
    acc = 100. * correct / total
    return total_loss / len(dataloader), acc


# ----------------------------
# Structured Pruning Ratio
# ----------------------------
def count_pruned_ratio(model, input_size=(3, 32, 32)):
    model.eval()
    total_params_original = 0
    total_params_pruned = 0
    current_in_channels = input_size[0]

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            if is_depthwise_conv(module):
                continue

            weight = module.weight.data
            out_channels_orig = weight.shape[0]
            in_channels_orig = weight.shape[1]
            kH, kW = weight.shape[2], weight.shape[3]

            is_filter_zero = (weight.abs().sum(dim=(1, 2, 3)) == 0)
            num_pruned_filters = is_filter_zero.sum().item()
            num_remaining_filters = out_channels_orig - num_pruned_filters
            effective_in_channels = current_in_channels

            params_orig = out_channels_orig * effective_in_channels * kH * kW
            params_pruned = num_remaining_filters * effective_in_channels * kH * kW

            total_params_original += params_orig
            total_params_pruned += params_pruned

            current_in_channels = num_remaining_filters

    param_reduction = (1 - total_params_pruned / total_params_original) * 100 if total_params_original > 0 else 0
    return {'param_reduction_percent': param_reduction}


# ----------------------------
# Zero Weight Counter
# ----------------------------
def count_zero_weights_in_conv_layers(model):
    zero_count = 0
    total_count = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            param = module.weight
            zero_count += torch.sum(param == 0).item()
            total_count += param.numel()
    zero_percentage = 100 * zero_count / total_count if total_count > 0 else 0
    print(f"Total convolution weights: {total_count}, Zero weights: {zero_count}, Percentage: {zero_percentage:.2f}%")
    return zero_count, total_count, zero_percentage


# ----------------------------
# Data Loaders
# ----------------------------
def get_dataloaders(dataset, data_dir=None, batch_size=128, num_workers=4,
                    max_train_samples=None, max_test_samples=None):
    if dataset == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
        testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
        num_classes = 10
        input_size = 32

    elif dataset == 'imagenet':
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        val_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])
        trainset = imagenet_split(root=data_dir, split='train', transform=train_transform)
        testset = imagenet_split(root=data_dir, split='val', transform=val_transform)
        num_classes = 1000
        input_size = 224

    else:
        raise ValueError("dataset must be 'cifar10' or 'imagenet'")

    trainloader, testloader = make_loaders(
        trainset, testset, batch_size, num_workers, max_train_samples, max_test_samples
    )
    return trainloader, testloader, num_classes, input_size


# ----------------------------
# Main Function
# ----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'imagenet'])
    parser.add_argument('--data', type=str, default=None, help='Path to ImageNet (required for imagenet)')
    parser.add_argument('--pretrain_epochs', type=int, default=100)
    parser.add_argument('--prune_epochs', type=int, default=50)
    parser.add_argument('--finetune_epochs', type=int, default=50)
    parser.add_argument('--threshold_c', type=float, default=0.1)
    parser.add_argument('--threshold_b', type=float, default=1.0)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max_train_samples', type=int, help='Optional training subset size')
    parser.add_argument('--max_test_samples', type=int, help='Optional evaluation subset size')
    args = parser.parse_args()

    if args.dataset == 'imagenet' and args.data is None:
        raise ValueError("--data is required for ImageNet")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    print(f"Loading {args.dataset}...")
    train_loader, test_loader, num_classes, input_size = get_dataloaders(
        args.dataset, args.data, args.batch_size, args.workers,
        args.max_train_samples, args.max_test_samples
    )

    # Model
    if args.dataset == 'cifar10':
        # Load torchvision EfficientNet-B0 and modify for CIFAR-10
        model = torchvision.models.efficientnet_b0(weights=None)
        # Replace first conv to accept 32x32 without stride
        model.features[0][0] = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
        # Replace classifier
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:  # ImageNet
        model = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")
        if num_classes != 1000:
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss().to(device)

    # === Phase 1: Pre-training (CIFAR-10) ===
    if args.dataset == 'cifar10':
        print(f"\n=== Phase 1: Pre-training ({args.pretrain_epochs} epochs) ===")
        lr = 0.05
        wd = 1e-5

        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.pretrain_epochs)

        pretrained = BestCheckpoint(f'efficientnet_b0_{args.dataset}_pretrained_best.pth')
        for epoch in range(args.pretrain_epochs):
            model.train()
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
            scheduler.step()

            _, test_acc = evaluate(model, test_loader, criterion, device)
            pretrained.consider(model, test_acc)
            print(f"[Pretrain] Epoch {epoch+1}, Test Acc: {test_acc:.2f}%")

        pretrained.restore(model, device)
    else:
        # Evaluate pretrained ImageNet model
        _, init_acc = evaluate(model, test_loader, criterion, device)
        print(f"Initial ImageNet Accuracy: {init_acc:.2f}%")
        torch.save(model.state_dict(), f'efficientnet_b0_{args.dataset}_pretrained_best.pth')

    # === Phase 2: Pruning ===
    print(f"\n=== Phase 2: Pruning ({args.prune_epochs} epochs) ===")
    freezer = PrunedFilterFreezer(model)

    if args.dataset == 'cifar10':
        lr_prune = 0.005
    else:
        lr_prune = 1e-4

    optimizer = optim.SGD(model.parameters(), lr=lr_prune, momentum=0.9, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.prune_epochs)

    pruned = BestCheckpoint(f'efficientnet_b0_{args.dataset}_pruned_best.pth')
    for epoch in range(args.prune_epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        scheduler.step()

        prune_similar_filters(model, threshold_c=args.threshold_c, threshold_b=args.threshold_b)
        freezer.update_masks_after_pruning(optimizer)

        _, test_acc = evaluate(model, test_loader, criterion, device)
        stats = count_pruned_ratio(model, input_size=(3, input_size, input_size))
        prune_rate = stats['param_reduction_percent']
        zero_count, total_count, zero_pct = count_zero_weights_in_conv_layers(model)

        pruned.consider(model, test_acc)

        print(f"[Pruning] Epoch {epoch+1}/{args.prune_epochs}, "
              f"Test Acc: {test_acc:.2f}%, "
              f"Structural Prune: {prune_rate:.2f}%, "
              f"Weight Zero %: {zero_pct:.2f}%")

    pruned.restore(model, device)
    freezer.update_masks_after_pruning()

    # === Phase 3: Fine-tuning ===
    print(f"\n=== Phase 3: Fine-tuning ({args.finetune_epochs} epochs) ===")
    if args.dataset == 'cifar10':
        lr_finetune = 0.001
    else:
        lr_finetune = 1e-5

    optimizer = optim.SGD(model.parameters(), lr=lr_finetune, momentum=0.9, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.finetune_epochs)

    finetuned = BestCheckpoint(f'efficientnet_b0_{args.dataset}_finetuned_best.pth')
    for epoch in range(args.finetune_epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        scheduler.step()

        _, test_acc = evaluate(model, test_loader, criterion, device)
        finetuned.consider(model, test_acc)

        print(f"[Finetune] Epoch {epoch+1}/{args.finetune_epochs}, Test Acc: {test_acc:.2f}%")

    finetuned.restore(model, device)

    print("\n📊 Final Structured Pruning:")
    stats = count_pruned_ratio(model, input_size=(3, input_size, input_size))
    print(f"  Param Reduction: {stats['param_reduction_percent']:.2f}%")

    print("\n🔍 Final Zero Weight Stats:")
    count_zero_weights_in_conv_layers(model)

    freezer.remove_hooks()
    print("\n🎉 EfficientNet-B0 pruning pipeline completed!")


if __name__ == '__main__':
    main()
