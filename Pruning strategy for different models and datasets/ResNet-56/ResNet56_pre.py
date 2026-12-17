"""Pretrain a CIFAR checkpoint for ResNet56.py."""
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from ResNet56 import ResNet56


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['cifar10', 'cifar100'], default='cifar10')
    parser.add_argument('--epochs', type=int, default=160)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--max_train_samples', type=int, help='Limit training to the first N samples')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.max_train_samples is not None and args.max_train_samples < 1):
        parser.error('Epoch, batch and sample counts must be positive.')

    if args.dataset == 'cifar10':
        dataset = datasets.CIFAR10
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    else:
        dataset = datasets.CIFAR100
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    trainset = dataset(root='./data', train=True, download=True, transform=transform)
    num_classes = len(trainset.classes)
    if args.max_train_samples is not None:
        trainset = Subset(trainset, range(min(args.max_train_samples, len(trainset))))
    trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'{args.dataset} on {device}, {len(trainset)} samples, {len(trainloader)} batches per epoch')
    model = ResNet56(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(1, args.epochs + 1):
        for x, y in trainloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()
        print(f'Epoch {epoch}/{args.epochs}, last batch loss {loss.item():.4f}')
        if epoch % 40 == 0 or epoch == args.epochs:
            path = f'resnet56_{args.dataset}_epoch{epoch}.pth'
            torch.save(model.state_dict(), path)
            print(f'Saved {path}')


if __name__ == '__main__':
    main()
