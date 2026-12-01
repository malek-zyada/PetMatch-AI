"""Day 3: data pipeline (transforms, train/val/test split, DataLoaders)."""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

# ImageNet statistics, required for pretrained models (used from Day 5)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def get_transforms(train: bool):
    """Augmentation for training, plain resize for validation and test."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_dataloaders(data_dir="data", batch_size=32, val_fraction=0.2,
                    num_workers=2, seed=42):
    """Return train_loader, val_loader, test_loader, class_names."""
    # Two copies of trainval: one with augmentation, one without.
    train_full = OxfordIIITPet(data_dir, split="trainval", target_types="category",
                               transform=get_transforms(train=True), download=True)
    val_full = OxfordIIITPet(data_dir, split="trainval", target_types="category",
                             transform=get_transforms(train=False), download=True)
    test_set = OxfordIIITPet(data_dir, split="test", target_types="category",
                             transform=get_transforms(train=False), download=True)

    # Same shuffled indices for both, so train and val never overlap.
    n = len(train_full)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_val = int(n * val_fraction)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader, train_full.classes


if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    images, labels = next(iter(train_loader))
    print(f"train batches: {len(train_loader)}, val: {len(val_loader)}, test: {len(test_loader)}")
    print(f"batch images shape: {tuple(images.shape)}")   # (32, 3, 224, 224)
    print(f"batch labels shape: {tuple(labels.shape)}")
    print(f"classes: {len(classes)}")
