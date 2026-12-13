"""CIFAR-10 loading, augmentation and train/validation/test splitting."""

from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import v2

# Per-channel statistics of the CIFAR-10 training images.
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def build_transforms(augment: bool) -> v2.Compose:
    """Return the preprocessing pipeline, with random augmentation if requested."""
    steps = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ]
    if augment:
        # Applied after normalisation so the default fill of 0 is the mean colour.
        steps += [
            v2.RandomHorizontalFlip(),
            v2.RandomAffine(
                degrees=10,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),
                interpolation=v2.InterpolationMode.BILINEAR,
            ),
        ]
    return v2.Compose(steps)


def _limit(dataset: Dataset, max_samples: int | None) -> Dataset:
    """Keep only the first ``max_samples`` items (used for quick smoke runs)."""
    if max_samples is None or max_samples >= len(dataset):
        return dataset
    return Subset(dataset, range(max_samples))


def build_dataloaders(
    data_dir: Path,
    batch_size: int,
    val_fraction: float,
    num_workers: int,
    seed: int,
    max_samples: int | None = None,
) -> tuple[dict[str, DataLoader], list[str]]:
    """Download CIFAR-10 if needed and return the loaders and the class names.

    The validation split is stratified and drawn from the training images. It is
    read through a second, un-augmented view of the data, so validation loss is
    measured on clean images. The official test set is kept for final evaluation.
    """
    augmented = CIFAR10(
        data_dir, train=True, download=True, transform=build_transforms(augment=True)
    )
    clean = CIFAR10(data_dir, train=True, transform=build_transforms(augment=False))
    test = CIFAR10(data_dir, train=False, transform=build_transforms(augment=False))

    train_idx, val_idx = train_test_split(
        range(len(augmented)),
        test_size=val_fraction,
        stratify=augmented.targets,
        random_state=seed,
    )
    datasets = {
        "train": Subset(augmented, train_idx),
        "val": Subset(clean, val_idx),
        "test": test,
    }
    loaders = {
        split: DataLoader(
            _limit(dataset, max_samples),
            batch_size=batch_size,
            shuffle=split == "train",
            # Only the augmented split does enough work per image to need workers.
            num_workers=num_workers if split == "train" else 0,
            persistent_workers=split == "train" and num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed),
        )
        for split, dataset in datasets.items()
    }
    return loaders, augmented.classes
