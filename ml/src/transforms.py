"""Image preprocessing and augmentation pipelines for WasteClassifierAI."""

from __future__ import annotations

from torchvision import transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Return training transforms with spatial and color augmentations."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.05,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Return deterministic validation, test, and inference transforms."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_preprocessing_config() -> dict:
    """Return serializable preprocessing configuration metadata."""
    return {
        "image_size": IMAGE_SIZE,
        "normalization_mean": IMAGENET_MEAN,
        "normalization_std": IMAGENET_STD,
        "train_augmentations": [
            "RandomResizedCrop(224, scale=(0.8, 1.0))",
            "RandomHorizontalFlip(p=0.5)",
            "RandomRotation(degrees=15)",
            "ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05)",
        ],
        "eval_preprocessing": [
            "Resize((224, 224))",
            "ToTensor()",
            "Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
        ],
    }
