
import os
from pathlib import Path
from typing import List, Tuple, Optional, Callable

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

NUM_WORKERS = os.cpu_count()

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_train_transform(
    image_size: int = 64,
    augment: str = "trivial",
) -> transforms.Compose:
    """Train-time transform.

    augment:
      * "trivial" — TrivialAugmentWide (strong; good for larger datasets)
      * "light"   — RandomHorizontalFlip only (better for small datasets
                    where heavy aug causes the model to oscillate)
      * "none"    — no augmentation
    """
    base = [transforms.Resize((image_size, image_size))]
    if augment == "trivial":
        base.append(transforms.TrivialAugmentWide(num_magnitude_bins=31))
    elif augment == "light":
        base.append(transforms.RandomHorizontalFlip(p=0.5))
    elif augment == "none":
        pass
    else:
        raise ValueError(f"Unknown augment mode: {augment}")
    base.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(base)


def build_eval_transform(image_size: int = 64) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class ImageFolderDataset(Dataset):
    """Custom image dataset that walks a directory of class subfolders.

    Equivalent in spirit to torchvision.datasets.ImageFolder but written from
    scratch — it does not subclass or call ImageFolder. Each item is a tuple
    of (transformed_image_tensor, integer_label).
    """

    IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        self.transform = transform
        self.classes: List[str] = sorted(
            entry.name for entry in self.root.iterdir() if entry.is_dir()
        )
        if not self.classes:
            raise RuntimeError(f"No class subfolders under {self.root}")

        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

        samples: List[Tuple[Path, int]] = []
        for cls_name in self.classes:
            cls_dir = self.root / cls_name
            for path in sorted(cls_dir.iterdir()):
                if path.suffix.lower() in self.IMG_EXTENSIONS:
                    samples.append((path, self.class_to_idx[cls_name]))
        if not samples:
            raise RuntimeError(f"No images found under {self.root}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def load_image(self, index: int) -> Image.Image:
        path, _ = self.samples[index]
        return Image.open(path).convert("RGB")

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img = self.load_image(index)
        _, label = self.samples[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def create_dataloaders(
    train_dir: str,
    test_dir: str,
    transform: Optional[transforms.Compose] = None,
    batch_size: int = 32,
    num_workers: int = NUM_WORKERS,
    train_transform: Optional[transforms.Compose] = None,
    test_transform: Optional[transforms.Compose] = None,
    use_custom_dataset: bool = False,
):
    """Create train/test DataLoaders.

    If `train_transform`/`test_transform` are not provided, falls back to
    `transform` for both (kept for backwards compatibility with train.py).
    """
    train_tf = train_transform or transform
    test_tf = test_transform or transform

    if use_custom_dataset:
        train_data = ImageFolderDataset(train_dir, transform=train_tf)
        test_data = ImageFolderDataset(test_dir, transform=test_tf)
        class_names = train_data.classes
    else:
        train_data = datasets.ImageFolder(train_dir, transform=train_tf)
        test_data = datasets.ImageFolder(test_dir, transform=test_tf)
        class_names = train_data.classes

    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_dataloader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_dataloader, test_dataloader, class_names
