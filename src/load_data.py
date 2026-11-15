from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Optional

from PIL import Image
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

# All 62 classes in folder-name order: 0–9, A_caps–Z_caps, a–z
CLASSES: list[str] = (
    [str(i) for i in range(10)]
    + [f"{c}_caps" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    + list("abcdefghijklmnopqrstuvwxyz")
)
NUM_CLASSES: int = len(CLASSES)
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}


def class_display_name(class_name: str) -> str:
    """Folder name → printable label (A_caps → A)."""
    if class_name.endswith("_caps"):
        return class_name[0]
    return class_name


DATA_ROOT: Path = (
    Path(__file__).resolve().parents[1]
    / "dataset"
    / "augmented_images"
    / "augmented_images1"
)

Transform = Callable[[Image.Image], Tensor]

IMAGE_SIZE: int = 64

# Keep images as (1, H, W) for the CNN — do not flatten.
train_transform: Transform = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
    ]
)

eval_transform: Transform = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ]
)

# Back-compat alias used by older imports.
transform = train_transform


class CharacterDataset(Dataset[tuple[Tensor, int]]):
    def __init__(
        self,
        root: Path = DATA_ROOT,
        transform: Optional[Transform] = train_transform,
    ) -> None:
        self.root: Path = root
        self.transform: Optional[Transform] = transform
        self.samples: list[tuple[Path, int]] = []

        for class_name in CLASSES:
            folder = root / class_name
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing class folder: {folder}")
            label = CLASS_TO_IDX[class_name]
            for path in sorted(folder.glob("*.png")):
                self.samples.append((path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


# Back-compat alias
DigitDataset = CharacterDataset


def load_data(
    batch_size: int = 32,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[DataLoader[tuple[Tensor, Tensor]], DataLoader[tuple[Tensor, Tensor]]]:
    """Load all 62 classes (0–9, A–Z, a–z) from augmented_images1."""
    train_dataset = CharacterDataset(transform=train_transform)
    test_dataset = CharacterDataset(transform=eval_transform)

    n = len(train_dataset)
    train_size = int(n * train_ratio)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(n, generator=generator).tolist()
    train_idx = indices[:train_size]
    test_idx = indices[train_size:]

    train_ds: Subset[tuple[Tensor, int]] = Subset(train_dataset, train_idx)
    test_ds: Subset[tuple[Tensor, int]] = Subset(test_dataset, test_idx)

    train_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True
    )
    test_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False
    )
    return train_loader, test_loader
