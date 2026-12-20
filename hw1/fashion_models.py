"""Train a linear baseline on fixed pretrained image features."""

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
from itertools import cycle
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image, ImageOps
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

from fashion_data import Product


@dataclass
class Baseline:
    """Frozen features and the reference head from a baseline run."""

    backbone: nn.Module
    head: nn.Linear
    accuracy: float
    train_features: Tensor
    val_features: Tensor
    initial_state: dict[str, Tensor]


def load_images(
    archive_path: Path, records: list[Product], image_size: int,
    augment: transforms.Compose | None = None,
) -> Tensor:
    """Decode photos without using class labels."""
    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        ),
    ])
    tensors = []
    with ZipFile(archive_path) as archive:
        for record in records:
            with Image.open(BytesIO(archive.read(record.member))) as image:
                prepared = ImageOps.pad(
                    image.convert("RGB"), (image_size, image_size),
                    color="white",
                )
                if augment is not None:
                    prepared = augment(prepared)
                tensors.append(to_tensor(prepared))
    return torch.stack(tensors)


def load_tensors(
    archive_path: Path, records: list[Product], image_size: int,
    augment: transforms.Compose | None = None,
) -> tuple[Tensor, Tensor]:
    """Decode photos with targets for a known labeled split."""
    labels = [record.label for record in records]
    if any(label is None for label in labels):
        raise ValueError("This split contains hidden labels")
    images = load_images(archive_path, records, image_size, augment)
    return images, torch.tensor(labels)


@torch.no_grad()
def extract_features(
    backbone: nn.Module, images: Tensor, batch_size: int
) -> Tensor:
    """Extract fixed features once instead of repeating work every epoch."""
    return torch.cat([backbone(batch) for batch in images.split(batch_size)])


def fit_baseline(
    name: str,
    train: tuple[Tensor, Tensor],
    validation: tuple[Tensor, Tensor],
    num_classes: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    build_extractor: Callable[[str], tuple[nn.Module, int]],
) -> Baseline:
    """Train only the classification head; report validation accuracy."""
    torch.manual_seed(seed)
    backbone, feature_dim = build_extractor(name)
    train_features = extract_features(backbone, train[0], batch_size)
    val_features = extract_features(backbone, validation[0], batch_size)

    head = nn.Linear(feature_dim, num_classes)
    initial_state = deepcopy(head.state_dict())
    train_head(
        head, [(train_features, epochs)], train[1], batch_size,
        learning_rate, seed,
    )
    accuracy = score_head(head, val_features, validation[1])
    return Baseline(
        backbone, head, accuracy, train_features, val_features, initial_state
    )


def score_head(
    head: nn.Linear, validation_features: Tensor, labels: Tensor
) -> float:
    """Evaluate the same fixed validation photos in every experiment."""
    head.eval()
    with torch.no_grad():
        predictions = head(validation_features).argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def train_head(
    head: nn.Linear,
    feature_stages: Iterable[tuple[Tensor, int]],
    labels: Tensor,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
    """Train one head continuously while switching feature sources."""
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    head.train()
    for features, epochs in feature_stages:
        loader = DataLoader(
            TensorDataset(features, labels), batch_size=batch_size,
            shuffle=True, generator=generator,
        )
        for _ in range(epochs):
            for batch, targets in loader:
                optimizer.zero_grad()
                loss = loss_fn(head(batch), targets)
                loss.backward()
                optimizer.step()


def augmented_features(
    backbone: nn.Module,
    archive_path: Path,
    records: list[Product],
    image_size: int,
    batch_size: int,
    settings: tuple[int, float, float],
    seed: int,
) -> Tensor:
    """Build one reproducible augmented view per training image."""
    degrees, brightness, flip_chance = settings
    augment = transforms.Compose([
        transforms.RandomHorizontalFlip(p=flip_chance),
        transforms.RandomRotation(degrees=degrees, fill=(255, 255, 255)),
        transforms.ColorJitter(brightness=brightness, contrast=brightness),
    ])
    # Keep augmentation randomness separate from the training loop.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        images = load_images(archive_path, records, image_size, augment)
    return extract_features(backbone, images, batch_size)


def continue_head(
    initial_head: nn.Linear,
    training: tuple[Tensor, Tensor],
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    pseudo: tuple[Tensor, Tensor] | None = None,
    pseudo_weight: float = 0.35,
) -> nn.Linear:
    """Train matching labeled batches with an optional pseudo-label loss."""
    head = deepcopy(initial_head).train()
    head.requires_grad_(True)
    optim = torch.optim.AdamW(head.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(*training), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    extra = None
    if pseudo is not None and len(pseudo[1]):
        extra = DataLoader(
            TensorDataset(*pseudo), batch_size=batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(seed + 1),
        )
    for _ in range(epochs):
        # Repeat pseudo-batches to match the number of labeled updates.
        extras = cycle(extra) if extra is not None else None
        for features, labels in loader:
            optim.zero_grad()
            loss = loss_fn(head(features), labels)
            if extras is not None:
                images, predictions = next(extras)
                loss += pseudo_weight * loss_fn(head(images), predictions)
            loss.backward()
            optim.step()
    return head.eval()
