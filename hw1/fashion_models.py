"""Prepare photographs and continue full-model training."""

from copy import deepcopy
from io import BytesIO
from itertools import cycle
from pathlib import Path
from zipfile import ZipFile

import torch
from fashion_data import Product
from PIL import Image, ImageOps
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms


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


def make_augmentation(
    settings: tuple[int, float, float],
) -> transforms.Compose:
    """Build the existing photo transformations."""
    degrees, brightness, flip_chance = settings
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=flip_chance),
        transforms.RandomRotation(degrees=degrees, fill=(255, 255, 255)),
        transforms.ColorJitter(brightness=brightness, contrast=brightness),
    ])


def continue_full_model(
    initial: nn.Sequential,
    training: tuple[Tensor, Tensor],
    validation: tuple[Tensor, Tensor],
    epochs: int,
    batch_size: int,
    head_lr: float,
    block_lr: float,
    seed: int,
    device: torch.device,
    pseudo: tuple[Tensor, Tensor] | None = None,
    pseudo_weight: float = 0.35,
) -> tuple[nn.Sequential, float]:
    """Continue all parameters from the same pretrained checkpoint."""
    model = deepcopy(initial).to(
        device, memory_format=torch.channels_last,
    ).requires_grad_(True).train()
    backbone, head = model
    optimizer = torch.optim.AdamW([
        {"params": head.parameters(), "lr": head_lr},
        {"params": backbone.parameters(), "lr": block_lr},
    ])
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
    for epoch in range(epochs):
        torch.manual_seed(seed + epoch)
        extras = cycle(extra) if extra is not None else None
        for images, labels in loader:
            images = images.to(device, memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels.to(device))
            if extras is not None:
                inputs, targets = next(extras)
                inputs = inputs.to(device, memory_format=torch.channels_last)
                loss += pseudo_weight * loss_fn(
                    model(inputs), targets.to(device),
                )
            loss.backward()
            optimizer.step()
    model.cpu().eval()
    with torch.no_grad():
        predictions = torch.cat([
            model(batch).argmax(1)
            for batch in validation[0].split(batch_size)
        ])
    accuracy = float(predictions.eq(validation[1]).double().mean())
    return model, accuracy
