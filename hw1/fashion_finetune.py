"""Train completely unfrozen image classification models."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class EpochResult:
    """Validation metrics and learning rates used during one epoch."""

    stage: int
    epoch: int
    loss: float
    accuracy: float
    head_lr: float
    block_lr: float | None
    trainable: int


@dataclass(frozen=True)
class FineTuneSettings:
    """Shared settings for the control and unfreezing runs."""

    epochs_per_stage: int
    batch_size: int
    head_lr: float
    block_lr: float
    stage_decay: float
    plateau_factor: float
    seed: int


@torch.no_grad()
def evaluate(
    model: nn.Module, data: tuple[Tensor, Tensor], batch_size: int
) -> tuple[float, float]:
    """Return cross-entropy and accuracy without modifying model weights."""
    model.eval()
    loader = DataLoader(TensorDataset(*data), batch_size=batch_size)
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    correct = 0
    device = next(model.parameters()).device
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += loss_fn(logits, labels).item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
    n = len(data[1])
    return total_loss / n, correct / n


def run_full_finetuning(
    model: nn.Sequential,
    epoch_data: Callable[[int], tuple[Tensor, Tensor]],
    validation: tuple[Tensor, Tensor],
    settings: FineTuneSettings,
    device: torch.device,
    checkpoint: Path,
    run_signature: str,
) -> list[EpochResult]:
    """Train every parameter and resume from the last completed epoch."""
    model.to(device, memory_format=torch.channels_last).requires_grad_(True)
    backbone, head = model
    optimizer = torch.optim.AdamW([
        {"params": head.parameters(), "lr": settings.head_lr},
        {"params": backbone.parameters(), "lr": settings.block_lr},
    ])
    parameters = tuple(model.parameters())
    optimized = [
        p for group in optimizer.param_groups for p in group["params"]
    ]
    if not all(p.requires_grad for p in parameters) or (
        len(optimized) != len(parameters)
        or {id(p) for p in optimized} != {id(p) for p in parameters}
    ):
        raise RuntimeError("The optimizer must cover every model parameter")
    trainable = sum(p.numel() for p in parameters)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=settings.plateau_factor, patience=0
    )
    loss_fn = nn.CrossEntropyLoss()
    history = []
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != run_signature:
            raise ValueError(f"Experiment settings mismatch in {checkpoint}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = [EpochResult(**row) for row in state["history"]]

    epochs = 2 * settings.epochs_per_stage
    for index in range(len(history), epochs):
        started = perf_counter()
        stage, epoch = divmod(index, settings.epochs_per_stage)
        if index == settings.epochs_per_stage:
            # Keep the trained weights and optimizer state at the switch.
            for group in optimizer.param_groups:
                group["lr"] *= settings.stage_decay
        torch.manual_seed(settings.seed + index)
        loader = DataLoader(
            TensorDataset(*epoch_data(index)), batch_size=settings.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(settings.seed + index),
        )
        model.train()
        rates = [float(group["lr"]) for group in optimizer.param_groups]
        for batch, (images, labels) in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            images = images.to(device, memory_format=torch.channels_last)
            loss = loss_fn(model(images), labels.to(device))
            loss.backward()
            if batch == 0 and any(p.grad is None for p in parameters):
                raise RuntimeError("A model parameter received no gradient")
            optimizer.step()

        loss, accuracy = evaluate(model, validation, settings.batch_size)
        history.append(EpochResult(
            stage + 1, epoch + 1, loss, accuracy, *rates, trainable
        ))
        scheduler.step(loss)
        state = {
            "signature": run_signature,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": [asdict(row) for row in history],
        }
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=checkpoint.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            torch.save(state, temporary)
            temporary.replace(checkpoint)
        finally:
            temporary.unlink(missing_ok=True)
        print(
            f"{checkpoint.stem} | {index + 1}/{epochs} | "
            f"val={accuracy:.4f} | {perf_counter() - started:.1f} s",
            flush=True,
        )
    model.eval()
    return history
