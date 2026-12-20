"""Compare head-only training with progressive unfreezing."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from fashion_models import Baseline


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
    for images, labels in loader:
        logits = model(images)
        total_loss += loss_fn(logits, labels).item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
    n = len(data[1])
    return total_loss / n, correct / n


def run_finetuning(
    architecture: str,
    baseline: Baseline,
    train: tuple[Tensor, Tensor],
    validation: tuple[Tensor, Tensor],
    settings: FineTuneSettings,
    unfreeze: bool,
    get_blocks: Callable[[nn.Module, str], tuple[nn.Module, ...]],
) -> tuple[list[EpochResult], list[nn.Module]]:
    """Continue baseline training with matched head-only and thawed runs."""
    backbone = deepcopy(baseline.backbone)
    head = deepcopy(baseline.head)
    blocks = get_blocks(backbone, architecture)
    if unfreeze:
        model = nn.Sequential(backbone, head)
    else:
        # Frozen features are identical across epochs in the control run.
        model = head
        train = baseline.train_features, train[1]
        validation = baseline.val_features, validation[1]

    loss_fn = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(settings.seed)
    loader = DataLoader(
        TensorDataset(*train), batch_size=settings.batch_size, shuffle=True,
        generator=generator,
    )
    history = []
    checkpoints = []
    val_loss, _ = evaluate(model, validation, settings.batch_size)
    for stage in range(1, len(blocks) + 1):
        decay = settings.stage_decay ** (stage - 1)
        groups = [{"params": head.parameters(),
                   "lr": settings.head_lr * decay}]
        if unfreeze:
            blocks[stage - 1].requires_grad_(True)
            groups.append({
                "params": [
                    p for p in backbone.parameters() if p.requires_grad
                ],
                "lr": settings.block_lr * decay,
            })
        # Reset optimizer state for both runs at each new stage.
        optimizer = torch.optim.AdamW(groups)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=settings.plateau_factor, patience=0
        )
        scheduler.step(val_loss)
        trainable = sum(p.numel() for p in model.parameters()
                        if p.requires_grad)
        for epoch in range(1, settings.epochs_per_stage + 1):
            # Keep batch-normalization statistics fixed during fine-tuning.
            backbone.eval()
            head.train()
            rates = [float(group["lr"]) for group in optimizer.param_groups]
            for inputs, labels in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(inputs), labels)
                loss.backward()
                optimizer.step()
            val_loss, accuracy = evaluate(
                model, validation, settings.batch_size
            )
            history.append(EpochResult(
                stage, epoch, val_loss, accuracy, rates[0],
                rates[1] if unfreeze else None, trainable,
            ))
            scheduler.step(val_loss)
        snapshot = deepcopy(model)
        if not unfreeze:
            snapshot = nn.Sequential(deepcopy(backbone), snapshot)
        checkpoints.append(snapshot.eval())
    return history, checkpoints
