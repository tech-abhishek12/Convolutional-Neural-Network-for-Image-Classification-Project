"""Training loop with validation monitoring and early stopping."""

import copy
import time

import torch
from torch import nn
from torch.utils.data import DataLoader


class EarlyStopping:
    """Track the best validation loss and signal when it stops improving.

    Training never stops before ``min_epochs``. The weights from the best epoch
    are kept in ``best_state`` so they can be restored afterwards.
    """

    def __init__(self, patience: int, min_epochs: int = 0) -> None:
        self.patience = patience
        self.min_epochs = min_epochs
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.best_state: dict[str, torch.Tensor] | None = None

    def should_stop(self, epoch: int, val_loss: float, model: nn.Module) -> bool:
        """Record this epoch (numbered from 1) and return whether to stop."""
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.best_state = copy.deepcopy(model.state_dict())
        return epoch >= self.min_epochs and epoch - self.best_epoch >= self.patience


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one pass over ``loader`` and return ``(mean loss, accuracy)``.

    The model is updated only when an optimizer is given.
    """
    is_training = optimizer is not None
    model.train(is_training)
    total_loss, correct, seen = 0.0, 0, 0

    with torch.set_grad_enabled(is_training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)

            if is_training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += len(labels)

    return total_loss / seen, correct / seen


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    early_stopping: EarlyStopping,
) -> list[dict[str, float]]:
    """Train ``model``, restore its best weights and return per-epoch history."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.3, patience=2
    )
    history = []

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "learning_rate": current_lr,
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"lr {current_lr:.1e} | {time.perf_counter() - started:.0f}s",
            flush=True,
        )
        if early_stopping.should_stop(epoch, val_loss, model):
            print(f"Early stopping: no improvement for {early_stopping.patience} epochs.")
            break

    if early_stopping.best_state is None:
        raise RuntimeError("Validation loss was never finite; try a lower learning rate.")
    model.load_state_dict(early_stopping.best_state)
    print(
        f"Restored weights from epoch {early_stopping.best_epoch} "
        f"(val loss {early_stopping.best_loss:.4f})."
    )
    return history
