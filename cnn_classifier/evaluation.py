"""Test-set predictions, classification metrics and plots."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Render to files; no display needed.

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#0e3d7e"])


@torch.inference_mode()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(true labels, predicted labels)`` for every image in ``loader``."""
    model.eval()
    labels, predictions = [], []
    for images, batch_labels in loader:
        predictions.append(model(images.to(device)).argmax(dim=1).cpu())
        labels.append(batch_labels)
    return torch.cat(labels).numpy(), torch.cat(predictions).numpy()


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]
) -> tuple[str, dict, np.ndarray]:
    """Return the report as text, the report as a dict, and the confusion matrix."""
    class_ids = list(range(len(class_names)))
    options = {"labels": class_ids, "target_names": class_names, "zero_division": 0}
    return (
        classification_report(y_true, y_pred, digits=4, **options),
        classification_report(y_true, y_pred, output_dict=True, **options),
        confusion_matrix(y_true, y_pred, labels=class_ids),
    )


def plot_history(history: list[dict[str, float]], best_epoch: int, path: Path) -> None:
    """Plot training and validation loss and accuracy per epoch."""
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")

    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split, label, color in (
            ("train", "Training (augmented, dropout on)", TRAIN_COLOR),
            ("val", "Validation", VAL_COLOR),
        ):
            values = [row[f"{split}_{metric}"] for row in history]
            ax.plot(epochs, values, color=color, linewidth=2, label=label)
        ax.axvline(
            best_epoch,
            color=MUTED_COLOR,
            linewidth=1,
            linestyle=":",
            label=f"Best epoch ({best_epoch})",
        )
        ax.set_title(metric.capitalize(), loc="left", color=TEXT_COLOR)
        ax.set_xlabel("Epoch", color=MUTED_COLOR)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.tick_params(colors=MUTED_COLOR, length=0)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.spines[:].set_visible(False)

    axes[0].legend(frameon=False, labelcolor=TEXT_COLOR)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    matrix: np.ndarray, class_names: list[str], path: Path
) -> None:
    """Plot the confusion matrix, coloured by share of each true class."""
    shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    image = ax.imshow(shares, cmap=BLUES, vmin=0, vmax=1)

    for (row, col), count in np.ndenumerate(matrix):
        color = "white" if shares[row, col] > 0.6 else TEXT_COLOR
        ax.text(col, row, str(count), ha="center", va="center", color=color, fontsize=9)

    ticks = range(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=45, ha="right")
    ax.set_yticks(ticks, class_names)
    ax.set_xlabel("Predicted class", color=MUTED_COLOR)
    ax.set_ylabel("True class", color=MUTED_COLOR)
    ax.set_title("Confusion matrix (test images)", loc="left", color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR, length=0)
    ax.spines[:].set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.8, label="Share of true class")
    colorbar.outline.set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)
