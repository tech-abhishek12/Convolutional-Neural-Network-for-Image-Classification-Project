"""CNN architecture."""

from collections.abc import Sequence

import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Convolution -> batch norm -> ReLU -> 2x2 max pooling (halves height and width)."""
    return nn.Sequential(
        # Batch norm has its own offset, so the convolution bias would be redundant.
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class ImageCNN(nn.Module):
    """Stack of convolutional blocks followed by a fully connected classifier.

    The forward pass returns raw logits, as ``nn.CrossEntropyLoss`` expects.
    """

    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 3,
        image_size: int = 32,
        channels: Sequence[int] = (64, 128, 256, 512),
        hidden_units: int = 256,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        widths = [in_channels, *channels]
        self.features = nn.Sequential(
            *(conv_block(w_in, w_out) for w_in, w_out in zip(widths, widths[1:]))
        )
        final_size = image_size // 2 ** len(channels)
        if final_size < 1:
            raise ValueError(
                f"{len(channels)} pooling layers is too many for {image_size}px images"
            )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1] * final_size**2, hidden_units),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))
