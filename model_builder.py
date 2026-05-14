from typing import Tuple

import torch
from torch import nn
from torchvision import models


class TinyVGG(nn.Module):
    """Replicates the TinyVGG architecture from the CNN Explainer paper."""

    def __init__(
        self,
        input_shape: int,
        hidden_units: int,
        output_shape: int,
        image_size: int = 64,
    ) -> None:
        super().__init__()
        self.image_size = image_size

        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        flat_dim = self._infer_flat_dim(input_shape, image_size)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, output_shape),
        )

    def _infer_flat_dim(self, input_shape: int, image_size: int) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, input_shape, image_size, image_size)
            x = self.conv_block_2(self.conv_block_1(dummy))
            return int(x.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))


def build_efficientnet_b0(
    num_classes: int,
    freeze_features: bool = True,
) -> Tuple[nn.Module, "models.efficientnet.EfficientNet_B0_Weights"]:
    """Load a pretrained EfficientNet-B0 and adapt it for `num_classes`.

    Returns the model along with the weights enum so callers can access the
    matching preprocessing transforms (`weights.transforms()`).
    """
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)

    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(in_features=in_features, out_features=num_classes),
    )
    return model, weights
