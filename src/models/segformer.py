"""SegFormer-B2 with an ImageNet-pretrained MiT-B2 encoder."""

from typing import Any

import segmentation_models_pytorch as smp
from torch import nn


def build_segformer(classes: int, settings: dict[str, Any]) -> nn.Module:
    return smp.Segformer(
        encoder_name=str(settings.get("encoder_name", "mit_b2")),
        encoder_weights=settings.get("encoder_weights", "imagenet"),
        in_channels=3,
        classes=classes,
    )
