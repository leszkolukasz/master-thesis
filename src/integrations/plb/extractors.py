"""PLB encoders for batches of grayscale images in [0, 1]."""

from collections.abc import Sequence
from pathlib import Path

from external.PLB.evaluation.src.plbevaluation.extractors import (
    CEMResNet50FeatureExtractor,
    DinoFeatureExtractor,
)


def dinov2(
    *,
    model_name: str = "vit_small_patch14_dinov2.lvd142m",
    image_size: int = 224,
    normalize_features: bool = True,
) -> DinoFeatureExtractor:
    """Load the pretrained timm model using PLB's input and feature normalization."""
    return DinoFeatureExtractor(
        model_name=model_name, image_size=image_size, normalize_features=normalize_features
    )


def cem_resnet50(
    checkpoint_path: Path,
    *,
    image_size: int = 224,
    normalize_features: bool = True,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> CEMResNet50FeatureExtractor:
    """Load a trusted CEM1.5M checkpoint including its channel statistics."""
    return CEMResNet50FeatureExtractor(
        checkpoint_path=str(checkpoint_path),
        mean=mean,
        std=std,
        image_size=image_size,
        normalize_features=normalize_features,
    )
