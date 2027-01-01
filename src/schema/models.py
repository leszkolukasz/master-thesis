"""Translation directions, inference model configs and checkpoint references."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from omegaconf import MISSING

type Direction = Literal["forward", "reverse"]


@dataclass
class ModelConfig:
    _target_: str = MISSING


@dataclass
class ViTUNetConfig:
    _target_: str = "external.PLB.uvcgan.models.generator.vitunet.ViTUNetGenerator"
    _partial_: bool = True
    image_shape: list[int] = MISSING
    features: int = MISSING
    n_heads: int = MISSING
    n_blocks: int = MISSING
    ffn_features: int = MISSING
    embed_features: int = MISSING
    activ: str = MISSING
    norm: str = MISSING
    unet_features_list: list[int] = MISSING
    unet_activ: str = MISSING
    unet_norm: str = MISSING
    unet_downsample: str = MISSING
    unet_upsample: str = MISSING
    rezero: bool = MISSING
    activ_output: str = MISSING


@dataclass
class UVCGANConfig(ModelConfig):
    _target_: str = "src.nn.uvcgan.UVCGAN"
    generator: ViTUNetConfig = MISSING
    init_gain: float = MISSING


@dataclass
class CheckpointConfig:
    """Load a specific checkpoint by path or select the best checkpoint from a run."""

    path: Path | None = None
    run_id: str | None = None
