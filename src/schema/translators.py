"""Translation directions and generator configurations."""

from dataclasses import dataclass
from typing import Literal

from omegaconf import MISSING

type Direction = Literal["forward", "reverse"]


@dataclass
class TranslatorConfig:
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
class RandomUVCGANConfig(TranslatorConfig):
    _target_: str = "src.integrations.plb.uvcgan.RandomUVCGAN"
    generator: ViTUNetConfig = MISSING
    seed: int = MISSING
    init_gain: float = MISSING
