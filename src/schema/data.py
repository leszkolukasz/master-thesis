"""Configure where PLB images come from, how to crop them and how to split them."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal

from omegaconf import MISSING


@dataclass
class DatasetConfig:
    name: str = MISSING
    root: Path = MISSING
    synthetic_root: Path = MISSING
    experimental_images: Path = MISSING
    experimental_metadata: Path = MISSING
    background_images: Path = MISSING
    background_metadata: Path = MISSING


@dataclass
class PreprocessingConfig:
    image_size: int = MISSING
    nm_per_pixel: float = MISSING

    def __post_init__(self) -> None:
        if self.image_size <= 0 or not isfinite(self.nm_per_pixel) or self.nm_per_pixel <= 0:
            raise ValueError("Expected positive image size and finite positive nm_per_pixel")

    @property
    def image_size_nm(self) -> float:
        return self.image_size * self.nm_per_pixel


@dataclass
class StorageConfig:
    artifacts: Path = MISSING
    checkpoints: Path = MISSING
    manifests: Path = MISSING
    generated: Path = MISSING
    spire_cache: Path = MISSING
    image_cache: Path = MISSING
    embedding_cache: Path = MISSING


@dataclass
class SplitRatios:
    train: float = MISSING
    validation: float = MISSING
    test: float = MISSING

    def __post_init__(self) -> None:
        ratios = (self.train, self.validation, self.test)
        if not all(0 < ratio < 1 for ratio in ratios) or abs(sum(ratios) - 1) > 1e-9:
            raise ValueError("Expected three positive split ratios summing to one")


type Split = Literal["train", "validation", "test"]


@dataclass
class SyntheticSplits:
    """Assign a separate SPIRE dataset directory to each split."""

    train: str = MISSING
    validation: str = MISSING
    test: str = MISSING

    def __post_init__(self) -> None:
        names = (self.train, self.validation, self.test)
        for name in names:
            if not name or Path(name).name != name or name == "..":
                raise ValueError("Expected a single SPIRE directory name per split")

        if len(set(names)) != len(names):
            raise ValueError("SPIRE splits must use distinct sources")


@dataclass
class ManifestConfig:
    seed: int = MISSING
    experimental: SplitRatios = MISSING
    backgrounds: SplitRatios = MISSING
    synthetic: SyntheticSplits = MISSING


@dataclass
class SpireConfig:
    build_dir: Path = MISSING
    name: str = MISSING
    seed: int = MISSING
    samples: int = MISSING
    workers: int = MISSING

    def __post_init__(self) -> None:
        if not self.name or Path(self.name).name != self.name or self.name == "..":
            raise ValueError("Expected a single SPIRE directory name")
        if min(self.samples, self.workers) < 1:
            raise ValueError("Expected positive SPIRE sample and worker counts")
