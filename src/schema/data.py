"""Input locations relative to a local or mounted PLB root."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from omegaconf import MISSING


@dataclass
class DatasetConfig:
    root: Path = MISSING
    synthetic: list[Path] = MISSING
    experimental_images: Path = MISSING
    experimental_metadata: Path = MISSING
    download_manifest: Path | None = None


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
    manifests: Path = MISSING
    generated: Path = MISSING
    image_cache: Path = MISSING
    embedding_cache: Path = MISSING
