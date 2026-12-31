"""Input locations relative to a local or mounted PLB root."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from omegaconf import MISSING


@dataclass
class DatasetConfig:
    name: str = MISSING
    root: Path = MISSING
    synthetic: list[Path] = MISSING
    experimental_images: Path = MISSING
    experimental_metadata: Path = MISSING
    background_images: Path = MISSING
    background_metadata: Path = MISSING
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


@dataclass
class SplitRatios:
    train: float = MISSING
    validation: float = MISSING
    test: float = MISSING

    def __post_init__(self) -> None:
        ratios = (self.train, self.validation, self.test)
        if not all(0 < ratio < 1 for ratio in ratios) or abs(sum(ratios) - 1) > 1e-9:
            raise ValueError("Expected three positive split ratios summing to one")


@dataclass
class ManifestConfig:
    name: str = MISSING
    experimental: SplitRatios = MISSING
    backgrounds: SplitRatios = MISSING
    synthetic: dict[str, str] = MISSING

    def __post_init__(self) -> None:
        if not self.name or Path(self.name).name != self.name or self.name == "..":
            raise ValueError("Expected a single manifest directory name")

        if set(self.synthetic) not in ({"train", "validation"}, {"train", "validation", "test"}):
            raise ValueError("Expected SPIRE train, validation and optional test sources")
        if len(set(self.synthetic.values())) != len(self.synthetic):
            raise ValueError("SPIRE splits must use distinct sources")
