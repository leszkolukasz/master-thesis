"""Structured settings for evaluation inputs."""

from dataclasses import dataclass, field
from math import isfinite

from omegaconf import MISSING


@dataclass
class SampledImageSetConfig:
    dataset: str = MISSING
    num_samples: int = MISSING

    def __post_init__(self) -> None:
        if self.dataset not in {"experimental", "synthetic"}:
            raise ValueError(f"Unknown dataset: {self.dataset}")
        if self.num_samples < 1:
            raise ValueError("Expected a positive sample count")


@dataclass
class PerturbationConfig:
    type: str = MISSING
    sigma: float | None = None
    sigma_px: float | None = None
    strength: float | None = None

    def __post_init__(self) -> None:
        parameters = (self.sigma, self.sigma_px, self.strength)
        if sum(value is not None for value in parameters) != 1:
            raise ValueError(f"Expected exactly one parameter for {self.type}")

        if self.type == "gaussian_noise":
            if self.sigma is None or not isfinite(self.sigma) or self.sigma < 0:
                raise ValueError("gaussian_noise requires a finite nonnegative sigma")
        elif self.type == "gaussian_blur":
            if self.sigma_px is None or not isfinite(self.sigma_px) or self.sigma_px <= 0:
                raise ValueError("gaussian_blur requires a finite positive sigma_px")
        elif self.type == "microscopic_noise":
            if self.strength is None or not 0 <= self.strength <= 1:
                raise ValueError("microscopic_noise requires strength in [0, 1]")
        else:
            raise ValueError(f"Unknown perturbation: {self.type}")


@dataclass
class DerivedImageSetConfig:
    source: str = MISSING
    transforms: list[PerturbationConfig] = MISSING


@dataclass
class ImageSetsConfig:
    sampled: dict[str, SampledImageSetConfig] = MISSING
    derived: dict[str, DerivedImageSetConfig] = field(default_factory=dict)
