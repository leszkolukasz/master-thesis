"""Structured settings for evaluation inputs."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from omegaconf import MISSING
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


@dataclass
class SampledImageSetConfig:
    dataset: str = MISSING
    num_samples: int = MISSING
    replacement: bool = False

    def __post_init__(self) -> None:
        if self.dataset not in {"experimental", "synthetic", "backgrounds"}:
            raise ValueError(f"Unknown dataset: {self.dataset}")
        if self.replacement and self.dataset != "backgrounds":
            raise ValueError("Only background sampling supports replacement")
        if self.num_samples < 1:
            raise ValueError("Expected a positive sample count")


class TransformConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class PerturbationConfig(TransformConfig):
    target: ClassVar[str]


class GaussianNoiseConfig(PerturbationConfig):
    type: Literal["gaussian_noise"]
    sigma: float = Field(ge=0)
    target: ClassVar[str] = "src.integrations.plb.perturbations.gaussian_noise"


class GaussianBlurConfig(PerturbationConfig):
    type: Literal["gaussian_blur"]
    sigma_px: float = Field(gt=0)
    target: ClassVar[str] = "src.integrations.plb.perturbations.gaussian_blur"


class MicroscopicNoiseConfig(PerturbationConfig):
    type: Literal["microscopic_noise"]
    strength: float = Field(ge=0, le=1)
    target: ClassVar[str] = "src.integrations.plb.perturbations.microscopic_noise"


type Direction = Literal["forward", "reverse"]


class MultiplyConfig(TransformConfig):
    type: Literal["multiply"]
    other: str = Field(pattern=r"\S")


class TranslateConfig(TransformConfig):
    type: Literal["translate"]
    translator: str = Field(pattern=r"\S")
    direction: Direction
    num_samples_per_input: int | None = Field(default=None, ge=1)


type Transform = Annotated[
    GaussianNoiseConfig
    | GaussianBlurConfig
    | MicroscopicNoiseConfig
    | TranslateConfig
    | MultiplyConfig,
    Field(discriminator="type"),
]
_TRANSFORMS = TypeAdapter(list[Transform])


@dataclass
class DerivedImageSetConfig:
    source: str = MISSING
    # OmegaConf cannot represent a list of discriminated unions.
    transforms: list[dict[str, Any]] = MISSING

    @property
    def steps(self) -> list[Transform]:
        """Resolve the schema of each Hydra list entry by its type."""
        return _TRANSFORMS.validate_python(self.transforms)


@dataclass
class ImageSetsConfig:
    sampled: dict[str, SampledImageSetConfig] = MISSING
    derived: dict[str, DerivedImageSetConfig] = field(default_factory=dict)

    def counts(
        self, dataset: Literal["synthetic", "experimental", "backgrounds"]
    ) -> dict[str, int]:
        return {
            name: spec.num_samples for name, spec in self.sampled.items() if spec.dataset == dataset
        }


@dataclass
class ExtractorConfig:
    _target_: str = MISSING
    image_size: int = MISSING
    normalize_features: bool = MISSING


@dataclass
class DinoConfig(ExtractorConfig):
    _target_: str = "src.integrations.plb.extractors.dinov2"
    model_name: str = MISSING


@dataclass
class CEMConfig(ExtractorConfig):
    _target_: str = "src.integrations.plb.extractors.cem_resnet50"
    checkpoint_path: Path = MISSING
    mean: list[float] | None = None
    std: list[float] | None = None


@dataclass
class KernelConfig:
    _target_: str = MISSING


@dataclass
class GaussianKernelConfig(KernelConfig):
    _target_: str = "external.PLB.evaluation.src.plbevaluation.metrics.GaussianKernel"
    bandwidths: list[float] = MISSING


@dataclass
class PolynomialKernelConfig(KernelConfig):
    _target_: str = "external.PLB.evaluation.src.plbevaluation.metrics.PolynomialKernel"
    degree: int = MISSING
    gamma: float | None = MISSING
    coef: float = MISSING


@dataclass
class MetricConfig:
    _target_: str = MISSING


@dataclass
class MMDConfig(MetricConfig):
    _target_: str = "external.PLB.evaluation.src.plbevaluation.metrics.MMD"
    kernel: KernelConfig = MISSING
    unbiased: bool = MISSING


@dataclass
class TwoSampleEvaluationConfig:
    type: Literal["two_sample"] = MISSING
    reference: str = MISSING
    candidates: list[str] = MISSING
    metrics: dict[str, list[str]] = MISSING
