"""Sampling and ordered transformations for named image sets."""

from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, Literal

from omegaconf import MISSING
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.schema.translators import Direction


@dataclass
class SampledImageSetConfig:
    """Select a number of images from one dataset. Only backgrounds may be drawn repeatedly."""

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


class MultiplyConfig(TransformConfig):
    type: Literal["multiply"]
    other: str = Field(pattern=r"\S")


class TranslateConfig(TransformConfig):
    type: Literal["translate"]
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
    """Create a new image set by transforming a source set in the specified order."""

    source: str = MISSING
    # OmegaConf cannot represent a list of discriminated unions.
    transforms: list[dict[str, Any]] = MISSING

    @property
    def steps(self) -> list[Transform]:
        """Validate each transform and return its typed settings in execution order."""
        return _TRANSFORMS.validate_python(self.transforms)


@dataclass
class ImageSetsConfig:
    sampled: dict[str, SampledImageSetConfig] = MISSING
    derived: dict[str, DerivedImageSetConfig] = field(default_factory=dict)

    def select(self, names: set[str]) -> "ImageSetsConfig":
        """Keep the requested sets and all inputs needed to build them, including backgrounds."""
        pending = list(names)
        required: set[str] = set()
        while pending:
            name = pending.pop()
            if name in required:
                continue

            required.add(name)
            if name in self.derived:
                spec = self.derived[name]
                pending.append(spec.source)
                pending.extend(
                    step.other for step in spec.steps if isinstance(step, MultiplyConfig)
                )

        return ImageSetsConfig(
            sampled={key: spec for key, spec in self.sampled.items() if key in required},
            derived={key: spec for key, spec in self.derived.items() if key in required},
        )

    def counts(
        self, dataset: Literal["synthetic", "experimental", "backgrounds"]
    ) -> dict[str, int]:
        """Return the requested sample count for each set drawn from this dataset."""
        return {
            name: spec.num_samples for name, spec in self.sampled.items() if spec.dataset == dataset
        }

    @property
    def uses_translation(self) -> bool:
        return any(
            isinstance(step, TranslateConfig)
            for spec in self.derived.values()
            for step in spec.steps
        )
