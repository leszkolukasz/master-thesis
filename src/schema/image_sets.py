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
    requires_model: ClassVar[bool] = False

    @property
    def dependencies(self) -> tuple[str, ...]:
        """Name any additional image sets required by this step."""
        return ()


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

    @property
    def dependencies(self) -> tuple[str, ...]:
        return (self.other,)


class TranslateConfig(TransformConfig):
    requires_model: ClassVar[bool] = True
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

    def resolve(self) -> "Derivation":
        """Validate the YAML transforms for use across evaluation epochs."""
        return Derivation(source=self.source, steps=_TRANSFORMS.validate_python(self.transforms))


@dataclass(frozen=True)
class Derivation:
    """The typed transformations needed to build an image set from its inputs."""

    source: str
    steps: list[Transform]

    @property
    def input_sets(self) -> list[str]:
        inputs = [self.source]
        for step in self.steps:
            inputs.extend(step.dependencies)
        return inputs

    @property
    def requires_model(self) -> bool:
        return any(step.requires_model for step in self.steps)


@dataclass
class ImageSetsConfig:
    sampled: dict[str, SampledImageSetConfig] = MISSING
    derived: dict[str, DerivedImageSetConfig] = field(default_factory=dict)

    def required_sets(self, names: set[str], *, resolved: dict[str, Derivation]) -> set[str]:
        """Find all inputs needed by the selected sets and collect their typed transforms."""
        pending = list(names)
        required: set[str] = set()
        while pending:
            name = pending.pop()
            if name in required:
                continue
            required.add(name)
            if name not in self.derived:
                continue
            if name in self.sampled:
                raise ValueError(f"Duplicate image set name: {name}")

            if name not in resolved:
                resolved[name] = self.derived[name].resolve()
            pending.extend(resolved[name].input_sets)

        return required

    def select(self, names: set[str]) -> "ImageSetsConfig":
        """Keep only the YAML settings used by the requested comparisons."""
        required = self.required_sets(names, resolved={})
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
        return any(spec.resolve().requires_model for spec in self.derived.values())
