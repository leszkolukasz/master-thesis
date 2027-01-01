"""Sampling and ordered transformations for named image sets."""

from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar, Literal

from omegaconf import MISSING
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from src.schema.models import Direction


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
        """List the source first, followed by any additional inputs such as backgrounds."""
        inputs = [self.source]
        for step in self.steps:
            inputs.extend(step.dependencies)
        return inputs

    @property
    def requires_model(self) -> bool:
        """Check only this set's steps. The plan also checks its upstream dependencies."""
        return any(step.requires_model for step in self.steps)


@dataclass(frozen=True)
class ResolvedImageSets:
    """Sampling settings and validated transforms for a request and all its dependencies."""

    sampled: dict[str, SampledImageSetConfig]
    derived: dict[str, Derivation]


@dataclass
class ImageSetsConfig:
    """All image sets declared in YAML, including those unused by a particular evaluation."""

    sampled: dict[str, SampledImageSetConfig] = MISSING
    derived: dict[str, DerivedImageSetConfig] = field(default_factory=dict)

    def resolve_required(self, requested_names: set[str]) -> ResolvedImageSets:
        """Follow each requested set back to the datasets it needs.

        For example, requesting a reconstruction also requires the forward
        translation and its original projections. Unused transforms stay unparsed.
        """
        sampled: dict[str, SampledImageSetConfig] = {}
        derived: dict[str, Derivation] = {}
        pending = sorted(requested_names)

        while pending:
            name = pending.pop()
            if not name.strip():
                raise ValueError("Expected a nonempty image set name")
            if name in sampled or name in derived:
                continue

            if name in self.sampled:
                if name in self.derived:
                    raise ValueError(f"Duplicate image set name: {name}")
                sampled[name] = self.sampled[name]
                continue

            if name not in self.derived:
                raise ValueError(f"Unknown image set: {name}")

            derivation = self.derived[name].resolve()
            derived[name] = derivation
            for source in derivation.input_sets:
                if source not in self.sampled and source not in self.derived:
                    role = "source" if source == derivation.source else "multiplier"
                    raise ValueError(f"Unknown {role} {source} for {name}")
                pending.append(source)

        return ResolvedImageSets(sampled=sampled, derived=derived)

    def select(self, names: set[str]) -> "ImageSetsConfig":
        """Keep only the YAML settings used by the requested comparisons, in YAML order."""
        required = self.resolve_required(names)
        return ImageSetsConfig(
            sampled={key: spec for key, spec in self.sampled.items() if key in required.sampled},
            derived={key: spec for key, spec in self.derived.items() if key in required.derived},
        )

    @property
    def uses_translation(self) -> bool:
        return any(spec.resolve().requires_model for spec in self.derived.values())
