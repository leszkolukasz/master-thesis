"""Validate and apply ordered perturbations and translations to evaluation images."""

from collections.abc import Mapping
from typing import Protocol, assert_never, runtime_checkable

from jaxtyping import Float32
from torch import Tensor

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.schema.evaluation import (
    DerivedImageSetConfig,
    Direction,
    MultiplyConfig,
    PerturbationConfig,
    Transform,
    TranslateConfig,
)
from src.utils.hydra import typed_instantiate
from src.utils.typecheck import runtime_check


@runtime_checkable
class Translator(Protocol):
    """Translate normalized CPU images in order. Adapters manage batching and device placement."""

    directions: frozenset[Direction]

    def translate(
        self, images: Float32[Tensor, "n 1 h w"], *, direction: Direction, seed: int
    ) -> Float32[Tensor, "n 1 h w"]: ...


class Perturbation(Protocol):
    """Preserve batch shape and order while perturbing normalized CPU images."""

    def __call__(
        self, images: Float32[Tensor, "n 1 h w"], *, seed: int
    ) -> Float32[Tensor, "n 1 h w"]: ...


def _resolve_translator(
    step: TranslateConfig, translators: Mapping[str, Translator] | None, *, name: str
) -> Translator:
    if not translators or step.translator not in translators:
        raise ValueError(f"Unknown translator {step.translator} for {name}")

    translator = translators[step.translator]
    if step.direction not in translator.directions:
        raise ValueError(f"{step.translator} does not support {step.direction}")

    return translator


def validate_transforms(
    spec: DerivedImageSetConfig, *, name: str, translators: Mapping[str, Translator] | None
) -> list[str]:
    """Validate transforms and return any additional image set dependencies."""
    dependencies: list[str] = []
    if not spec.transforms:
        raise ValueError(f"Missing transforms for {name}")

    for step in spec.steps:
        match step:
            case TranslateConfig():
                _resolve_translator(step, translators, name=name)
            case MultiplyConfig():
                dependencies.append(step.other)
            case PerturbationConfig():
                continue
            case _:
                assert_never(step)

    return dependencies


@runtime_check
def apply_transform(
    images: Float32[Tensor, "n 1 h w"],
    step: Transform,
    *,
    name: str,
    seed: int,
    image_sets: Mapping[str, ImageSet] | None,
    translators: Mapping[str, Translator] | None,
) -> Float32[Tensor, "m 1 h w"]:
    """Apply one step, keeping repeated draws adjacent in source order."""
    match step:
        case TranslateConfig():
            translator = _resolve_translator(step, translators, name=name)
            if step.num_samples_per_input is not None:
                images = images.repeat_interleave(step.num_samples_per_input, dim=0)

            result = translator.translate(images, direction=step.direction, seed=seed)

        case MultiplyConfig():
            if image_sets is None or step.other not in image_sets:
                raise ValueError(f"Missing multiplier {step.other} for {name}")
            other = image_sets[step.other].images
            if images.shape != other.shape:
                raise ValueError(f"Expected matching batch shapes for {name} and {step.other}")
            result = images * other

        case PerturbationConfig():
            perturb = typed_instantiate[Perturbation](
                {"_target_": step.target, "_partial_": True, **step.model_dump(exclude={"type"})}
            )
            result = perturb(images, seed=seed)

        case _:
            assert_never(step)

    if result.shape != images.shape:
        raise ValueError(f"{step.type} changed the expected image batch shape for {name}")

    return result
