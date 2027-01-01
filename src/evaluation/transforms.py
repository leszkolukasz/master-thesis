"""Validate and apply ordered perturbations and translations to evaluation images."""

from collections.abc import Mapping
from typing import Protocol, assert_never

from jaxtyping import Float32
from torch import Tensor

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.evaluation.runner import TranslationRunner
from src.schema.image_sets import (
    DerivedImageSetConfig,
    MultiplyConfig,
    PerturbationConfig,
    Transform,
    TranslateConfig,
)
from src.utils.hydra import typed_instantiate
from src.utils.typecheck import runtime_check


class Perturbation(Protocol):
    """Modify a batch of normalized CPU images while preserving its shape and order."""

    def __call__(
        self, images: Float32[Tensor, "n 1 h w"], *, seed: int
    ) -> Float32[Tensor, "n 1 h w"]: ...


def _resolve_translator(
    step: TranslateConfig, translator: TranslationRunner | None, *, name: str
) -> TranslationRunner:
    if translator is None:
        raise ValueError(f"Missing translation model for {name}")
    if step.direction not in translator.directions:
        raise ValueError(f"Translation model does not support {step.direction} for {name}")

    return translator


def validate_transforms(
    spec: DerivedImageSetConfig, *, name: str, translator: TranslationRunner | None
) -> list[str]:
    """Check that the transforms can run and list any extra image sets they need."""
    dependencies: list[str] = []
    if not spec.transforms:
        raise ValueError(f"Missing transforms for {name}")

    for step in spec.steps:
        match step:
            case TranslateConfig():
                _resolve_translator(step, translator, name=name)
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
    translator: TranslationRunner | None,
) -> Float32[Tensor, "m 1 h w"]:
    """Apply one perturbation, background multiplication or translation to a batch."""
    match step:
        case TranslateConfig():
            runner = _resolve_translator(step, translator, name=name)
            if step.num_samples_per_input is not None:
                images = images.repeat_interleave(step.num_samples_per_input, dim=0)

            result = runner.translate(images, direction=step.direction, seed=seed)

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
