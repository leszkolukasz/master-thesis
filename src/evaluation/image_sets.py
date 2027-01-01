"""Plan which image sets to build, then reuse the same inputs across evaluations.

For example, metrics compare generated images with real TEM crops. A preview
can show the same translations alongside their original projections and
reconstructions. Only the reconstruction needs extra work on preview epochs.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from typing import Self

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.evaluation.runner import TranslationRunner
from src.evaluation.sampling import EvaluationInputs
from src.evaluation.transforms import apply_transform, validate_transforms
from src.schema.image_sets import Derivation, ImageSetsConfig, SampledImageSetConfig
from src.schema.training import PreviewConfig
from src.utils.progress import track
from src.utils.seeding import derive_seed


def _order_derivations(derivations: Mapping[str, Derivation]) -> dict[str, Derivation]:
    """Order derived sets so every input is ready before use. Reject dependency cycles."""
    dependencies = {name: spec.input_sets for name, spec in sorted(derivations.items())}
    # The sorter also emits sampled sets. They are already loaded before transformations.
    ordered_names = TopologicalSorter(dependencies).static_order()
    return {name: derivations[name] for name in ordered_names if name in derivations}


def _plan_sampling(
    comparison_inputs: dict[str, SampledImageSetConfig],
    preview_inputs: dict[str, SampledImageSetConfig],
    *,
    preview_columns: int,
) -> dict[str, SampledImageSetConfig]:
    """Draw full comparison batches first, then just enough extra images for the grids."""
    # Sorting each group separately keeps the draw order independent of YAML key order.
    sets_to_sample = dict(sorted(comparison_inputs.items()))
    for name in sorted(preview_inputs.keys() - comparison_inputs.keys()):
        spec = preview_inputs[name]
        sets_to_sample[name] = replace(spec, num_samples=min(spec.num_samples, preview_columns))

    return sets_to_sample


def _find_model_dependent_sets(ordered_derivations: dict[str, Derivation]) -> set[str]:
    """Find every set that can change after a model update, including indirect uses."""
    model_dependent: set[str] = set()
    for name, derivation in ordered_derivations.items():
        # A blur of a translation changes with the generator, even though blur uses no model.
        if derivation.requires_model or model_dependent.intersection(derivation.input_sets):
            model_dependent.add(name)
    return model_dependent


@dataclass(frozen=True)
class ImageSetPlan:
    """Describe how to build images for comparisons and optional preview grids.

    For example, compare generated images with TEM crops and show a round trip.
    Sample projections and TEM crops, translate the projections for the metric,
    then translate back only the examples shown in the grid.

    The plan contains instructions only. The provider executes them in dictionary order.

    Attributes:
        sets_to_sample: Dataset and image count for each required sampled set, in draw order.
        metric_derivations: Transforms for the comparisons, including intermediate sets.
        preview_only_derivations: Extra transforms needed only when logging a grid.
        model_dependent_sets: Sets to recompute after the model changes.
        preview_row_names: Sets displayed in at least one grid. The grid config sets row order.
        preview_columns: Maximum number of examples shown per row.
    """

    sets_to_sample: dict[str, SampledImageSetConfig]
    metric_derivations: dict[str, Derivation]
    preview_only_derivations: dict[str, Derivation]
    model_dependent_sets: set[str]
    preview_row_names: set[str]
    preview_columns: int

    @property
    def preview_input_names(self) -> set[str]:
        """Find inputs to preview steps that already exist after sampling or scoring.

        For a round trip, this includes the forward translation if a metric already
        requested it. Otherwise the grid starts from the original projections.
        """
        inputs: set[str] = set()
        for derivation in self.preview_only_derivations.values():
            inputs.update(derivation.input_sets)
        return inputs.difference(self.preview_only_derivations)

    @classmethod
    def build(
        cls,
        config: ImageSetsConfig,
        *,
        comparison_set_names: set[str],
        preview: PreviewConfig | None = None,
        runner: TranslationRunner | None = None,
    ) -> Self:
        """Work backwards from the requested images, then order the steps to create them.

        Args:
            config: All sampled and derived sets declared in YAML.
            comparison_set_names: References and candidates named directly by comparisons.
                Pass an empty set when training only needs previews.
            preview: Grid rows and number of columns, if previews are enabled.
            runner: Check that the model supports the requested translation directions.
        """
        preview_row_names: set[str] = set()
        preview_columns = 0
        if preview is not None:
            preview_row_names = {row for rows in preview.grids.values() for row in rows}
            preview_columns = preview.num_samples

        if not comparison_set_names and not preview_row_names:
            raise ValueError("Expected at least one comparison or preview row")

        comparison_inputs = config.resolve_required(comparison_set_names)
        preview_inputs = config.resolve_required(preview_row_names)
        sets_to_sample = _plan_sampling(
            comparison_inputs.sampled, preview_inputs.sampled, preview_columns=preview_columns
        )

        # Build shared sets once at full size. The grid reuses those same translations.
        metric_derivations = _order_derivations(comparison_inputs.derived)
        preview_derivations = _order_derivations(preview_inputs.derived)
        preview_only_derivations = {
            name: spec
            for name, spec in preview_derivations.items()
            if name not in metric_derivations
        }

        ordered_derivations = metric_derivations | preview_only_derivations
        for name, derivation in ordered_derivations.items():
            validate_transforms(derivation, name=name, runner=runner)

        return cls(
            sets_to_sample=sets_to_sample,
            metric_derivations=metric_derivations,
            preview_only_derivations=preview_only_derivations,
            model_dependent_sets=_find_model_dependent_sets(ordered_derivations),
            preview_row_names=preview_row_names,
            preview_columns=preview_columns,
        )


def _first_samples(samples: ImageSet, count: int) -> ImageSet:
    """Take a prefix of a batch, keeping image IDs and provenance aligned."""
    if len(samples.images) <= count:
        return samples

    return ImageSet(
        images=samples.images[:count],
        sample_ids=samples.sample_ids[:count],
        source_ids=samples.source_ids[:count],
        group_ids=samples.group_ids[:count],
    )


class ImageSetProvider:
    """Build the images for one split and keep only model-independent sets across epochs.

    Sampled images and fixed transforms such as seeded noise can be reused.
    Translations belong to the caller, which can pass them to a preview in the same epoch.
    """

    def __init__(
        self,
        *,
        plan: ImageSetPlan,
        inputs: EvaluationInputs,
        seed: int,
        runner: TranslationRunner | None,
    ) -> None:
        self.plan = plan
        self.seed = seed
        self.runner = runner
        self.parameters_by_source = inputs.parameters_by_source
        self.fixed_sets = dict(inputs.image_sets)

        # PLB takes a snapshot of fixed sets when it creates the embedding cache.
        fixed_derivations: dict[str, Derivation] = {}
        self._per_epoch_derivations: dict[str, Derivation] = {}
        for name, derivation in plan.metric_derivations.items():
            if name in plan.model_dependent_sets:
                self._per_epoch_derivations[name] = derivation
            else:
                fixed_derivations[name] = derivation

        self.fixed_sets.update(self._derive(fixed_derivations, inputs=self.fixed_sets))

    def generate_metric_sets(self) -> dict[str, ImageSet]:
        """Compute only the comparison inputs that depend on the current model weights."""
        return self._derive(self._per_epoch_derivations, inputs=self.fixed_sets)

    def preview_rows(
        self, evaluated_sets: Mapping[str, ImageSet] | None = None
    ) -> dict[str, ImageSet]:
        """Reuse this epoch's images and compute any missing rows at preview size.

        Pass the image sets returned by evaluate() when also computing metrics.
        Shared rows keep their full batches. The renderer selects the visible columns.
        """
        available = self.fixed_sets.copy()
        if evaluated_sets is not None:
            available.update(evaluated_sets)

        # Only the inputs to extra steps need slicing. Keep all draws made by a
        # preview translation together when passing them to a later step.
        preview_inputs = {
            name: _first_samples(available[name], self.plan.preview_columns)
            for name in self.plan.preview_input_names
        }
        extra_sets = self._derive(self.plan.preview_only_derivations, inputs=preview_inputs)
        available.update(extra_sets)

        for name, images in extra_sets.items():
            if name not in self.plan.model_dependent_sets:
                self.fixed_sets[name] = images

        return {name: available[name] for name in sorted(self.plan.preview_row_names)}

    def _derive(
        self, derivations: dict[str, Derivation], *, inputs: Mapping[str, ImageSet]
    ) -> dict[str, ImageSet]:
        """Apply the plan in order so later steps can use earlier outputs."""
        if not derivations:
            return {}

        available = dict(inputs)
        for name in track(derivations, "Deriving image sets"):
            if name in self.fixed_sets:
                available[name] = self.fixed_sets[name]
                continue

            spec = derivations[name]
            available[name] = derive_image_set(
                available[spec.source],
                name=name,
                spec=spec,
                image_sets=available,
                seed=self.seed,
                runner=self.runner,
            )

        return {name: available[name] for name in derivations}


def derive_image_set(
    parent: ImageSet,
    *,
    name: str,
    spec: Derivation,
    seed: int,
    image_sets: Mapping[str, ImageSet] | None = None,
    runner: TranslationRunner | None = None,
) -> ImageSet:
    """Create a new image set by applying the configured transforms in order.

    Args:
        parent: Source images and their identifiers in sampling order.
        name: Output set name used to distinguish its sample IDs.
        spec: Validated steps to run, in YAML order.
        seed: Shared seed for all transforms on this split.
        image_sets: Additional batches needed by steps such as background multiplication.
        runner: Runs the model in batches for translation steps.

    Returns:
        A batch in source order. Multiple draws for one image stay together
        and share the original source and group IDs.
    """
    images = parent.images
    for position, step in enumerate(spec.steps):
        # Two noise levels applied to the same source should use the same noise pattern.
        step_seed = derive_seed(seed, spec.source, position)

        images = apply_transform(
            images, step, name=name, seed=step_seed, image_sets=image_sets, runner=runner
        )

    draws_per_source = len(images) // len(parent.images)
    return ImageSet(
        images=images,
        sample_ids=tuple(
            f"{name}:{sample_id}" if draws_per_source == 1 else f"{name}:{sample_id}:{draw}"
            for sample_id in parent.sample_ids
            for draw in range(draws_per_source)
        ),
        source_ids=tuple(source for source in parent.source_ids for _ in range(draws_per_source)),
        group_ids=tuple(group for group in parent.group_ids for _ in range(draws_per_source)),
    )
