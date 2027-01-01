"""Plan the image sets needed for evaluation and share them across metrics and previews."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from typing import Self

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.evaluation.runner import TranslationRunner
from src.evaluation.sampling import EvaluationInputs
from src.evaluation.transforms import apply_transform, validate_transforms
from src.schema.image_sets import Derivation, ImageSetsConfig
from src.schema.training import PreviewConfig
from src.utils.progress import track
from src.utils.seeding import derive_seed


def derivation_order(derived: Mapping[str, Derivation], names: set[str]) -> list[str]:
    """Build sources before their dependents and reject circular dependencies."""
    selected = derived.keys() & names
    dependencies = {name: derived[name].input_sets for name in sorted(selected)}
    return [name for name in TopologicalSorter(dependencies).static_order() if name in selected]


def _validate_inputs(
    config: ImageSetsConfig,
    derived: dict[str, Derivation],
    translator: TranslationRunner | None,
) -> None:
    for name, spec in derived.items():
        validate_transforms(spec, name=name, translator=translator)
        for source in spec.input_sets:
            if source not in config.sampled and source not in derived:
                role = "source" if source == spec.source else "multiplier"
                raise ValueError(f"Unknown {role} {source} for {name}")


@dataclass(frozen=True)
class ImageSetPlan:
    """Describe which inputs to sample and which transformations to run for each consumer.

    Metric inputs get their full sample count. Additional preview inputs are
    drawn afterwards so enabling previews cannot change the metric samples.
    """

    samples: ImageSetsConfig
    derived: dict[str, Derivation]
    metric_order: list[str]
    preview_order: list[str]
    model_dependent: set[str]
    preview_rows: set[str]
    preview_size: int

    @classmethod
    def build(
        cls,
        config: ImageSetsConfig,
        *,
        metric_sets: set[str],
        preview: PreviewConfig | None = None,
        translator: TranslationRunner | None = None,
    ) -> Self:
        """Resolve only the dependencies reachable from the selected metrics and grids."""
        derived: dict[str, Derivation] = {}

        rows = {row for grid in preview.grids.values() for row in grid} if preview else set()
        metric_inputs = config.required_sets(metric_sets, resolved=derived)
        preview_inputs = config.required_sets(rows, resolved=derived)
        selected = metric_inputs | preview_inputs
        sampled = config.sampled.keys() & selected
        _validate_inputs(config, derived, translator)
        unknown = selected - sampled - derived.keys()
        if unknown:
            raise ValueError(f"Unknown image sets: {sorted(unknown)}")
        if not selected or any(not name.strip() for name in selected):
            raise ValueError("Expected named image sets and at least one sampled set")

        preview_size = preview.num_samples if preview else 0
        samples = {name: config.sampled[name] for name in sorted(sampled & metric_inputs)}
        for name in sorted(sampled - metric_inputs):
            spec = config.sampled[name]
            samples[name] = replace(spec, num_samples=min(spec.num_samples, preview_size))

        metric_order = derivation_order(derived, metric_inputs)
        preview_order = []
        if rows:
            ordered_rows = derivation_order(derived, preview_inputs)
            preview_order = [name for name in ordered_rows if name not in metric_inputs]

        dependent: set[str] = set()
        for name in metric_order + preview_order:
            spec = derived[name]
            if spec.requires_model or dependent.intersection(spec.input_sets):
                dependent.add(name)

        return cls(
            samples=ImageSetsConfig(sampled=samples),
            derived=derived,
            metric_order=metric_order,
            preview_order=preview_order,
            model_dependent=dependent,
            preview_rows=rows,
            preview_size=preview_size,
        )


def _first_samples(samples: ImageSet, count: int) -> ImageSet:
    return ImageSet(
        images=samples.images[:count],
        sample_ids=samples.sample_ids[:count],
        source_ids=samples.source_ids[:count],
        group_ids=samples.group_ids[:count],
    )


class ImageSetProvider:
    """Share fixed images across epochs and translations within one evaluation."""

    def __init__(
        self,
        *,
        plan: ImageSetPlan,
        inputs: EvaluationInputs,
        seed: int,
        translator: TranslationRunner | None,
    ) -> None:
        self.plan = plan
        self.seed = seed
        self.translator = translator
        self.parameters_by_source = inputs.parameters_by_source
        self.fixed = dict(inputs.image_sets)
        self._temporary: dict[str, ImageSet] | None = None

        # PLB takes a snapshot of fixed inputs when constructing its feature cache.
        fixed = [name for name in plan.metric_order if name not in plan.model_dependent]
        self._build(fixed)

    @contextmanager
    def evaluation(self) -> Generator[Self]:
        """Keep model outputs until metrics and previews have both used them."""
        if self._temporary is not None:
            raise RuntimeError("An evaluation is already active")
        self._temporary = {}
        try:
            yield self
        finally:
            self._temporary = None

    def get(self, name: str) -> ImageSet:
        """Return a named set, creating it from its inputs on first use."""
        cache = self._temporary if name in self.plan.model_dependent else self.fixed
        if cache is None:
            raise RuntimeError("Use model outputs inside an evaluation context")
        if name in cache:
            return cache[name]

        spec = self.plan.derived[name]
        inputs: dict[str, ImageSet] = {}
        for source in spec.input_sets:
            samples = self.get(source)
            # Limit shared inputs once. A preview step can generate multiple draws per input.
            if name in self.plan.preview_order and source not in self.plan.preview_order:
                samples = _first_samples(samples, self.plan.preview_size)
            inputs[source] = samples

        cache[name] = derive_image_set(
            inputs[spec.source],
            name=name,
            spec=spec,
            image_sets=inputs,
            seed=self.seed,
            translator=self.translator,
        )
        return cache[name]

    def _build(self, names: list[str]) -> dict[str, ImageSet]:
        if not names:
            return {}
        return {name: self.get(name) for name in track(names, "Deriving image sets")}

    def metric_outputs(self) -> dict[str, ImageSet]:
        """Return the fresh model outputs needed by the PLB feature cache."""
        dynamic = [name for name in self.plan.metric_order if name in self.plan.model_dependent]
        return self._build(dynamic)

    def preview_sets(self) -> dict[str, ImageSet]:
        """Build extra grid rows only on epochs scheduled for previews."""
        self._build(self.plan.preview_order)
        return {name: self.get(name) for name in sorted(self.plan.preview_rows)}


def derive_image_set(
    parent: ImageSet,
    *,
    name: str,
    spec: Derivation,
    seed: int,
    image_sets: Mapping[str, ImageSet] | None = None,
    translator: TranslationRunner | None = None,
) -> ImageSet:
    """Create a new image set by applying the configured transforms in order.

    Multiple translations of one image stay together and share its source ID.
    """
    images = parent.images
    for position, step in enumerate(spec.steps):
        # Hold random draws fixed across strengths for the same source.
        step_seed = derive_seed(seed, spec.source, position)

        images = apply_transform(
            images, step, name=name, seed=step_seed, image_sets=image_sets, translator=translator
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
