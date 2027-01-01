"""Show how translations of the same validation examples change during training."""

from dataclasses import replace

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.evaluation.image_sets import derivation_order, derive_image_sets, sample_image_sets
from src.evaluation.reporting import preview_grid
from src.evaluation.runner import TranslationRunner
from src.schema import TrainConfig
from src.tracking.protocol import ExperimentTracker
from src.utils.seeding import derive_seed


class ImagePreviews:
    """Build image grids with one row per configured image set and send them to the tracker."""

    def __init__(
        self, *, config: TrainConfig, translator: TranslationRunner, tracker: ExperimentTracker
    ) -> None:
        self.preview = config.preview
        self.translator = translator
        self.tracker = tracker
        self.seed = derive_seed(config.evaluation.seed, "validation", "transforms")
        requested = {name for rows in self.preview.grids.values() for name in rows}
        self.graph = config.evaluation.image_sets.select(requested)
        self.order = derivation_order(self.graph, translator=translator)
        self.fixed: dict[str, ImageSet] = {}

        # A run without validation metrics has no evaluator to supply the fixed inputs.
        if not config.validation:
            self.graph.sampled = {
                name: replace(spec, num_samples=min(spec.num_samples, self.preview.num_samples))
                for name, spec in self.graph.sampled.items()
            }
            self.fixed = sample_image_sets(
                config,
                manifest_directory=config.manifest_directory,
                split="validation",
                image_sets=self.graph,
            ).image_sets

    def log(self, evaluated: dict[str, ImageSet], *, step: int) -> None:
        """Log this epoch's previews, reusing translations already computed for validation."""
        available = dict(self.fixed)
        n = self.preview.num_samples
        for name in self.graph.sampled.keys() | self.graph.derived.keys():
            if name in evaluated:
                samples = evaluated[name]
                available[name] = ImageSet(
                    images=samples.images[:n],
                    sample_ids=samples.sample_ids[:n],
                    source_ids=samples.source_ids[:n],
                    group_ids=samples.group_ids[:n],
                )

        missing = [name for name in self.order if name not in available]
        if missing:
            available.update(
                derive_image_sets(
                    available,
                    graph=self.graph,
                    order=missing,
                    seed=self.seed,
                    translator=self.translator,
                )
            )

        for name, rows in self.preview.grids.items():
            grid = preview_grid(available, rows=rows, num_samples=n)
            self.tracker.log_image(grid, name=f"preview/{name}", step=step)
