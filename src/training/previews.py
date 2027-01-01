"""Render fixed validation examples without repeating the model's metric batches."""

from dataclasses import replace

import torch
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.evaluation.image_sets import derivation_order, derive_image_sets, sample_image_sets
from src.evaluation.runner import TranslationRunner
from src.schema import TrainConfig
from src.tracking.protocol import ExperimentTracker
from src.utils.seeding import derive_seed


class ValidationPreviews:
    """Keep the same columns across epochs and reuse images already computed for metrics."""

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
        """Reuse only this epoch's outputs. Compute missing rows once across all grids."""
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
            columns = min(n, *(len(available[row].images) for row in rows))
            images = torch.cat([available[row].images[:columns] for row in rows])
            grid = make_grid(images, nrow=columns, pad_value=1.0)
            self.tracker.log_image(to_pil_image(grid), name=f"preview/{name}", step=step)
