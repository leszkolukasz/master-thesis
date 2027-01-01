"""Run the same image comparisons during validation, testing and standalone evaluation."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from external.PLB.evaluation.src.plbevaluation.evaluator import (
    EvaluationResult,
    Evaluator,
    TwoSampleEvaluation,
    TwoSampleMetric,
)
from external.PLB.evaluation.src.plbevaluation.extractors import Extractor, FeatureCache
from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.evaluation.image_sets import ImageSetPlan, ImageSetProvider
from src.evaluation.runner import TranslationRunner
from src.evaluation.sampling import sample_image_sets
from src.schema import EvaluateConfig, ExperimentConfig
from src.schema.evaluation import EvaluationConfig, TwoSampleEvaluationConfig, comparison_set_names
from src.schema.training import PreviewConfig
from src.training.checkpoints import load_translation_model
from src.utils.device import resolve_device
from src.utils.hydra import typed_instantiate
from src.utils.seeding import derive_seed


def build_evaluator(
    config: EvaluationConfig, comparisons: dict[str, TwoSampleEvaluationConfig]
) -> Evaluator:
    """Build a PLB evaluator for the requested comparisons and their metrics."""
    evaluations = {
        name: TwoSampleEvaluation(
            reference=spec.reference, candidates=spec.candidates, metrics=spec.metrics
        )
        for name, spec in comparisons.items()
    }
    selected = {
        metric
        for comparison in evaluations.values()
        for names in comparison.metrics.values()
        for metric in names
    }
    metrics = {
        name: typed_instantiate[TwoSampleMetric](spec)
        for name, spec in config.metrics.items()
        if name in selected
    }
    return Evaluator(metrics=metrics, evaluations=evaluations)


def load_runner_from_checkpoint(config: EvaluateConfig) -> TranslationRunner | None:
    """Build a runner for standalone evaluation. Comparisons without a checkpoint need none."""
    checkpoint = config.checkpoint
    if checkpoint.path is None and checkpoint.run_id is None:
        return None

    model = load_translation_model(
        checkpoint.path,
        run_id=checkpoint.run_id,
        checkpoint_root=config.storage.checkpoints,
    )
    return TranslationRunner(
        model=model,
        batch_size=config.evaluation.batch_size,
        device=resolve_device(config.evaluation.device),
    )


def build_feature_cache(
    config: EvaluationConfig,
    comparisons: dict[str, TwoSampleEvaluationConfig],
    fixed_sets: Mapping[str, ImageSet],
) -> FeatureCache:
    """Prepare the requested extractors so comparisons can share image embeddings."""
    selected = {name for evaluation in comparisons.values() for name in evaluation.metrics}
    extractors = {
        name: typed_instantiate[Extractor](spec)
        for name, spec in config.extractors.items()
        if name in selected
    }
    return FeatureCache(
        fixed_sets=fixed_sets,
        extractors=extractors,
        batch_size=config.batch_size,
        device=resolve_device(config.device),
    )


@dataclass(frozen=True)
class EvaluationOutput:
    """Comparison scores and the image sets available for previews."""

    results: list[EvaluationResult]
    image_sets: dict[str, ImageSet]


class EvaluationPipeline:
    """Prepare images, extract features and score the configured comparisons.

    The image provider keeps the fixed inputs. PLB caches their embeddings.
    An evaluation returns the images it used so a grid can reuse the translations.
    """

    def __init__(
        self,
        config: EvaluationConfig,
        *,
        comparisons: dict[str, TwoSampleEvaluationConfig],
        image_provider: ImageSetProvider,
    ) -> None:
        self.image_provider = image_provider
        self.evaluator = build_evaluator(config, comparisons)
        self.feature_cache = build_feature_cache(config, comparisons, image_provider.fixed_sets)

    def evaluate(self) -> EvaluationOutput:
        """Generate fresh images, score them and return both scores and images.

        The feature cache drops embeddings of generated images on exit. The caller
        can still use the images themselves for previews without translating again.
        """
        # Disable autocast to avoid mixed precision in evaluation.
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            generated_sets = self.image_provider.generate_metric_sets()
            with self.feature_cache.evaluation(generated_sets) as features:
                results = self.evaluator.evaluate(features)

        return EvaluationOutput(
            results=results, image_sets=self.image_provider.fixed_sets | generated_sets
        )


def prepare_image_provider(
    config: ExperimentConfig,
    *,
    split: Literal["validation", "test"],
    comparisons: dict[str, TwoSampleEvaluationConfig],
    runner: TranslationRunner | None = None,
    preview: PreviewConfig | None = None,
) -> ImageSetProvider:
    """Plan and sample the inputs once for all comparisons and preview grids on a split."""
    plan = ImageSetPlan.build(
        config.evaluation.image_sets,
        comparison_set_names=comparison_set_names(comparisons),
        preview=preview,
        runner=runner,
    )
    inputs = sample_image_sets(
        config,
        manifest_directory=config.manifest_directory,
        split=split,
        sets_to_sample=plan.sets_to_sample,
    )
    return ImageSetProvider(
        plan=plan,
        inputs=inputs,
        seed=derive_seed(config.evaluation.seed, split, "transforms"),
        runner=runner,
    )


def prepare_evaluation_pipeline(
    config: ExperimentConfig,
    *,
    split: Literal["validation", "test"],
    comparisons: dict[str, TwoSampleEvaluationConfig],
    runner: TranslationRunner | None = None,
) -> EvaluationPipeline:
    """Prepare a standalone or final test evaluation without training preview grids."""
    image_provider = prepare_image_provider(
        config, split=split, comparisons=comparisons, runner=runner
    )
    return EvaluationPipeline(
        config=config.evaluation, comparisons=comparisons, image_provider=image_provider
    )
