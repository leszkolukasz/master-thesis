"""Run the same image comparisons during validation, testing and standalone evaluation."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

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
from src.schema.evaluation import EvaluationConfig, TwoSampleEvaluationConfig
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
    """Load the translator for standalone evaluation, or return None for runs without one."""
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


class ModelEvaluator:
    """Compare the current model against the same reference images across epochs."""

    def __init__(
        self,
        config: EvaluationConfig,
        *,
        comparisons: dict[str, TwoSampleEvaluationConfig],
        provider: ImageSetProvider,
    ) -> None:
        self.provider = provider
        self.evaluator = build_evaluator(config, comparisons) if comparisons else None
        self.cache = build_feature_cache(config, comparisons, provider.fixed)

    @contextmanager
    def run(self) -> Generator[EvaluationOutput]:
        """Compute scores and keep the same translations available for optional previews."""
        with self.provider.evaluation() as images:
            outputs = images.metric_outputs()
            results: list[EvaluationResult] = []
            if self.evaluator is not None:
                with self.cache.evaluation(outputs) as features:
                    results = self.evaluator.evaluate(features)

            yield EvaluationOutput(results=results, image_sets=images.fixed | outputs)

    def evaluate(self) -> EvaluationOutput:
        """Run a single evaluation and return the scores and images used."""
        with self.run() as output:
            return output


def prepare_evaluator(
    config: ExperimentConfig,
    *,
    split: Literal["validation", "test"],
    comparisons: dict[str, TwoSampleEvaluationConfig],
    translator: TranslationRunner | None = None,
    preview: PreviewConfig | None = None,
) -> ModelEvaluator:
    """Sample a dataset split and prepare an evaluator for the requested comparisons."""
    requested_image_sets = {
        name for spec in comparisons.values() for name in (spec.reference, *spec.candidates)
    }
    plan = ImageSetPlan.build(
        config.evaluation.image_sets,
        metric_sets=requested_image_sets,
        preview=preview,
        translator=translator,
    )
    inputs = sample_image_sets(
        config,
        manifest_directory=config.manifest_directory,
        split=split,
        image_sets=plan.samples,
    )
    provider = ImageSetProvider(
        plan=plan,
        inputs=inputs,
        seed=derive_seed(config.evaluation.seed, split, "transforms"),
        translator=translator,
    )
    return ModelEvaluator(config=config.evaluation, comparisons=comparisons, provider=provider)
