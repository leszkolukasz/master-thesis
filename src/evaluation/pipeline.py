"""Run the same image comparisons during validation, testing and standalone evaluation."""

from collections.abc import Mapping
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
from src.evaluation.image_sets import (
    EvaluationInputs,
    derivation_order,
    derive_image_sets,
    sample_image_sets,
)
from src.evaluation.runner import TranslationRunner
from src.schema import EvaluateConfig, ExperimentConfig
from src.schema.evaluation import EvaluationConfig, TwoSampleEvaluationConfig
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
    """Compare image sets using the current model and a fixed sample of input images.

    Reuse this evaluator across epochs to keep the inputs and their embeddings
    fixed while scoring fresh translations.
    """

    def __init__(
        self,
        config: EvaluationConfig,
        *,
        comparisons: dict[str, TwoSampleEvaluationConfig],
        inputs: EvaluationInputs,
        seed: int,
        translator: TranslationRunner | None,
    ) -> None:
        # Preview-only translations should never run over the full metric batches.
        requested = {
            name for spec in comparisons.values() for name in (spec.reference, *spec.candidates)
        }
        self.graph = config.image_sets.select(requested)
        self.order = derivation_order(self.graph, translator=translator)
        self.seed = seed
        self.inputs = inputs
        self.evaluator = build_evaluator(config, comparisons)
        self.translator = translator
        self.cache = build_feature_cache(config, comparisons, inputs.image_sets)

    def evaluate(self) -> EvaluationOutput:
        # Needs to be rederived as model's weights have changed.
        """Run the comparisons and return the scores together with the images used."""
        derived = derive_image_sets(
            self.inputs.image_sets,
            graph=self.graph,
            order=self.order,
            seed=self.seed,
            translator=self.translator,
        )

        with self.cache.evaluation(derived) as features:
            results = self.evaluator.evaluate(features)

        return EvaluationOutput(results=results, image_sets=self.inputs.image_sets | derived)


def prepare_evaluation(
    config: ExperimentConfig,
    *,
    split: Literal["validation", "test"],
    comparisons: dict[str, TwoSampleEvaluationConfig],
    translator: TranslationRunner | None = None,
) -> ModelEvaluator:
    """Sample a dataset split and prepare an evaluator for the requested comparisons."""
    inputs = sample_image_sets(
        config,
        manifest_directory=config.manifest_directory,
        split=split,
        image_sets=config.evaluation.image_sets,
    )
    return ModelEvaluator(
        config=config.evaluation,
        comparisons=comparisons,
        inputs=inputs,
        seed=derive_seed(config.evaluation.seed, split, "transforms"),
        translator=translator,
    )
