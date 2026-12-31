"""Construct PLB evaluation components from a composed Hydra experiment."""

from collections.abc import Mapping

import torch

from external.PLB.evaluation.src.plbevaluation.evaluator import (
    Evaluator,
    TwoSampleEvaluation,
    TwoSampleMetric,
)
from external.PLB.evaluation.src.plbevaluation.extractors import Extractor, FeatureCache
from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.evaluation.translation import TranslationModel, Translator
from src.schema import EvaluateConfig
from src.schema.image_sets import TranslateConfig
from src.utils.hydra import typed_instantiate


def build_evaluator(config: EvaluateConfig) -> Evaluator:
    """Instantiate each selected metric and its kernel once across comparisons."""
    comparisons = {
        name: TwoSampleEvaluation(
            reference=spec.reference, candidates=spec.candidates, metrics=spec.metrics
        )
        for name, spec in config.evaluations.items()
    }
    selected = {
        metric
        for comparison in comparisons.values()
        for names in comparison.metrics.values()
        for metric in names
    }
    metrics = {
        name: typed_instantiate[TwoSampleMetric](spec)
        for name, spec in config.metrics.items()
        if name in selected
    }
    return Evaluator(metrics=metrics, evaluations=comparisons)


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def build_translators(config: EvaluateConfig) -> dict[str, Translator]:
    """Share one model per translator name across all derived sets."""
    selected = {
        step.translator
        for spec in config.image_sets.derived.values()
        for step in spec.steps
        if isinstance(step, TranslateConfig)
    }
    return {
        name: Translator(
            model=typed_instantiate[TranslationModel](spec),
            batch_size=config.batch_size,
            device=_resolve_device(config.device),
        )
        for name, spec in config.translators.items()
        if name in selected
    }


def build_feature_cache(config: EvaluateConfig, fixed_sets: Mapping[str, ImageSet]) -> FeatureCache:
    """Load only requested encoders and keep generator outputs out of the fixed cache."""
    selected = {name for evaluation in config.evaluations.values() for name in evaluation.metrics}
    extractors = {
        name: typed_instantiate[Extractor](spec)
        for name, spec in config.extractors.items()
        if name in selected
    }
    return FeatureCache(
        fixed_sets=fixed_sets,
        extractors=extractors,
        batch_size=config.batch_size,
        device=_resolve_device(config.device),
    )
