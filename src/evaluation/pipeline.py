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
from src.schema import EvaluateConfig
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


def build_feature_cache(config: EvaluateConfig, fixed_sets: Mapping[str, ImageSet]) -> FeatureCache:
    """Load only requested encoders and keep generator outputs out of the fixed cache."""
    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    selected = {name for evaluation in config.evaluations.values() for name in evaluation.metrics}
    extractors = {
        name: typed_instantiate[Extractor](spec)
        for name, spec in config.extractors.items()
        if name in selected
    }
    return FeatureCache(
        fixed_sets=fixed_sets, extractors=extractors, batch_size=config.batch_size, device=device
    )
