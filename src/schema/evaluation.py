"""Feature extractors, metrics and comparisons between image sets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from omegaconf import MISSING

from src.schema.image_sets import ImageSetsConfig


@dataclass
class ExtractorConfig:
    _target_: str = MISSING
    image_size: int = MISSING
    normalize_features: bool = MISSING


@dataclass
class DinoConfig(ExtractorConfig):
    _target_: str = "src.integrations.plb.extractors.dinov2"
    model_name: str = MISSING


@dataclass
class CEMConfig(ExtractorConfig):
    _target_: str = "src.integrations.plb.extractors.cem_resnet50"
    checkpoint_path: Path | None = None
    mean: list[float] | None = None
    std: list[float] | None = None


@dataclass
class KernelConfig:
    _target_: str = MISSING


@dataclass
class GaussianKernelConfig(KernelConfig):
    _target_: str = "external.PLB.evaluation.src.plbevaluation.metrics.GaussianKernel"
    bandwidths: list[float] = MISSING


@dataclass
class PolynomialKernelConfig(KernelConfig):
    _target_: str = "external.PLB.evaluation.src.plbevaluation.metrics.PolynomialKernel"
    degree: int = MISSING
    gamma: float | None = MISSING
    coef: float = MISSING


@dataclass
class MetricConfig:
    _target_: str = MISSING


@dataclass
class MMDConfig(MetricConfig):
    _target_: str = "external.PLB.evaluation.src.plbevaluation.metrics.MMD"
    kernel: KernelConfig = MISSING
    unbiased: bool = MISSING


@dataclass
class TwoSampleEvaluationConfig:
    """Compare several image sets against one reference using a list of metrics per extractor."""

    type: Literal["two_sample"] = MISSING
    reference: str = MISSING
    candidates: list[str] = MISSING
    metrics: dict[str, list[str]] = MISSING


def comparison_set_names(comparisons: dict[str, TwoSampleEvaluationConfig]) -> set[str]:
    """Collect direct references and candidates before resolving their dependencies."""
    names: set[str] = set()
    for comparison in comparisons.values():
        names.add(comparison.reference)
        names.update(comparison.candidates)
    return names


@dataclass
class TwoSampleValidationConfig:
    """Compare one candidate with a reference to track a single score across epochs."""

    type: Literal["two_sample"] = MISSING
    reference: str = MISSING
    candidate: str = MISSING
    extractor: str = MISSING
    metric: str = MISSING

    def to_evaluation(self) -> TwoSampleEvaluationConfig:
        return TwoSampleEvaluationConfig(
            type=self.type,
            reference=self.reference,
            candidates=[self.candidate],
            metrics={self.extractor: [self.metric]},
        )


@dataclass
class EvaluationConfig:
    seed: int = MISSING
    device: str = MISSING
    batch_size: int = MISSING
    num_samples: int = MISSING
    image_sets: ImageSetsConfig = MISSING
    extractors: dict[str, ExtractorConfig] = MISSING
    metrics: dict[str, MetricConfig] = MISSING

    def __post_init__(self) -> None:
        if self.num_samples < 1:
            raise ValueError("Expected a positive sample count")
        if self.batch_size < 1:
            raise ValueError("Expected positive batch size")

    def validate_comparisons(self, comparisons: dict[str, TwoSampleEvaluationConfig]) -> None:
        """Check that every comparison names available image sets, extractors and metrics."""
        image_sets = self.image_sets.sampled.keys() | self.image_sets.derived.keys()
        for name, evaluation in comparisons.items():
            for image_set in [evaluation.reference, *evaluation.candidates]:
                if image_set not in image_sets:
                    raise ValueError(f"Unknown image set {image_set} in {name}")

            for extractor, metrics in evaluation.metrics.items():
                if extractor not in self.extractors:
                    raise ValueError(f"Unknown extractor {extractor} in {name}")

                encoder = self.extractors[extractor]
                if isinstance(encoder, CEMConfig) and encoder.checkpoint_path is None:
                    raise ValueError(
                        f"Set evaluation.extractors.{extractor}.checkpoint_path to use CEM"
                    )

                for metric in metrics:
                    if metric not in self.metrics:
                        raise ValueError(f"Unknown metric {metric} in {name}")
