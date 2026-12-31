"""Feature extractors, metrics and comparisons between image sets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from omegaconf import MISSING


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
    checkpoint_path: Path = MISSING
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
    type: Literal["two_sample"] = MISSING
    reference: str = MISSING
    candidates: list[str] = MISSING
    metrics: dict[str, list[str]] = MISSING
