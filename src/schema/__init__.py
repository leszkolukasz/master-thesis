"""Structured Hydra schemas shared by the experiment scripts."""

from dataclasses import dataclass, field
from typing import Literal

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from src.schema.data import DatasetConfig, ManifestConfig, PreprocessingConfig, StorageConfig
from src.schema.evaluation import (
    CEMConfig,
    DinoConfig,
    ExtractorConfig,
    GaussianKernelConfig,
    MetricConfig,
    MMDConfig,
    PolynomialKernelConfig,
    TwoSampleEvaluationConfig,
)
from src.schema.image_sets import ImageSetsConfig
from src.schema.tracker import (
    MLFlowTrackerConfig,
    NullTrackerConfig,
    TrackerConfig,
    WandbTrackerConfig,
)
from src.schema.translators import RandomUVCGANConfig, TranslatorConfig


@dataclass
class BaseConfig:
    seed: int = MISSING
    typecheck: bool = MISSING
    dataset: DatasetConfig = MISSING
    storage: StorageConfig = MISSING
    preprocessing: PreprocessingConfig = MISSING


@dataclass
class PrepareConfig(BaseConfig):
    manifest: ManifestConfig = MISSING
    verify_checksums: bool = MISSING


@dataclass
class EvaluateConfig(BaseConfig):
    tags: list[str] = MISSING
    tracker: TrackerConfig = MISSING
    manifest_name: str = MISSING
    split: Literal["validation", "test"] = MISSING
    device: str = MISSING
    batch_size: int = MISSING
    preview_images_per_set: int = MISSING
    image_sets: ImageSetsConfig = MISSING
    extractors: dict[str, ExtractorConfig] = MISSING
    metrics: dict[str, MetricConfig] = MISSING
    evaluations: dict[str, TwoSampleEvaluationConfig] = MISSING
    translators: dict[str, TranslatorConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("Expected positive batch size")

        if self.preview_images_per_set < 0:
            raise ValueError("Expected a nonnegative preview size")

        image_sets = self.image_sets.sampled.keys() | self.image_sets.derived.keys()
        for name, evaluation in self.evaluations.items():
            for image_set in [evaluation.reference, *evaluation.candidates]:
                if image_set not in image_sets:
                    raise ValueError(f"Unknown image set {image_set} in {name}")

            for extractor, metrics in evaluation.metrics.items():
                if extractor not in self.extractors:
                    raise ValueError(f"Unknown extractor {extractor} in {name}")
                for metric in metrics:
                    if metric not in self.metrics:
                        raise ValueError(f"Unknown metric {metric} in {name}")


def register_configs() -> None:
    store = ConfigStore.instance()
    store.store(group="schema/tracker", name="mlflow", node=MLFlowTrackerConfig, replace=True)
    store.store(group="schema/tracker", name="wandb", node=WandbTrackerConfig, replace=True)
    store.store(group="schema/tracker", name="none", node=NullTrackerConfig, replace=True)
    store.store(name="evaluate_template", node=EvaluateConfig, replace=True)
    store.store(
        group="schema/translators", name="uvcgan_random", node=RandomUVCGANConfig, replace=True
    )
    store.store(group="schema/extractor", name="dinov2", node=DinoConfig, replace=True)
    store.store(group="schema/extractor", name="cem", node=CEMConfig, replace=True)
    store.store(group="schema/metric", name="mmd", node=MMDConfig, replace=True)
    store.store(group="schema/kernel", name="gaussian", node=GaussianKernelConfig, replace=True)
    store.store(group="schema/kernel", name="polynomial", node=PolynomialKernelConfig, replace=True)
    store.store(name="prepare_template", node=PrepareConfig, replace=True)
    store.store(group="schema/storage", name="paths", node=StorageConfig, replace=True)
    store.store(group="schema/dataset", name="plb", node=DatasetConfig, replace=True)
