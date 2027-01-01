"""Structured Hydra schemas shared by the experiment scripts."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from src.schema.data import (
    DatasetConfig,
    ManifestConfig,
    PreprocessingConfig,
    SpireConfig,
    Split,
    StorageConfig,
)
from src.schema.evaluation import (
    CEMConfig,
    DinoConfig,
    EMDinoConfig,
    EvaluationConfig,
    GaussianKernelConfig,
    MMDConfig,
    PolynomialKernelConfig,
    TwoSampleEvaluationConfig,
    TwoSampleValidationConfig,
    comparison_set_names,
)
from src.schema.models import CheckpointConfig, ModelConfig, UVCGANConfig
from src.schema.tracker import (
    MLFlowTrackerConfig,
    NullTrackerConfig,
    TrackerConfig,
    WandbTrackerConfig,
)
from src.schema.training import (
    InitializationConfig,
    PreviewConfig,
    TaskConfig,
    TrainingConfig,
    UVCGANTrainTaskConfig,
)


@dataclass
class BaseConfig:
    typecheck: bool = MISSING
    dataset: DatasetConfig = MISSING
    storage: StorageConfig = MISSING
    preprocessing: PreprocessingConfig = MISSING
    manifest_name: str = MISSING
    spire_name: str = MISSING

    def __post_init__(self) -> None:
        name = self.manifest_name
        if not name or Path(name).name != name or name == "..":
            raise ValueError("Expected a single manifest directory name")

    @property
    def manifest_directory(self) -> Path:
        return self.storage.manifests / self.manifest_name


@dataclass
class GenerateSpireConfig(BaseConfig):
    template: str = MISSING
    spire: SpireConfig = MISSING

    def __post_init__(self) -> None:
        if not self.template or Path(self.template).name != self.template or self.template == "..":
            raise ValueError("Expected a single SPIRE template directory name")


@dataclass
class PrepareConfig(BaseConfig):
    manifest: ManifestConfig = MISSING

    @property
    def synthetic_directories(self) -> dict[Split, Path]:
        root = self.dataset.synthetic_root
        sources = self.manifest.synthetic
        return {
            "train": root / sources.train,
            "validation": root / sources.validation,
            "test": root / sources.test,
        }


@dataclass
class ExperimentConfig(BaseConfig):
    tags: list[str] = MISSING
    tracker: TrackerConfig = MISSING
    evaluation: EvaluationConfig = MISSING


@dataclass
class EvaluateConfig(ExperimentConfig):
    split: Literal["validation", "test"] = MISSING
    comparisons: dict[str, TwoSampleEvaluationConfig] = MISSING
    preview_images_per_set: int = MISSING
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.preview_images_per_set < 0:
            raise ValueError("Expected a nonnegative preview size")

        self.evaluation.validate_comparisons(self.comparisons)
        requested = comparison_set_names(self.comparisons)
        self.evaluation.image_sets = self.evaluation.image_sets.select(requested)

        has_path = self.checkpoint.path is not None
        has_run = self.checkpoint.run_id is not None
        if has_path and has_run:
            raise ValueError("Provide exactly one of checkpoint.path or checkpoint.run_id")
        if not has_path and not has_run and self.evaluation.image_sets.uses_translation:
            raise ValueError("Provide exactly one of checkpoint.path or checkpoint.run_id")


@dataclass
class TrainConfig(ExperimentConfig):
    preview: PreviewConfig = MISSING
    validation: dict[str, TwoSampleValidationConfig] = MISSING
    test: dict[str, TwoSampleEvaluationConfig] = MISSING
    model: ModelConfig = MISSING
    task: TaskConfig = MISSING
    train: TrainingConfig = MISSING
    initialization: dict[str, InitializationConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        graph = self.evaluation.image_sets
        for grid, rows in self.preview.grids.items():
            if not grid.strip() or not rows:
                raise ValueError("Expected a named preview grid with at least one row")
            for row in rows:
                if row not in graph.sampled and row not in graph.derived:
                    raise ValueError(f"Unknown image set {row} in preview grid {grid}")

        for name in self.validation:
            if not name.strip() or name == "loss" or name.startswith("loss/"):
                raise ValueError(f"Expected a validation name outside val/loss, got {name!r}")

        self.evaluation.validate_comparisons(self.validation_comparisons)
        self.evaluation.validate_comparisons(self.test)

        if self.initialization and self.train.resume_from is not None:
            raise ValueError("Cannot combine initialization and resume_from")

    @property
    def validation_comparisons(self) -> dict[str, TwoSampleEvaluationConfig]:
        """Convert each named validation score into a comparison for the shared evaluator."""
        return {name: spec.to_evaluation() for name, spec in self.validation.items()}


def register_configs() -> None:
    """Register the typed Hydra settings used by the experiment scripts."""
    store = ConfigStore.instance()

    store.store(name="generate_spire_template", node=GenerateSpireConfig, replace=True)
    store.store(name="prepare_template", node=PrepareConfig, replace=True)
    store.store(name="train_template", node=TrainConfig, replace=True)
    store.store(name="evaluate_template", node=EvaluateConfig, replace=True)

    store.store(group="schema/task", name="uvcgan_train", node=UVCGANTrainTaskConfig, replace=True)
    store.store(group="schema/tracker", name="mlflow", node=MLFlowTrackerConfig, replace=True)
    store.store(group="schema/tracker", name="wandb", node=WandbTrackerConfig, replace=True)
    store.store(group="schema/tracker", name="none", node=NullTrackerConfig, replace=True)
    store.store(group="schema/model", name="uvcgan", node=UVCGANConfig, replace=True)
    store.store(group="schema/extractor", name="dino", node=DinoConfig, replace=True)
    store.store(group="schema/extractor", name="em_dino", node=EMDinoConfig, replace=True)
    store.store(group="schema/extractor", name="cem", node=CEMConfig, replace=True)
    store.store(group="schema/metric", name="mmd", node=MMDConfig, replace=True)
    store.store(group="schema/kernel", name="gaussian", node=GaussianKernelConfig, replace=True)
    store.store(group="schema/kernel", name="polynomial", node=PolynomialKernelConfig, replace=True)
    store.store(group="schema/storage", name="paths", node=StorageConfig, replace=True)
    store.store(group="schema/dataset", name="plb", node=DatasetConfig, replace=True)
    store.store(group="initialization", name="module", node=InitializationConfig, replace=True)
