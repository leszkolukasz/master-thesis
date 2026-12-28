"""Structured Hydra schemas shared by the experiment scripts."""

from dataclasses import dataclass

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from src.schema.data import DatasetConfig, PreprocessingConfig, StorageConfig


@dataclass
class BaseConfig:
    seed: int = MISSING
    typecheck: bool = MISSING
    dataset: DatasetConfig = MISSING
    storage: StorageConfig = MISSING
    preprocessing: PreprocessingConfig = MISSING


@dataclass
class PrepareConfig(BaseConfig):
    verify_checksums: bool = MISSING


def register_configs() -> None:
    store = ConfigStore.instance()
    store.store(name="prepare_template", node=PrepareConfig, replace=True)
    store.store(group="schema/storage", name="paths", node=StorageConfig, replace=True)
    store.store(group="schema/dataset", name="plb", node=DatasetConfig, replace=True)
