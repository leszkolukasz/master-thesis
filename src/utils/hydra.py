from pathlib import Path
from typing import Any

from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from hydra.utils import instantiate as hydra_instantiate
from omegaconf import DictConfig, OmegaConf

_EXECUTION_WHITELIST = (
    "src.*",
    "torch.optim.*",
    "external.PLB.uvcgan.models.generator.vitunet.ViTUNetGenerator",
    "external.PLB.evaluation.src.plbevaluation.extractors.dino.DinoFeatureExtractor",
    "external.PLB.evaluation.src.plbevaluation.extractors.dino.EMDinoFeatureExtractor",
    "external.PLB.evaluation.src.plbevaluation.extractors.cem.CEMResNet50FeatureExtractor",
    "external.PLB.evaluation.src.plbevaluation.metrics.*",
)


class typed_instantiate[T]:
    """Build the object described by a Hydra config with a caller-specified return type."""

    def __new__(cls, config: Any, *args: Any, **kwargs: Any) -> T:
        kwargs.setdefault("_execution_whitelist_", _EXECUTION_WHITELIST)
        return hydra_instantiate(config, *args, **kwargs)


def typed_config[T](cfg: DictConfig, expected_type: type[T]) -> T:
    """Resolve Hydra settings into a Python object and check its type."""
    config = OmegaConf.to_object(cfg)
    if not isinstance(config, expected_type):
        raise TypeError(f"Expected {expected_type.__name__}")

    return config


def multirun_group() -> str | None:
    """Return a shared tracker group name for every job in one Hydra multirun."""
    config = HydraConfig.get()
    if config.mode is not RunMode.MULTIRUN:
        return None

    sweep_dir = Path(str(config.sweep.dir))
    return f"{sweep_dir.parent.name}_{sweep_dir.name}"
