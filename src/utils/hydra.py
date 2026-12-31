from typing import Any

from hydra.utils import instantiate as hydra_instantiate
from omegaconf import DictConfig, OmegaConf

_EXECUTION_WHITELIST = (
    "src.*",
    "torch.optim.*",
    "external.PLB.uvcgan.models.generator.vitunet.ViTUNetGenerator",
    "external.PLB.evaluation.src.plbevaluation.extractors.encoders.DinoFeatureExtractor",
    "external.PLB.evaluation.src.plbevaluation.extractors.encoders.CEMResNet50FeatureExtractor",
    "external.PLB.evaluation.src.plbevaluation.metrics.*",
)


class typed_instantiate[T]:
    """Instantiate a Hydra config while pinning the result type, since Hydra returns ``Any``."""

    def __new__(cls, config: Any, *args: Any, **kwargs: Any) -> T:
        kwargs.setdefault("_execution_whitelist_", _EXECUTION_WHITELIST)
        return hydra_instantiate(config, *args, **kwargs)


def typed_config[T](cfg: DictConfig, expected_type: type[T]) -> T:
    """Resolve a structured Hydra config and verify the resulting object type."""
    config = OmegaConf.to_object(cfg)
    if not isinstance(config, expected_type):
        raise TypeError(f"Expected {expected_type.__name__}")

    return config
