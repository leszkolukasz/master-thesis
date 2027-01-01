"""Generate a labeled SPIRE dataset using an existing dataset as a template."""

import hydra
from loguru import logger
from omegaconf import DictConfig

from src.integrations.spire.generation import generate_synthetic
from src.schema import GenerateSpireConfig, register_configs
from src.utils import setup_logging
from src.utils.hydra import typed_config

register_configs()


@hydra.main(config_path="../../configs", config_name="generate_spire")
def main(cfg: DictConfig) -> None:
    config = typed_config(cfg, GenerateSpireConfig)

    setup_logging()
    template = config.dataset.root / config.dataset.synthetic_root / config.template
    directory = generate_synthetic(config.spire, template=template)
    logger.info("{} SPIRE projections ready in {}", config.spire.samples, directory)


if __name__ == "__main__":
    main()
