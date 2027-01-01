"""Check the PLB data and save the splits that training and evaluation will share."""

from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig

from src.data.datasets.experimental import (
    BackgroundDataset,
    ExperimentalDataset,
    read_background_records,
    read_experimental_records,
)
from src.data.datasets.synthetic import SyntheticDataset
from src.data.manifests import load_experimental_splits, save_manifest
from src.integrations.plb.transforms import evaluation_transform
from src.schema import PrepareConfig, register_configs
from src.utils import setup_logging
from src.utils.hydra import typed_config
from src.utils.progress import log_step
from src.utils.typecheck import configure_runtime_typecheck

register_configs()


@hydra.main(config_path="../../configs", config_name="prepare")
def main(cfg: DictConfig) -> None:
    config = typed_config(cfg, PrepareConfig)

    setup_logging()
    configure_runtime_typecheck(config.typecheck)
    dataset = config.dataset
    transform = evaluation_transform(config.preprocessing)

    with log_step("Checking SPIRE and TEM inputs"):
        synthetic_sample_counts: dict[Path, int] = {}
        for split, synthetic_directory in config.synthetic_directories.items():
            if not (dataset.root / synthetic_directory / "metadata.json").is_file():
                hint = " Run 'just generate_spire' first." if split == "test" else ""
                raise FileNotFoundError(
                    f"Missing SPIRE {split} source {synthetic_directory}.{hint}"
                )

            synthetic = SyntheticDataset(
                directory=dataset.root / synthetic_directory,
                transform=transform,
            )
            synthetic_sample_counts[synthetic_directory] = len(synthetic)
            logger.info(
                "{} samples in {}, first image {}",
                len(synthetic),
                synthetic_directory,
                synthetic[0].image.shape,
            )

        experimental_records = read_experimental_records(
            dataset, config.preprocessing.image_size_nm
        )
        experimental = ExperimentalDataset(
            directory=dataset.root / dataset.experimental_images,
            records=experimental_records,
            transform=transform,
        )
        if not len(experimental):
            raise ValueError("No eligible TEM images")

        logger.info(
            "{} eligible TEM images, first image {}", len(experimental), experimental[0].image.shape
        )

    with log_step("Checking TEM backgrounds"):
        background_records = read_background_records(dataset, config.preprocessing.image_size_nm)
        backgrounds = BackgroundDataset(
            directory=dataset.root / dataset.background_images,
            records=background_records,
            transform=transform,
        )
        if not len(backgrounds):
            raise ValueError("No eligible TEM backgrounds")

        logger.info(
            "{} unique eligible backgrounds, first image {}",
            len(backgrounds),
            backgrounds[0].image.shape,
        )

    with log_step("Preparing experiment manifest"):
        manifest_directory = save_manifest(
            config,
            experimental_records=experimental_records,
            background_records=background_records,
            synthetic_sample_counts=synthetic_sample_counts,
        )
        experimental_splits = load_experimental_splits(manifest_directory, dataset)
        logger.info(
            "Verified {} with TEM counts {}",
            manifest_directory,
            {split: len(samples) for split, samples in experimental_splits.items()},
        )


if __name__ == "__main__":
    main()
