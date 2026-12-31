import hashlib
import json
from pathlib import Path

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from src.data.datasets.experimental import (
    BackgroundDataset,
    ExperimentalDataset,
    read_background_records,
    read_experimental_records,
)
from src.data.datasets.synthetic import SyntheticDataset
from src.data.manifests import load_experimental_splits, save_manifest
from src.schema import PrepareConfig, register_configs
from src.utils import setup_logging
from src.utils.progress import log_step, track
from src.utils.typecheck import configure_runtime_typecheck, runtime_check


@runtime_check
def validate_dataset(config: PrepareConfig) -> int:
    root = config.dataset.root.resolve()
    if config.dataset.download_manifest is None:
        raise ValueError("Missing download manifest path")
    manifest = root / config.dataset.download_manifest
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Run 'just download' or set dataset.root.")

    entries = json.loads(manifest.read_text()).get("sha256")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"Missing file checksums in {manifest}")

    for name in track(sequence=sorted(entries), description="Checking files"):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or invalid file: {name}")

        if config.verify_checksums:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != entries[name]:
                    raise ValueError(f"Checksum mismatch: {name}")

    return len(entries)


register_configs()


@hydra.main(config_path="../../configs", config_name="prepare")
def main(cfg: DictConfig) -> None:
    from src.integrations.plb.transforms import evaluation_transform

    config = OmegaConf.to_object(cfg)
    if not isinstance(config, PrepareConfig):
        raise TypeError("Expected PrepareConfig")

    setup_logging()
    configure_runtime_typecheck(config.typecheck)
    dataset = config.dataset
    transform = evaluation_transform(config.preprocessing)

    if dataset.download_manifest is not None:
        with log_step("Validating PLB download"):
            checked_file_count = validate_dataset(config)
            logger.info("Checked {} files under {}", checked_file_count, dataset.root)

    with log_step("Checking SPIRE and TEM inputs"):
        synthetic_sample_counts: dict[Path, int] = {}
        for synthetic_directory in dataset.synthetic:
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
