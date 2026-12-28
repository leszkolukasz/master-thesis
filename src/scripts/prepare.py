import hashlib
import json

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from src.data.datasets.experimental import ExperimentalDataset
from src.data.datasets.synthetic import SyntheticDataset
from src.data.transforms import evaluation_transform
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

    for name in track(sorted(entries), "Checking files"):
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
    config = OmegaConf.to_object(cfg)
    if not isinstance(config, PrepareConfig):
        raise TypeError("Expected PrepareConfig")

    setup_logging()
    configure_runtime_typecheck(config.typecheck)
    dataset = config.dataset
    transform = evaluation_transform(config.preprocessing)

    if dataset.download_manifest is not None:
        with log_step("Validating PLB download"):
            count = validate_dataset(config)
            logger.info("Checked {} files under {}", count, dataset.root)

    with log_step("Checking SPIRE and TEM inputs"):
        for location in dataset.synthetic:
            synthetic = SyntheticDataset(
                dataset.root / location,
                transform,
            )
            logger.info(
                "{} samples in {}, first image {}",
                len(synthetic),
                location,
                synthetic[0].image.shape,
            )

        experimental = ExperimentalDataset(dataset, config.preprocessing.image_size_nm, transform)
        if not len(experimental):
            raise ValueError("No eligible TEM images")

        logger.info(
            "{} eligible TEM images, first image {}", len(experimental), experimental[0].image.shape
        )


if __name__ == "__main__":
    main()
