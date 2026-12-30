import hashlib
import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf

from src.schema import PrepareConfig, register_configs
from src.scripts.prepare import validate_dataset
from src.utils.progress import log_step, track


def prepare_config(*overrides: str) -> PrepareConfig:
    register_configs()
    root = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(root)):
        config = OmegaConf.to_object(compose(config_name="prepare", overrides=list(overrides)))
    assert isinstance(config, PrepareConfig)
    return config


def test_defaults() -> None:
    config = prepare_config()
    assert config.dataset.root == Path("data/raw/plb")
    assert config.verify_checksums and config.typecheck


@pytest.mark.parametrize("override", ["dataset.typo=true", "seed=invalid", "verify_checksums=bad"])
def test_invalid_override(override: str) -> None:
    with pytest.raises(ConfigCompositionException):
        prepare_config(override)


def test_manifest(tmp_path: Path) -> None:
    config = prepare_config(f"dataset.root={tmp_path}")
    with pytest.raises(FileNotFoundError):
        validate_dataset(config)
    image = tmp_path / "sample"
    image.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    (tmp_path / "download_manifest.json").write_text(json.dumps({"sha256": {"sample": digest}}))
    assert validate_dataset(config) == 1
    image.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        validate_dataset(config)
    config.verify_checksums = False
    assert validate_dataset(config) == 1
    image.unlink()
    with pytest.raises(ValueError, match="Missing"):
        validate_dataset(config)


def test_nested_progress_after_failure() -> None:
    with pytest.raises(RuntimeError), log_step("Preparing"):
        for _ in track(sequence=[1], description="Reading"):
            raise RuntimeError
    with log_step("Retry"):
        assert list(track(sequence=[1, 2], description="Reading")) == [1, 2]
