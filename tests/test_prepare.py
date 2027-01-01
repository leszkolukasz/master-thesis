import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf

from src.schema import GenerateSpireConfig, PrepareConfig, register_configs
from src.utils.progress import log_step, track


def prepare_config(*overrides: str) -> PrepareConfig:
    register_configs()
    root = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(root)):
        config = OmegaConf.to_object(compose(config_name="prepare", overrides=list(overrides)))
    assert isinstance(config, PrepareConfig)
    return config


def test_spire_output_matches_prepare_input() -> None:
    prepare = prepare_config()
    root = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(root)):
        generate = OmegaConf.to_object(
            compose(config_name="generate_spire", overrides=["storage.spire_cache=scratch/spire"])
        )

    assert isinstance(generate, GenerateSpireConfig)
    assert generate.spire.build_dir == Path("scratch/spire")
    output = generate.dataset.root / generate.dataset.synthetic_root / generate.spire.name
    assert output == prepare.dataset.root / prepare.synthetic_directories["test"]
    assert generate.template == prepare.manifest.synthetic.validation

    custom = prepare_config("manifest.synthetic.test=larger")
    assert custom.synthetic_directories["test"] == Path("synthetic/larger")


def test_manifest_override() -> None:
    config = prepare_config("manifest_name=pilot")
    assert config.manifest_directory == config.storage.manifests / "pilot"
    with pytest.raises(ValueError, match="manifest directory"):
        prepare_config("manifest_name=../pilot")


def test_defaults() -> None:
    config = prepare_config()
    assert config.dataset.root == Path("data/raw/plb")
    assert config.typecheck


@pytest.mark.parametrize(
    "override", ["dataset.typo=true", "manifest.seed=invalid", "typecheck=bad"]
)
def test_invalid_override(override: str) -> None:
    with pytest.raises(ConfigCompositionException):
        prepare_config(override)


def test_nested_progress_after_failure() -> None:
    with pytest.raises(RuntimeError), log_step("Preparing"):
        for _ in track(sequence=[1], description="Reading"):
            raise RuntimeError
    with log_step("Retry"):
        assert list(track(sequence=[1, 2], description="Reading")) == [1, 2]


def test_spire_dataset_reuse(tmp_path: Path) -> None:
    from dataclasses import replace
    from unittest.mock import patch

    import numpy as np

    from src.integrations.spire.generation import GeneratedMetadata, generate_synthetic
    from src.schema.data import SpireConfig

    template = tmp_path / "synthetic" / "validation"
    template.mkdir(parents=True)
    metadata = {
        "n_files": 1,
        "n_images_per_file": 10,
        "fixed_paramters": {
            "structure_type": 1,
            "W": 4,
            "image_depth": 75,
            "membrane_distance": 0.0,
            "membrane_thickness": 5.0,
            "slice_height": 8,
            "slice_thickness": 70.0,
            "slice_width": 8,
        },
        "random_params_ranges": {
            "slice_position": "dynamic",
            "unit_cell_scale_nm": [50, 120],
            "volume_proportion": [0.15, 0.5],
        },
        "params_list": ["uc_scale_ab", "channel_vol_prop", "slice_position", "h", "k", "l"],
        "nm_per_pixel": 2.0,
        "image_size_px": 4,
    }
    (template / "metadata.json").write_text(json.dumps(metadata))
    config = SpireConfig(
        build_dir=tmp_path / "build", name="held_out", seed=42, samples=2, workers=1
    )
    images = np.arange(32, dtype=np.uint8).reshape(2, 4, 4)

    with (
        patch("src.integrations.spire.generation.build_spire") as build,
        patch(
            "src.integrations.spire.generation.render_shard",
            side_effect=lambda path, **kwargs: np.save(path, images),
        ),
    ):
        directory = generate_synthetic(config, template=template)
        assert directory == template.parent / config.name
        saved = GeneratedMetadata.model_validate_json((directory / "metadata.json").read_bytes())
        assert "sha256" not in json.loads((directory / "metadata.json").read_text())
        assert saved.seed == config.seed and saved.n_images_per_file == config.samples
        assert saved.fixed_parameters.width_px == saved.image_size_px
        labels = np.load(directory / "params_0.npy")
        assert labels.shape == (2, 6) and labels.dtype == np.float32
        with patch("src.integrations.spire.generation.sample_diamond") as sample:
            assert generate_synthetic(replace(config, workers=2), template=template) == directory
            sample.assert_not_called()
        with pytest.raises(FileExistsError, match="spire.name"):
            generate_synthetic(replace(config, seed=43), template=template)

        with (directory / "images_0.npy").open("r+b") as stream:
            stream.truncate(stream.seek(0, 2) - 1)
        with pytest.raises(ValueError):
            generate_synthetic(config, template=template)
        build.assert_called_once_with(config.build_dir, workers=1)


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_synthetic_source_required(split: str) -> None:
    from omegaconf.errors import MissingMandatoryValue

    with pytest.raises(MissingMandatoryValue):
        prepare_config(f"manifest.synthetic.{split}=???")
