import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.datasets.experimental import ExperimentalDataset
from src.data.datasets.synthetic import SyntheticDataset
from src.data.transforms import SourceImage, center_crop, evaluation_transform
from src.schema.data import PreprocessingConfig
from tests.test_prepare import prepare_config


def test_synthetic_shards(tmp_path: Path) -> None:
    metadata = dict(
        n_files=2,
        n_images_per_file=1,
        image_size_px=4,
        nm_per_pixel=2,
        params_list=["l", "k", "h", "slice_position", "channel_vol_prop", "uc_scale_ab"],
    )
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))

    for i in range(2):
        np.save(tmp_path / f"images_{i}.npy", np.full((1, 4, 4), 255 * i, dtype=np.uint8))
        np.save(
            tmp_path / f"params_{i}.npy", np.array([[3, 2, -1, 4, 0.25, 70 + i]], dtype=np.float32)
        )

    dataset = SyntheticDataset(tmp_path, evaluation_transform(PreprocessingConfig(2, 2)))
    assert len(dataset) == 2
    assert dataset[0].image.max() == 0
    sample = pickle.loads(pickle.dumps(dataset))[1]
    assert sample.image.min() == 1
    assert sample.parameters.uc_scale_ab == 71
    assert sample.parameters.h == -1
    assert sample.parameters.l == 3

    with pytest.raises(IndexError):
        dataset[2]

    np.save(tmp_path / "params_1.npy", np.zeros((2, 6), dtype=np.float32))
    with pytest.raises(ValueError, match="parameter layout"):
        SyntheticDataset(tmp_path, evaluation_transform(PreprocessingConfig(2, 2)))


def test_tem_physical_filter(tmp_path: Path) -> None:
    config = prepare_config(f"dataset.root={tmp_path}", "preprocessing.image_size=2")
    directory = tmp_path / config.dataset.experimental_images
    directory.mkdir(parents=True)
    Image.new("RGB", (8, 8), "white").save(directory / "a.png")
    (tmp_path / config.dataset.experimental_metadata).write_text(
        "filename,raw_png,resolution_px_nm,width,height\na.png,source.png,2,8,8\nb.png,other.png,2,7,8\n"
    )

    dataset = ExperimentalDataset(
        config.dataset,
        config.preprocessing.image_size_nm,
        evaluation_transform(config.preprocessing),
    )
    assert len(dataset) == 1
    assert dataset[0].raw_png == "source.png"
    assert torch.equal(dataset[0].image, torch.ones((1, 2, 2)))


def test_center_crop() -> None:
    image = np.arange(24, dtype=np.uint8).reshape(4, 6)
    result = center_crop(image, 2)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(np.asarray(result), [[8, 9], [14, 15]])

    with pytest.raises(ValueError):
        center_crop(image, 5)


def test_full_dataset_config() -> None:
    config = prepare_config("dataset=plb")
    assert config.dataset.download_manifest is None
    assert config.preprocessing.image_size_nm == 192


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("filename", " "),
        ("raw_png", ""),
        ("resolution_px_nm", "nan"),
        ("resolution_px_nm", "inf"),
        ("resolution_px_nm", "0"),
        ("width", "-1"),
        ("height", "bad"),
        ("img_number", "0"),
        ("score", "nan"),
    ],
)
def test_invalid_tem_metadata(tmp_path: Path, field: str, value: str) -> None:
    config = prepare_config(f"dataset.root={tmp_path}")
    metadata = tmp_path / config.dataset.experimental_metadata
    metadata.parent.mkdir(parents=True)

    row = dict(
        filename="a.jpg",
        raw_png="source.png",
        resolution_px_nm="2",
        width="8",
        height="8",
        img_number="1",
        score="0.8",
    )
    row[field] = value
    metadata.write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n")

    # Invalid records must fail even when the crop would be too small to keep.
    with pytest.raises(ValueError, match=r"(?s)metadata\.csv:2.*" + field):
        ExperimentalDataset(
            config.dataset,
            config.preprocessing.image_size_nm,
            evaluation_transform(config.preprocessing),
        )


def test_normalization_uses_full_byte_range() -> None:
    image = np.full((3, 3), [8, 128, 200], dtype=np.uint8)
    result = evaluation_transform(PreprocessingConfig(3, 2))(SourceImage(image, 0.5))
    torch.testing.assert_close(result, torch.tensor([[[8, 128, 200]]]).expand(1, 3, 3) / 255)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_files", 0),
        ("n_images_per_file", -1),
        ("image_size_px", 1.5),
        ("nm_per_pixel", 0),
        ("nm_per_pixel", float("inf")),
        ("params_list", ["h"]),
        ("params_list", ["uc_scale_ab", "channel_vol_prop", "slice_position", "h", "k", "l", "h"]),
    ],
)
def test_invalid_spire_metadata(tmp_path: Path, field: str, value: object) -> None:
    metadata: dict[str, object] = dict(
        n_files=1,
        n_images_per_file=2,
        image_size_px=4,
        nm_per_pixel=2,
        params_list=["uc_scale_ab", "channel_vol_prop", "slice_position", "h", "k", "l"],
    )
    metadata[field] = value
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))

    with pytest.raises(ValueError, match=r"(?s)metadata\.json.*" + field):
        SyntheticDataset(tmp_path, evaluation_transform(PreprocessingConfig(2, 2)))


def test_evaluation_rescales_before_cropping() -> None:
    transform = evaluation_transform(PreprocessingConfig(image_size=2, nm_per_pixel=2))
    image = np.arange(16, dtype=np.uint8).reshape(4, 4) * 2

    native = transform(SourceImage(image, pixels_per_nm=0.5))
    downsampled = transform(SourceImage(image, pixels_per_nm=1.0))

    torch.testing.assert_close(native, torch.tensor([[[10, 12], [18, 20]]]) / 255)
    torch.testing.assert_close(downsampled, torch.tensor([[[5, 9], [21, 25]]]) / 255)
