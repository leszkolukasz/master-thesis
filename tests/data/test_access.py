import json
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import Float32
from PIL import Image
from torchvision.transforms import ToTensor

from src.data.datasets.experimental import (
    BackgroundDataset,
    ExperimentalDataset,
    read_background_records,
    read_experimental_records,
)
from src.data.datasets.synthetic import SyntheticDataset
from src.data.types import SourceImage
from src.utils import runtime_check
from tests.test_prepare import prepare_config


@runtime_check
def tensor_only(source: SourceImage) -> Float32[torch.Tensor, "1 H W"]:
    """Isolate reader tests from the private PLB preprocessing code."""
    return ToTensor()(source.pixels.copy())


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

    dataset = SyntheticDataset(directory=tmp_path, transform=tensor_only)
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
        SyntheticDataset(directory=tmp_path, transform=tensor_only)


def test_tem_physical_filter(tmp_path: Path) -> None:
    config = prepare_config(f"dataset.root={tmp_path}", "preprocessing.image_size=2")
    directory = tmp_path / config.dataset.experimental_images
    directory.mkdir(parents=True)
    Image.new("RGB", (8, 8), "white").save(directory / "a.png")
    (tmp_path / config.dataset.experimental_metadata).write_text(
        "filename,raw_png,resolution_px_nm,width,height\na.png,source.png,2,8,8\nb.png,other.png,2,7,8\n"
    )

    dataset = ExperimentalDataset(
        directory=directory,
        records=read_experimental_records(config.dataset, config.preprocessing.image_size_nm),
        transform=tensor_only,
    )
    assert len(dataset) == 1
    assert dataset[0].raw_png == "source.png"
    assert torch.equal(dataset[0].image, torch.ones((1, 8, 8)))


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
        read_experimental_records(config.dataset, config.preprocessing.image_size_nm)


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
        SyntheticDataset(directory=tmp_path, transform=tensor_only)


def test_background_filter_uses_decoded_size_and_unique_pixels(tmp_path: Path) -> None:
    dataset = prepare_config(f"dataset.root={tmp_path}").dataset
    directory = tmp_path / dataset.background_images
    directory.mkdir(parents=True)
    for name in ("a.png", "copy.png"):
        Image.new("L", (8, 8), 255).save(directory / name)
    Image.new("L", (7, 8), 0).save(directory / "small.png")
    (tmp_path / dataset.background_metadata).write_text(
        "filename,fileset,original_filename,resolution_px_nm,width,height\n"
        "a.png,first,a.png,2,7,8\n"
        "copy.png,second,a.png,2,8,8\n"
        "small.png,first,small.png,2,8,8\n"
    )

    records = read_background_records(dataset, min_size_nm=4)
    backgrounds = BackgroundDataset(directory=directory, records=records, transform=tensor_only)
    assert len(backgrounds) == 1
    assert records[0].width == 8
    assert records[0].fileset == "first"
    assert backgrounds[0].sample_id == "a.png"
    assert torch.equal(backgrounds[0].image, torch.ones((1, 8, 8)))


def test_invalid_background_metadata(tmp_path: Path) -> None:
    dataset = prepare_config(f"dataset.root={tmp_path}").dataset
    metadata = tmp_path / dataset.background_metadata
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        "filename,fileset,original_filename,resolution_px_nm,width,height\n"
        "a.png,first,a.png,nan,8,8\n"
    )

    with pytest.raises(ValueError, match=r"(?s)metadata.csv:2.*resolution_px_nm"):
        read_background_records(dataset, min_size_nm=4)
