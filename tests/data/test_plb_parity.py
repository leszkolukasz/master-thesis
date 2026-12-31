"""Opt-in comparisons against the checked-out PLB code in the thesis environment."""

import json
import os
from collections.abc import Iterator
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

from src.data.datasets.experimental import (
    BackgroundDataset,
    ExperimentalDataset,
    read_background_records,
    read_experimental_records,
)
from src.data.datasets.synthetic import SyntheticDataset
from src.data.types import SourceImage
from src.schema import PrepareConfig
from src.schema.data import PreprocessingConfig
from tests.test_prepare import prepare_config

MODE = os.environ.get("PLB_PARITY")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        MODE not in {"fixture", "real"}, reason="Run just test-plb or test-plb-real"
    ),
]


if MODE in {"fixture", "real"}:
    from external.PLB.regression.src.plbregression import experimental_dataset as plb_tem
    from external.PLB.regression.src.plbregression.synthetic_dataset import (
        SyntheticDataset as PLBSyntheticDataset,
    )
    from external.PLB.regression.src.plbregression.transforms import RandomRotatedShiftedCrop
    from external.PLB.uvcgan.metrics.benchmark_data import center_crop
    from src.integrations.plb.transforms import (
        evaluation_transform,
        experimental_train_transform,
        synthetic_train_transform,
    )


def write_fixture(root: Path) -> PrepareConfig:
    config = prepare_config(f"dataset.root={root}", "preprocessing.image_size=8")
    n_files = 2
    n_images_per_file = 3
    image_size_px = 14
    columns = ["l", "h", "channel_vol_prop", "slice_position", "uc_scale_ab", "k"]
    metadata = dict(
        n_files=n_files,
        n_images_per_file=n_images_per_file,
        image_size_px=image_size_px,
        nm_per_pixel=2,
        params_list=columns,
    )
    for source in config.synthetic_directories.values():
        directory = root / source
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text(json.dumps(metadata))

        rng = np.random.default_rng(42)
        for shard in range(n_files):
            images = rng.integers(
                256, size=(n_images_per_file, image_size_px, image_size_px), dtype=np.uint8
            )
            np.save(directory / f"images_{shard}.npy", images)
            np.save(
                directory / f"params_{shard}.npy",
                rng.random((n_images_per_file, len(columns)), dtype=np.float32),
            )

    # Include the exact size boundary, undersized crops on both axes, and
    # a constant at another scale where interpolation cannot change intensity.
    images_dir = root / config.dataset.experimental_images
    images_dir.mkdir(parents=True)
    background_dir = root / config.dataset.background_images
    background_dir.mkdir(parents=True)
    records = ["filename,raw_png,resolution_px_nm,width,height"]
    background_rows = ["filename,fileset,original_filename,resolution_px_nm,width,height"]

    for index, (width, height, pixels_per_nm) in enumerate(
        [(12, 8, 0.5), (7, 12, 0.5), (16, 15, 1.0), (16, 16, 1.0), (12, 14, 0.5)]
    ):
        image = rng.integers(256, size=(height, width), dtype=np.uint8)
        if pixels_per_nm == 1.0:
            image.fill(137)

        filename = f"crop{index}.png"
        crop = Image.fromarray(image)
        crop.save(images_dir / filename)
        crop.save(background_dir / filename)
        geometry = f"{pixels_per_nm},{width},{height}"
        records.append(f"{filename},source.png,{geometry}")
        background_rows.append(f"{filename},fixture,{filename},{geometry}")

    (root / config.dataset.experimental_metadata).write_text("\n".join(records) + "\n")
    (root / config.dataset.background_metadata).write_text("\n".join(background_rows) + "\n")
    return config


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> Iterator[PrepareConfig]:
    previous_state = np.random.get_state()
    previous_threads = torch.get_num_threads()
    try:
        # Avoid launching a thread pool for every small SPIRE tensor.
        torch.set_num_threads(1)
        if MODE == "real":
            yield prepare_config()
        else:
            yield write_fixture(tmp_path_factory.mktemp("plb"))
    finally:
        np.random.set_state(previous_state)
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("training", [False, True], ids=["center", "augmented"])
def test_spire_images_and_parameters(config: PrepareConfig, training: bool) -> None:
    preprocessing = config.preprocessing
    size_px = preprocessing.image_size
    transform = (
        synthetic_train_transform(preprocessing)
        if training
        else evaluation_transform(preprocessing)
    )
    plb_transforms = (
        [RandomRotatedShiftedCrop(target_px=size_px, interpolation="cubic")] if training else None
    )

    for source in config.synthetic_directories.values():
        directory = config.dataset.root / source
        actual = SyntheticDataset(directory=directory, transform=transform)
        reference = PLBSyntheticDataset(directory, transforms=plb_transforms, return_tensors=True)
        assert len(actual) == len(reference) > 0

        for index in range(len(reference)):
            np.random.seed(index)
            image, labels = reference[index]
            if not training:
                image = center_crop(image, size_px)

            np.random.seed(index)
            sample = actual[index]
            expected = dict(zip(reference.param_names, labels.tolist(), strict=True))
            assert asdict(sample.parameters) == expected, sample.sample_id
            torch.testing.assert_close(sample.image, image, rtol=0, atol=0, msg=sample.sample_id)

        logger.info("Matched {} projections and labels in {}", len(actual), source.name)


@pytest.mark.parametrize("training", [False, True], ids=["center", "augmented"])
def test_tem_filtering_and_images(config: PrepareConfig, training: bool) -> None:
    preprocessing = config.preprocessing
    dataset = config.dataset
    transform = (
        experimental_train_transform(preprocessing)
        if training
        else evaluation_transform(preprocessing)
    )
    records = read_experimental_records(dataset, preprocessing.image_size_nm)
    actual = ExperimentalDataset(
        directory=dataset.root / dataset.experimental_images, records=records, transform=transform
    )
    reference = plb_tem.ExperimentalDataset(
        image_dir=dataset.root / dataset.experimental_images,
        metadata_csv_path=dataset.root / dataset.experimental_metadata,
        target_nm=preprocessing.image_size_nm,
        target_px=preprocessing.image_size,
        crop_transform=None if training else partial(center_crop, size=preprocessing.image_size),
        return_tensors=True,
    )

    assert len(actual) == len(reference) > 0
    assert [row.filename for row in actual.records] == reference.filenames.tolist()
    np.testing.assert_allclose(
        [row.pixels_per_nm for row in actual.records], reference.resolutions, rtol=1e-12
    )

    for index in range(len(reference)):
        np.random.seed(index)
        image = reference[index]
        np.random.seed(index)
        sample = actual[index]
        torch.testing.assert_close(sample.image, image, rtol=0, atol=0, msg=sample.sample_id)

    logger.info("Matched {} TEM crops", len(actual))


def test_center_crop() -> None:
    image = np.arange(24, dtype=np.uint8).reshape(4, 6)
    result = center_crop(image, 2)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(np.asarray(result), [[8, 9], [14, 15]])

    with pytest.raises(ValueError):
        center_crop(image, 5)


def test_normalization_uses_full_byte_range() -> None:
    image = np.full((3, 3), [8, 128, 200], dtype=np.uint8)
    result = evaluation_transform(PreprocessingConfig(image_size=3, nm_per_pixel=2))(
        SourceImage(pixels=image, pixels_per_nm=0.5)
    )
    torch.testing.assert_close(result, torch.tensor([[[8, 128, 200]]]).expand(1, 3, 3) / 255)


def test_evaluation_rescales_before_cropping() -> None:
    transform = evaluation_transform(PreprocessingConfig(image_size=2, nm_per_pixel=2))
    image = np.arange(16, dtype=np.uint8).reshape(4, 4) * 2

    native = transform(SourceImage(pixels=image, pixels_per_nm=0.5))
    downsampled = transform(SourceImage(pixels=image, pixels_per_nm=1.0))

    torch.testing.assert_close(native, torch.tensor([[[10, 12], [18, 20]]]) / 255)
    torch.testing.assert_close(downsampled, torch.tensor([[[5, 9], [21, 25]]]) / 255)


def test_background_center_crops(config: PrepareConfig) -> None:
    dataset = config.dataset
    preprocessing = config.preprocessing
    directory = dataset.root / dataset.background_images
    backgrounds = BackgroundDataset(
        directory=directory,
        records=read_background_records(dataset, preprocessing.image_size_nm),
        transform=evaluation_transform(preprocessing),
    )
    reference = plb_tem.ExperimentalDataset(
        image_dir=directory,
        metadata_csv_path=dataset.root / dataset.background_metadata,
        target_nm=preprocessing.image_size_nm,
        target_px=preprocessing.image_size,
        crop_transform=partial(center_crop, size=preprocessing.image_size),
        return_tensors=True,
    )

    # PLB keeps duplicate backgrounds, so indices may shift after deduplication.
    reference_indices = {name: index for index, name in enumerate(reference.filenames)}
    assert len(backgrounds) > 0
    for sample in backgrounds:
        expected = reference[reference_indices[sample.sample_id]]
        torch.testing.assert_close(sample.image, expected, rtol=0, atol=0, msg=sample.sample_id)
