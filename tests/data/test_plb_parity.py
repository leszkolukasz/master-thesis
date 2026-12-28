"""Opt-in comparisons against the checked-out PLB code in the thesis environment."""

import json
import os
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

from src.data.datasets.experimental import ExperimentalDataset
from src.data.datasets.synthetic import SyntheticDataset
from src.data.transforms import evaluation_transform
from src.schema import PrepareConfig
from tests.test_prepare import prepare_config

MODE = os.environ.get("PLB_PARITY")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        MODE not in {"fixture", "real"}, reason="Run just test-plb or test-plb-real"
    ),
]


if MODE in {"fixture", "real"}:
    from plbregression import experimental_dataset as plb_tem
    from plbregression.synthetic_dataset import SyntheticDataset as PLBSyntheticDataset
    from plbregression.transforms import RandomRotatedShiftedCrop

    from external.PLB.uvcgan.metrics.benchmark_data import center_crop
    from integrations.plb.transforms import experimental_train_transform, synthetic_train_transform


def write_fixture(root: Path) -> PrepareConfig:
    config = prepare_config(f"dataset.root={root}", "preprocessing.image_size=8")
    config.dataset.synthetic = [Path("synthetic/tiny")]
    directory = root / config.dataset.synthetic[0]
    directory.mkdir(parents=True)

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
    records = ["filename,raw_png,resolution_px_nm,width,height"]

    for index, (width, height, pixels_per_nm) in enumerate(
        [(12, 8, 0.5), (7, 12, 0.5), (16, 15, 1.0), (16, 16, 1.0), (12, 14, 0.5)]
    ):
        image = rng.integers(256, size=(height, width), dtype=np.uint8)
        if pixels_per_nm == 1.0:
            image.fill(137)

        filename = f"crop{index}.png"
        Image.fromarray(image).save(images_dir / filename)
        records.append(f"{filename},source.png,{pixels_per_nm},{width},{height}")

    (root / config.dataset.experimental_metadata).write_text("\n".join(records) + "\n")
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

    for source in config.dataset.synthetic:
        directory = config.dataset.root / source
        actual = SyntheticDataset(directory, transform)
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
def test_tem_filtering_and_images(
    config: PrepareConfig, training: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    preprocessing = config.preprocessing
    dataset = config.dataset
    transform = (
        experimental_train_transform(preprocessing)
        if training
        else evaluation_transform(preprocessing)
    )
    actual = ExperimentalDataset(dataset, preprocessing.image_size_nm, transform)
    reference = plb_tem.ExperimentalDataset(
        image_dir=dataset.root / dataset.experimental_images,
        metadata_csv_path=dataset.root / dataset.experimental_metadata,
        target_nm=preprocessing.image_size_nm,
        target_px=preprocessing.image_size,
        return_tensors=True,
    )

    assert len(actual) == len(reference) > 0
    assert [row.filename for row in actual.records] == reference.filenames.tolist()
    np.testing.assert_allclose(
        [row.pixels_per_nm for row in actual.records], reference.resolutions, rtol=1e-12
    )

    if not training:
        # PLB hardcodes a random crop in __getitem__. Use its benchmark crop for evaluation.
        def centered_view(crop: RandomRotatedShiftedCrop, image: np.ndarray) -> np.ndarray:
            return center_crop(image, crop.target_px)

        monkeypatch.setattr(RandomRotatedShiftedCrop, "__call__", centered_view)

    for index in range(len(reference)):
        np.random.seed(index)
        image = reference[index]
        np.random.seed(index)
        sample = actual[index]
        torch.testing.assert_close(sample.image, image, rtol=0, atol=0, msg=sample.sample_id)

    logger.info("Matched {} TEM crops", len(actual))
