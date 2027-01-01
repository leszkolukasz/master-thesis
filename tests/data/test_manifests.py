import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.data.datasets.experimental import read_background_records, read_experimental_records
from src.data.manifests import (
    Manifest,
    load_background_splits,
    load_experimental_splits,
    save_manifest,
)
from src.evaluation.image_sets import sample_background_sets
from src.schema import PrepareConfig
from src.schema.image_sets import ImageSetsConfig, SampledImageSetConfig
from tests.test_prepare import prepare_config


@pytest.fixture
def config(tmp_path: Path) -> PrepareConfig:
    return make_manifest_config(tmp_path)


def make_manifest_config(tmp_path: Path) -> PrepareConfig:
    config = prepare_config(
        f"dataset.root={tmp_path}",
        f"storage.manifests={tmp_path}/manifests",
    )
    metadata = tmp_path / config.dataset.experimental_metadata
    metadata.parent.mkdir()
    metadata.write_text(
        "filename,raw_png,resolution_px_nm,width,height\n"
        + "".join(f"{i}.jpg,{i // 2}.png,1,200,200\n" for i in range(40))
    )
    directory = tmp_path / config.dataset.background_images
    directory.mkdir(parents=True)
    rows = ["filename,fileset,original_filename,resolution_px_nm,width,height"]
    for index in range(20):
        Image.new("L", (4, 4), index).save(directory / f"{index}.png")
        rows.append(f"{index}.png,fixture,{index}.png,0.02,4,4")
    (tmp_path / config.dataset.background_metadata).write_text("\n".join(rows))

    for source in config.synthetic_directories.values():
        (tmp_path / source).mkdir(parents=True)
        (tmp_path / source / "metadata.json").write_text("{}")

    return config


def prepare(config: PrepareConfig) -> Path:
    experimental_records = read_experimental_records(
        config.dataset, config.preprocessing.image_size_nm
    )
    return save_manifest(
        config,
        experimental_records=experimental_records,
        background_records=read_background_records(
            config.dataset, config.preprocessing.image_size_nm
        ),
        synthetic_sample_counts={source: 10 for source in config.synthetic_directories.values()},
    )


def test_prepare_preserves_legacy_manifest_bytes(config: PrepareConfig) -> None:
    directory = prepare(config)
    path = directory / "metadata.json"
    metadata = json.loads(path.read_bytes())
    assert "download_manifest_sha256" not in metadata

    metadata["download_manifest_sha256"] = "a" * 64
    original = json.dumps(metadata).encode()
    path.write_bytes(original)

    assert prepare(config) == directory
    assert path.read_bytes() == original
    assert load_experimental_splits(directory, config.dataset)


def test_grouped_split_is_independent_of_csv_order(config: PrepareConfig) -> None:
    directory = prepare(config)
    splits = load_experimental_splits(directory, config.dataset)
    assert {key: len(rows) for key, rows in splits.items()} == {
        "train": 28,
        "validation": 6,
        "test": 6,
    }
    assert sum(len({row.raw_png for row in rows}) for rows in splits.values()) == 20

    path = config.dataset.root / config.dataset.experimental_metadata
    header, *rows = path.read_text().splitlines(keepends=True)
    path.write_text(header + "".join(reversed(rows)))
    assert prepare(config) == directory
    assert load_experimental_splits(directory, config.dataset) == splits

    config.manifest.seed += 1
    with pytest.raises(FileExistsError, match="manifest_name"):
        prepare(config)
    assert load_experimental_splits(directory, config.dataset) == splits


@pytest.mark.parametrize("problem", ["duplicate", "missing", "overlap", "checksum"])
def test_invalid_assignments(config: PrepareConfig, problem: str) -> None:
    directory = prepare(config)
    path = directory / "experimental.csv"
    header, first, *rows = path.read_text().splitlines(keepends=True)
    if problem == "duplicate":
        rows.append(first)
    elif problem == "overlap":
        # Swap two crops so the counts remain correct despite the micrograph leak.
        test_index = next(i for i, row in enumerate(rows) if ",test" in row)
        first, rows[test_index] = (
            rows[test_index].replace(",test", ",train"),
            first.replace(",train", ",test"),
        )
    else:
        first = ""
    path.write_text(header + first + "".join(rows))

    if problem != "checksum":
        metadata = directory / "metadata.json"
        manifest = Manifest.model_validate_json(metadata.read_bytes())
        manifest.experimental.split_csv_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata.write_text(manifest.model_dump_json())

    with pytest.raises(ValueError, match="duplicate|Incomplete|overlapping|checksum"):
        load_experimental_splits(directory, config.dataset)


def test_changes_to_eligible_records_are_rejected(config: PrepareConfig) -> None:
    directory = prepare(config)
    metadata = config.dataset.root / config.dataset.experimental_metadata
    metadata.write_text(metadata.read_text().replace(",200,200", ",210,210"))
    with pytest.raises(ValueError, match="metadata changed"):
        load_experimental_splits(directory, config.dataset)


def test_random_splits_and_background_draws(config: PrepareConfig) -> None:
    directory = prepare(config)
    backgrounds = load_background_splits(directory, config.dataset)
    experimental = load_experimental_splits(directory, config.dataset)
    assert [len(records) for records in backgrounds.values()] == [14, 3, 3]
    assert len({r.filename for records in backgrounds.values() for r in records}) == 20
    assert prepare(config) == directory

    spec = SampledImageSetConfig(dataset="backgrounds", num_samples=12, replacement=True)
    image_sets = ImageSetsConfig(sampled={"textures": spec})

    def draw() -> ImageSet:
        return sample_background_sets(
            config,
            seed=config.manifest.seed,
            manifest_directory=directory,
            split="validation",
            image_sets=image_sets,
        )["textures"]

    first = draw()
    assert first.source_ids == draw().source_ids
    assert len(set(first.sample_ids)) == 12
    assert set(first.source_ids) <= {r.filename for r in backgrounds["validation"]}
    assert torch.equal(first.images, draw().images)

    config.manifest.seed += 1
    assert first.source_ids != draw().source_ids
    spec.replacement = False
    with pytest.raises(ValueError, match="Insufficient distinct"):
        draw()
    spec.num_samples = 3
    assert len(set(draw().source_ids)) == 3

    config.manifest_name = "new_seed"
    new_directory = prepare(config)
    new_backgrounds = load_background_splits(new_directory, config.dataset)
    new_experimental = load_experimental_splits(new_directory, config.dataset)
    for split in backgrounds:
        assert {r.filename for r in backgrounds[split]} != {
            r.filename for r in new_backgrounds[split]
        }
        assert {r.raw_png for r in experimental[split]} != {
            r.raw_png for r in new_experimental[split]
        }

    (directory / "backgrounds.csv").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        load_background_splits(directory, config.dataset)


def test_manifest_distinguishes_target_ratios_from_image_counts(config: PrepareConfig) -> None:
    directory = prepare(config)
    manifest = Manifest.model_validate_json((directory / "metadata.json").read_bytes())
    assert manifest.experimental.target_ratios == config.manifest.experimental
    assert manifest.backgrounds.target_ratios == config.manifest.backgrounds
    assert manifest.experimental.image_counts == {"train": 28, "validation": 6, "test": 6}
    assert manifest.backgrounds.image_counts == {"train": 14, "validation": 3, "test": 3}

    metadata = config.dataset.root / config.dataset.background_metadata
    metadata.write_text(metadata.read_text().replace("fixture", "another_collection"))
    with pytest.raises(ValueError, match="backgrounds metadata changed"):
        load_background_splits(directory, config.dataset)
