import hashlib
from pathlib import Path

import pytest

from src.data.datasets.experimental import read_experimental_records
from src.data.manifests import Manifest, load_experimental_splits, save_manifest
from src.schema import PrepareConfig
from tests.test_prepare import prepare_config


@pytest.fixture
def config(tmp_path: Path) -> PrepareConfig:
    config = prepare_config(
        f"dataset.root={tmp_path}",
        f"storage.manifests={tmp_path}/manifests",
        "dataset.download_manifest=null",
    )
    metadata = tmp_path / config.dataset.experimental_metadata
    metadata.parent.mkdir()
    metadata.write_text(
        "filename,raw_png,resolution_px_nm,width,height\n"
        + "".join(f"{i}.jpg,{i // 2}.png,1,200,200\n" for i in range(40))
    )
    for source in config.dataset.synthetic:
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
        synthetic_sample_counts={source: 10 for source in config.dataset.synthetic},
    )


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

    config.seed += 1
    with pytest.raises(FileExistsError, match="manifest.name"):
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
        first = first.replace(",train", ",test")
    else:
        first = ""
    path.write_text(header + first + "".join(rows))

    if problem != "checksum":
        metadata = directory / "metadata.json"
        manifest = Manifest.model_validate_json(metadata.read_bytes())
        manifest.assignments_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata.write_text(manifest.model_dump_json())

    with pytest.raises(ValueError, match="duplicate|Incomplete|overlapping|checksum"):
        load_experimental_splits(directory, config.dataset)


def test_changes_to_eligible_records_are_rejected(config: PrepareConfig) -> None:
    directory = prepare(config)
    metadata = config.dataset.root / config.dataset.experimental_metadata
    metadata.write_text(metadata.read_text().replace(",200,200", ",210,210"))
    with pytest.raises(ValueError, match="metadata changed"):
        load_experimental_splits(directory, config.dataset)
