"""Freeze TEM assignments by source micrograph and SPIRE assignments by directory."""

import csv
import hashlib
import io
import random
from collections import Counter
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, PositiveInt

from src.data.datasets.experimental import ExperimentalMetadata, read_experimental_records
from src.schema import PrepareConfig
from src.schema.data import DatasetConfig, SplitRatios

type Split = Literal["train", "validation", "test"]
type ExperimentalSplits = dict[Split, list[ExperimentalMetadata]]


class SyntheticSource(BaseModel):
    directory: Path
    samples: PositiveInt
    metadata_sha256: str


class Manifest(BaseModel):
    """Describe a frozen partition independently of the machine's dataset root."""

    name: str
    seed: int
    min_size_nm: float
    ratios: SplitRatios
    experimental_counts: dict[Split, PositiveInt]
    assignments_sha256: str
    records_sha256: str
    download_sha256: str | None
    synthetic: dict[str, SyntheticSource]


def split_experimental(
    records: list[ExperimentalMetadata], ratios: SplitRatios, seed: int
) -> ExperimentalSplits:
    """Split data making sure there is no data leakage by keeping PLB crops from the same
    source image in the same split."""

    crops_per_micrograph = Counter(record.raw_png for record in records)
    micrographs = sorted(crops_per_micrograph)
    if len(micrographs) < 3:
        raise ValueError("Need at least three source micrographs")

    random.Random(seed).shuffle(micrographs)
    cumulative_crop_counts = list(
        accumulate((crops_per_micrograph[micrograph] for micrograph in micrographs), initial=0)
    )

    # Leave at least one complete micrograph for each remaining split.
    target_train_crops = len(records) * ratios.train
    target_train_and_validation_crops = len(records) * (ratios.train + ratios.validation)
    train_end = min(
        range(1, len(micrographs) - 1),
        key=lambda i: abs(cumulative_crop_counts[i] - target_train_crops),
    )
    validation_end = min(
        range(train_end + 1, len(micrographs)),
        key=lambda i: abs(cumulative_crop_counts[i] - target_train_and_validation_crops),
    )

    split_by_micrograph: dict[str, Split] = {}
    for index, micrograph in enumerate(micrographs):
        if index < train_end:
            split_by_micrograph[micrograph] = "train"
        elif index < validation_end:
            split_by_micrograph[micrograph] = "validation"
        else:
            split_by_micrograph[micrograph] = "test"

    splits: ExperimentalSplits = {"train": [], "validation": [], "test": []}
    for record in sorted(records, key=lambda record: record.filename):
        splits[split_by_micrograph[record.raw_png]].append(record)

    return splits


def _experimental_records_digest(records: list[ExperimentalMetadata]) -> str:
    if len({record.filename for record in records}) != len(records):
        raise ValueError("Duplicate TEM filename")

    digest = hashlib.sha256()
    for record in sorted(records, key=lambda record: record.filename):
        digest.update(record.model_dump_json().encode())
    return digest.hexdigest()


def _download_digest(dataset: DatasetConfig) -> str | None:
    if dataset.download_manifest is None:
        return None
    return hashlib.sha256((dataset.root / dataset.download_manifest).read_bytes()).hexdigest()


def save_manifest(
    config: PrepareConfig,
    *,
    experimental_records: list[ExperimentalMetadata],
    synthetic_sample_counts: dict[Path, int],
) -> Path:
    """Publish a complete manifest atomically. Reuse an existing version only if identical.

    Args:
        config: Preparation settings and input and output paths.
        experimental_records: Eligible TEM crops before grouping by source micrograph.
        synthetic_sample_counts: Number of projections per SPIRE directory relative to dataset.root.
    """
    settings = config.manifest
    directory = config.storage.manifests / settings.name
    experimental_splits = split_experimental(
        experimental_records, settings.experimental, config.seed
    )

    csv_buffer = io.StringIO(newline="")
    writer = csv.writer(csv_buffer, lineterminator="\n")
    writer.writerow(["filename", "raw_png", "split"])
    for split, split_records in experimental_splits.items():
        writer.writerows((record.filename, record.raw_png, split) for record in split_records)
    experimental_csv = csv_buffer.getvalue().encode()

    synthetic: dict[str, SyntheticSource] = {}
    for split, source_name in settings.synthetic.items():
        matches = [path for path in synthetic_sample_counts if path.name == source_name]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one SPIRE source named {source_name}")
        synthetic_directory = matches[0]
        synthetic_metadata_path = config.dataset.root / synthetic_directory / "metadata.json"
        synthetic[split] = SyntheticSource(
            directory=synthetic_directory,
            samples=synthetic_sample_counts[synthetic_directory],
            metadata_sha256=hashlib.sha256(synthetic_metadata_path.read_bytes()).hexdigest(),
        )

    manifest = Manifest(
        name=settings.name,
        seed=config.seed,
        min_size_nm=config.preprocessing.image_size_nm,
        ratios=settings.experimental,
        experimental_counts={
            split: len(split_records) for split, split_records in experimental_splits.items()
        },
        assignments_sha256=hashlib.sha256(experimental_csv).hexdigest(),
        records_sha256=_experimental_records_digest(experimental_records),
        download_sha256=_download_digest(config.dataset),
        synthetic=synthetic,
    )
    files = {
        "experimental.csv": experimental_csv,
        "metadata.json": manifest.model_dump_json(indent=2).encode(),
    }
    if directory.exists():
        for name, content in files.items():
            path = directory / name
            if not path.is_file() or path.read_bytes() != content:
                raise FileExistsError(f"{directory} differs. Choose a new manifest.name")
        return directory

    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        for name, content in files.items():
            (Path(temporary) / name).write_bytes(content)
        Path(temporary).rename(directory)

    return directory


def load_experimental_splits(directory: Path, dataset: DatasetConfig) -> ExperimentalSplits:
    """Resolve frozen assignments against current TEM metadata without re-sampling."""
    manifest = Manifest.model_validate_json((directory / "metadata.json").read_bytes())
    experimental_csv = (directory / "experimental.csv").read_bytes()
    if hashlib.sha256(experimental_csv).hexdigest() != manifest.assignments_sha256:
        raise ValueError("TEM assignments checksum mismatch")
    if _download_digest(dataset) != manifest.download_sha256:
        raise ValueError("Download manifest changed")

    records = read_experimental_records(dataset, manifest.min_size_nm)
    if _experimental_records_digest(records) != manifest.records_sha256:
        raise ValueError("Eligible TEM metadata changed")

    unassigned_by_filename = {record.filename: record for record in records}
    splits: ExperimentalSplits = {"train": [], "validation": [], "test": []}
    split_by_micrograph: dict[str, str] = {}
    for row in csv.DictReader(io.StringIO(experimental_csv.decode())):
        record = unassigned_by_filename.pop(row["filename"], None)
        if record is None or record.raw_png != row["raw_png"]:
            raise ValueError(f"Invalid or duplicate TEM assignment: {row}")

        split = row["split"]
        if split not in splits or split_by_micrograph.setdefault(record.raw_png, split) != split:
            raise ValueError(f"Invalid or overlapping TEM split: {row}")
        splits[split].append(record)

    if (
        unassigned_by_filename
        or {split: len(samples) for split, samples in splits.items()}
        != manifest.experimental_counts
    ):
        raise ValueError("Incomplete TEM assignments")

    return splits
