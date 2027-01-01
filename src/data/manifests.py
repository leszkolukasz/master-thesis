"""Save and reload the same training, validation and test splits across experiments."""

import csv
import hashlib
import io
import random
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, Field, PositiveInt

from src.data.datasets.experimental import (
    BackgroundMetadata,
    ExperimentalMetadata,
    read_background_records,
    read_experimental_records,
)
from src.data.datasets.synthetic import SyntheticDataset
from src.data.types import Transform
from src.schema import PrepareConfig
from src.schema.data import DatasetConfig, Split, SplitRatios
from src.utils.files import file_sha256

type BackgroundSplits = dict[Split, list[BackgroundMetadata]]
type ExperimentalSplits = dict[Split, list[ExperimentalMetadata]]


class SyntheticSource(BaseModel):
    """The SPIRE directory assigned to one split and the metadata used to verify it."""

    directory: Path
    samples: PositiveInt
    metadata_sha256: str


class ImageSplitManifest(BaseModel):
    """Split proportions, image counts and checksums for a collection of TEM images."""

    target_ratios: SplitRatios
    image_counts: dict[Split, PositiveInt]
    split_csv_sha256: str  # Exact CSV bytes, including row order.
    eligible_metadata_sha256: str  # Validated source metadata sorted by filename.


class Manifest(BaseModel):
    """A record of which data belongs to each split, independent of the dataset root."""

    name: str
    seed: int
    min_size_nm: float
    experimental: ImageSplitManifest
    backgrounds: ImageSplitManifest
    synthetic: dict[Split, SyntheticSource] = Field(min_length=3)

    @classmethod
    def load(cls, directory: Path) -> "Manifest":
        """Read the frozen split metadata from a manifest directory."""
        return cls.model_validate_json((directory / "metadata.json").read_bytes())


def split_experimental(
    records: list[ExperimentalMetadata], ratios: SplitRatios, seed: int
) -> ExperimentalSplits:
    """Divide TEM crops into training, validation and test sets by source micrograph.

    The requested proportions are approximate because all crops from a micrograph
    stay together.
    """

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


def split_backgrounds(
    records: list[BackgroundMetadata], ratios: SplitRatios, seed: int
) -> BackgroundSplits:
    """Randomly split unique backgrounds independently of the experimental crops."""
    if len(records) < 3:
        raise ValueError("Need at least three distinct backgrounds")

    shuffled = sorted(records, key=lambda record: record.filename)
    random.Random(f"backgrounds:{seed}").shuffle(shuffled)
    train_end = max(1, min(round(len(shuffled) * ratios.train), len(shuffled) - 2))
    test_start = max(
        train_end + 1, min(round(len(shuffled) * (1 - ratios.test)), len(shuffled) - 1)
    )

    return {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:test_start],
        "test": shuffled[test_start:],
    }


def _experimental_csv(splits: ExperimentalSplits) -> bytes:
    csv_buffer = io.StringIO(newline="")
    writer = csv.writer(csv_buffer, lineterminator="\n")
    writer.writerow(["filename", "raw_png", "split"])
    for split, split_records in splits.items():
        writer.writerows((record.filename, record.raw_png, split) for record in split_records)
    return csv_buffer.getvalue().encode()


def _background_csv(splits: BackgroundSplits) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["filename", "split", "pixels_per_nm", "width", "height"])
    for split, records in splits.items():
        for record in records:
            writer.writerow(
                [record.filename, split, record.pixels_per_nm, record.width, record.height]
            )
    return buffer.getvalue().encode()


def _eligible_metadata_digest(
    records: Sequence[ExperimentalMetadata | BackgroundMetadata],
) -> str:
    if len({record.filename for record in records}) != len(records):
        raise ValueError("Duplicate TEM filename")

    digest = hashlib.sha256()
    for record in sorted(records, key=lambda record: record.filename):
        digest.update(record.model_dump_json().encode())
    return digest.hexdigest()


def save_manifest(
    config: PrepareConfig,
    *,
    experimental_records: list[ExperimentalMetadata],
    background_records: list[BackgroundMetadata],
    synthetic_sample_counts: dict[Path, int],
) -> Path:
    """Save the split assignments for all three datasets and return the manifest directory.

    An identical manifest can be reused. Choose a new name if the data or splits change.

    Args:
        config: Split settings and paths for the source data and manifest.
        experimental_records: TEM crops that meet the size requirement.
        background_records: Unique backgrounds that meet the size requirement.
        synthetic_sample_counts: Counts by SPIRE directory relative to dataset.root.
    """
    settings = config.manifest
    directory = config.manifest_directory

    synthetic: dict[Split, SyntheticSource] = {}
    for split, synthetic_directory in config.synthetic_directories.items():
        synthetic_metadata_path = config.dataset.root / synthetic_directory / "metadata.json"
        synthetic[split] = SyntheticSource(
            directory=synthetic_directory,
            samples=synthetic_sample_counts[synthetic_directory],
            metadata_sha256=file_sha256(synthetic_metadata_path),
        )

    experimental_splits = split_experimental(
        experimental_records, settings.experimental, settings.seed
    )
    experimental_csv = _experimental_csv(experimental_splits)

    background_splits = split_backgrounds(background_records, settings.backgrounds, settings.seed)
    background_csv = _background_csv(background_splits)

    manifest = Manifest(
        name=config.manifest_name,
        seed=settings.seed,
        min_size_nm=config.preprocessing.image_size_nm,
        experimental=ImageSplitManifest(
            target_ratios=settings.experimental,
            image_counts={split: len(crops) for split, crops in experimental_splits.items()},
            split_csv_sha256=hashlib.sha256(experimental_csv).hexdigest(),
            eligible_metadata_sha256=_eligible_metadata_digest(experimental_records),
        ),
        backgrounds=ImageSplitManifest(
            target_ratios=settings.backgrounds,
            image_counts={split: len(images) for split, images in background_splits.items()},
            split_csv_sha256=hashlib.sha256(background_csv).hexdigest(),
            eligible_metadata_sha256=_eligible_metadata_digest(background_records),
        ),
        synthetic=synthetic,
    )
    files = {
        "experimental.csv": experimental_csv,
        "backgrounds.csv": background_csv,
    }
    if directory.exists():
        # Compare typed fields so older manifests retain their original checkpoint digest.
        if not (directory / "metadata.json").is_file() or Manifest.load(directory) != manifest:
            raise FileExistsError(f"{directory} differs. Choose a new manifest_name")

        for name, content in files.items():
            path = directory / name
            if not path.is_file() or path.read_bytes() != content:
                raise FileExistsError(f"{directory} differs. Choose a new manifest_name")
        return directory

    files["metadata.json"] = manifest.model_dump_json(indent=2).encode()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        for name, content in files.items():
            (Path(temporary) / name).write_bytes(content)
        Path(temporary).rename(directory)

    return directory


def _load_splits[T: (ExperimentalMetadata, BackgroundMetadata)](
    path: Path,
    *,
    manifest: ImageSplitManifest,
    records: list[T],
    serialize: Callable[[dict[Split, list[T]]], bytes],
) -> dict[Split, list[T]]:
    """Restore the saved splits and check that each eligible image appears exactly once."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest.split_csv_sha256:
        raise ValueError(f"{path.name} checksum mismatch")
    if _eligible_metadata_digest(records) != manifest.eligible_metadata_sha256:
        raise ValueError(f"Eligible {path.stem} metadata changed")

    remaining = {record.filename: record for record in records}
    splits: dict[Split, list[T]] = {"train": [], "validation": [], "test": []}
    for row in csv.DictReader(io.StringIO(content.decode())):
        record = remaining.pop(row["filename"], None)
        split = row["split"]
        if record is None or split not in splits:
            raise ValueError(f"Invalid or duplicate assignment in {path.name}: {row}")
        splits[split].append(record)

    image_counts = {split: len(images) for split, images in splits.items()}
    if remaining or image_counts != manifest.image_counts:
        raise ValueError(f"Incomplete assignments in {path.name}")

    # Rebuild the CSV to verify the micrograph IDs or background geometry too.
    if serialize(splits) != content:
        raise ValueError(f"Source metadata does not match {path.name}")
    return splits


def load_experimental_splits(directory: Path, dataset: DatasetConfig) -> ExperimentalSplits:
    """Load the saved TEM splits and reject any overlap between source micrographs."""
    manifest = Manifest.load(directory)
    splits = _load_splits(
        directory / "experimental.csv",
        manifest=manifest.experimental,
        records=read_experimental_records(dataset, manifest.min_size_nm),
        serialize=_experimental_csv,
    )

    split_by_micrograph: dict[str, Split] = {}
    for split, crops in splits.items():
        for crop in crops:
            if split_by_micrograph.setdefault(crop.raw_png, split) != split:
                raise ValueError(f"Invalid overlapping TEM splits for {crop.raw_png}")
    return splits


def load_background_splits(directory: Path, dataset: DatasetConfig) -> BackgroundSplits:
    """Load the saved background splits in their original order."""
    manifest = Manifest.load(directory)
    return _load_splits(
        directory / "backgrounds.csv",
        manifest=manifest.backgrounds,
        records=read_background_records(dataset, manifest.min_size_nm),
        serialize=_background_csv,
    )


def load_synthetic_dataset(
    manifest: Manifest, *, root: Path, split: Split, transform: Transform
) -> SyntheticDataset:
    """Open the SPIRE dataset for a split and check it against the saved manifest."""
    source = manifest.synthetic[split]
    directory = root / source.directory
    metadata_digest = file_sha256(directory / "metadata.json")
    if metadata_digest != source.metadata_sha256:
        raise ValueError("SPIRE metadata changed")

    synthetic = SyntheticDataset(directory=directory, transform=transform)
    if len(synthetic) != source.samples:
        raise ValueError("SPIRE sample count differs from the manifest")

    return synthetic
