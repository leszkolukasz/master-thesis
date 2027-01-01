import csv
import hashlib
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import cast

import cv2
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator
from torch.utils.data import Dataset

from src.data.types import BackgroundSample, ExperimentalSample, GrayImage, SourceImage, Transform
from src.schema.data import DatasetConfig


class ExperimentalMetadata(BaseModel):
    """One TEM crop, its physical scale and the micrograph it came from."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False, str_strip_whitespace=True)

    filename: str = Field(min_length=1)  # Image cropped around the detected PLB.
    raw_png: str = Field(min_length=1)  # Source micrograph shared by related crops.
    pixels_per_nm: float = Field(alias="resolution_px_nm", gt=0)  # Source pixel density.
    width: PositiveInt  # Crop width in pixels before resampling.
    height: PositiveInt  # Crop height in pixels before resampling.
    img_number: PositiveInt | None = None  # Object index within the micrograph (objN).
    score: float | None = Field(default=None, ge=0, le=1)  # YOLO detection confidence.

    @field_validator("score", mode="before")
    @classmethod
    def empty_score(cls, value: object) -> object:
        # The export leaves this cell blank when no matching YOLO detection is found.
        return None if value == "" else value

    @property
    def short_side_nm(self) -> float:
        """Return the side length in nm of the largest square that fits inside the crop."""
        return min(self.width, self.height) / self.pixels_per_nm


class BackgroundMetadata(BaseModel):
    """The source collection and physical scale of a TEM background image."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False, str_strip_whitespace=True)

    filename: str = Field(min_length=1)
    fileset: str = Field(min_length=1)  # Original collection before merging.
    original_filename: str = Field(min_length=1)  # Crop name, not a verified micrograph ID.
    pixels_per_nm: float = Field(alias="resolution_px_nm", gt=0)
    width: PositiveInt
    height: PositiveInt


def _read_records[T: BaseModel](path: Path, model: type[T]) -> Iterator[T]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            try:
                yield model.model_validate(row)
            except ValueError as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error


def _read_source(directory: Path, record: ExperimentalMetadata | BackgroundMetadata) -> SourceImage:
    path = directory / record.filename
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Cannot read TEM image {path}")

    return SourceImage(pixels=cast(GrayImage, image), pixels_per_nm=record.pixels_per_nm)


def read_experimental_records(
    dataset: DatasetConfig, min_size_nm: float
) -> list[ExperimentalMetadata]:
    """Read TEM crop metadata and keep crops at least min_size_nm wide and tall."""
    records = _read_records(dataset.root / dataset.experimental_metadata, ExperimentalMetadata)
    return [record for record in records if record.short_side_nm >= min_size_nm]


def read_background_records(dataset: DatasetConfig, min_size_nm: float) -> list[BackgroundMetadata]:
    """Find unique TEM backgrounds large enough for the requested field of view.

    Measure the decoded images because the exported dimensions can be wrong.
    For identical grayscale images, keep the first eligible entry in CSV order.
    """
    directory = dataset.root / dataset.background_images
    records = _read_records(dataset.root / dataset.background_metadata, BackgroundMetadata)
    unique: dict[tuple[int, int, bytes], BackgroundMetadata] = {}
    filenames: set[str] = set()

    for record in records:
        if record.filename in filenames:
            raise ValueError(f"Duplicate background filename: {record.filename}")
        filenames.add(record.filename)

        pixels = _read_source(directory, record).pixels
        height, width = pixels.shape
        if (height, width) != (record.height, record.width):
            logger.warning("Using decoded dimensions {}x{} for {}", width, height, record.filename)
            record = record.model_copy(update={"width": width, "height": height})

        if min(width, height) / record.pixels_per_nm < min_size_nm:
            continue

        key = (height, width, hashlib.sha256(pixels.tobytes()).digest())
        unique.setdefault(key, record)

    return list(unique.values())


class ExperimentalDataset(Dataset[ExperimentalSample]):
    """Load a grayscale TEM crop and return it with its source micrograph ID.

    Use read_experimental_records to filter crops by size. The supplied transform
    controls rescaling, cropping and normalization when each image is read.
    """

    def __init__(
        self, directory: Path, records: Sequence[ExperimentalMetadata], transform: Transform
    ) -> None:
        self.directory = directory
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> ExperimentalSample:
        return self.sample(index)

    def sample(self, index: int, *, augmentation_seed: int | None = None) -> ExperimentalSample:
        """Load one TEM crop. Pass augmentation_seed to reproduce its random transform."""
        record = self.records[index]
        source = _read_source(self.directory, record)
        tensor = self.transform(source._replace(augmentation_seed=augmentation_seed))
        return ExperimentalSample(sample_id=record.filename, raw_png=record.raw_png, image=tensor)


class BackgroundDataset(Dataset[BackgroundSample]):
    """Load and transform grayscale TEM backgrounds for use in image comparisons.

    Pass the filtered, deduplicated records from read_background_records.
    """

    def __init__(
        self, directory: Path, records: Sequence[BackgroundMetadata], transform: Transform
    ) -> None:
        self.directory = directory
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> BackgroundSample:
        record = self.records[index]
        tensor = self.transform(_read_source(self.directory, record))
        return BackgroundSample(sample_id=record.filename, image=tensor)
