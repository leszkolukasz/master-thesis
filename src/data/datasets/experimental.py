import csv
from typing import cast

import cv2
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator
from torch.utils.data import Dataset

from src.data.transforms import GrayImage, SourceImage, Transform
from src.data.types import ExperimentalSample
from src.schema.data import DatasetConfig


class ExperimentalMetadata(BaseModel):
    """Validate one PLB detection exported by the team's data_summary notebook."""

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
        """Return the largest square field that fits without padding."""
        return min(self.width, self.height) / self.pixels_per_nm


class ExperimentalDataset(Dataset[ExperimentalSample]):
    """Index TEM crops whose shorter side is at least min_size_nm.

    Pass the original grayscale pixels and pixel density to the transform.
    Keep the source micrograph ID alongside the transformed image.
    """

    def __init__(self, dataset: DatasetConfig, min_size_nm: float, transform: Transform) -> None:
        self.directory = dataset.root / dataset.experimental_images
        self.transform = transform
        self.records: list[ExperimentalMetadata] = []

        path = dataset.root / dataset.experimental_metadata
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                try:
                    record = ExperimentalMetadata.model_validate(row)
                except ValueError as error:
                    raise ValueError(f"{path}:{reader.line_num}: {error}") from error

                if record.short_side_nm >= min_size_nm:
                    self.records.append(record)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> ExperimentalSample:
        record = self.records[index]
        path = self.directory / record.filename
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"Cannot read TEM image {path}")

        tensor = self.transform(SourceImage(cast(GrayImage, image), record.pixels_per_nm))
        return ExperimentalSample(record.filename, record.raw_png, tensor)
