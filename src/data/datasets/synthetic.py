from dataclasses import fields
from math import isfinite
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
)
from torch.utils.data import Dataset

from src.data.types import CrystalParameters, SourceImage, SyntheticSample, Transform


class SyntheticMetadata(BaseModel):
    """The layout, pixel scale and parameter columns of a SPIRE dataset."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False, strict=True)

    n_files: PositiveInt  # Number of image/parameter file pairs.
    n_images_per_file: PositiveInt  # Rows per shard, used to map global indices.
    image_size_px: PositiveInt  # Side length of a square projection before cropping.
    nm_per_pixel: PositiveFloat  # Physical length per source pixel.
    params_list: tuple[str, ...]  # Column order in params_*.npy.

    @field_validator("params_list")
    @classmethod
    def validate_columns(cls, columns: tuple[str, ...]) -> tuple[str, ...]:
        required = {field.name for field in fields(CrystalParameters)}
        if missing := required.difference(columns):
            raise ValueError(f"Missing SPIRE columns: {sorted(missing)}")
        if len(set(columns)) != len(columns):
            raise ValueError("Duplicate SPIRE columns")

        return columns


class SyntheticDataset(Dataset[SyntheticSample]):
    """Load simulated SPIRE images and the crystal parameters used to generate them.

    Images are read on demand from memory-mapped NumPy files. The supplied
    transform changes only the image, so labels describe the original projection.
    """

    def __init__(self, directory: Path, transform: Transform) -> None:
        self.transform = transform
        path = directory / "metadata.json"
        try:
            self.metadata = SyntheticMetadata.model_validate_json(path.read_bytes())
        except ValidationError as error:
            raise ValueError(f"{path}: {error}") from error

        self.pixels_per_nm = 1 / self.metadata.nm_per_pixel
        self.directory = directory

        # Match columns by name because SPIRE may store them in a different order.
        columns = self.metadata.params_list
        self.parameter_columns = {
            field.name: columns.index(field.name) for field in fields(CrystalParameters)
        }

        self.images: list[np.memmap] = []
        self.params: list[np.memmap] = []

        image_size_px = self.metadata.image_size_px
        expected_image_shape = (self.metadata.n_images_per_file, image_size_px, image_size_px)
        expected_parameter_shape = (self.metadata.n_images_per_file, len(columns))

        for shard in range(self.metadata.n_files):
            images = np.load(directory / f"images_{shard}.npy", mmap_mode="r")
            params = np.load(directory / f"params_{shard}.npy", mmap_mode="r")

            if images.shape != expected_image_shape or images.dtype != np.uint8:
                raise ValueError(f"Invalid image layout in shard {shard}")
            if params.shape != expected_parameter_shape or params.dtype != np.float32:
                raise ValueError(f"Invalid parameter layout in shard {shard}")

            self.images.append(images)
            self.params.append(params)

    def __reduce__(self) -> tuple[type[Self], tuple[Path, Transform]]:
        # Spawned workers must reopen mappings instead of serializing entire shards.
        return type(self), (self.directory, self.transform)

    def __len__(self) -> int:
        return self.metadata.n_files * self.metadata.n_images_per_file

    def __getitem__(self, index: int) -> SyntheticSample:
        return self.sample(index)

    def sample(self, index: int, *, augmentation_seed: int | None = None) -> SyntheticSample:
        """Return one projection and its labels. Set augmentation_seed to repeat the crop."""
        if not 0 <= index < len(self):
            raise IndexError(index)

        file_index, index_in_file = divmod(index, self.metadata.n_images_per_file)
        image = self.images[file_index][index_in_file]

        parameter_row = self.params[file_index][index_in_file]
        parameters = {
            name: float(parameter_row[column]) for name, column in self.parameter_columns.items()
        }
        if not all(isfinite(value) for value in parameters.values()):
            raise ValueError(f"Invalid parameters at {index}")

        return SyntheticSample(
            sample_id=f"{self.directory.name}:{file_index}:{index_in_file}",
            image=self.transform(
                SourceImage(
                    pixels=image,
                    pixels_per_nm=self.pixels_per_nm,
                    augmentation_seed=augmentation_seed,
                )
            ),
            parameters=CrystalParameters(**parameters),
        )
