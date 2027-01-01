"""Local SPIRE projections with the PLB dataset_03 sampling protocol."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
from loguru import logger
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt

from external.PLB.spire.diamond import sample_diamond
from src.data.datasets.synthetic import SyntheticMetadata
from src.integrations.spire.renderer import SPIRE, build_spire, render_shard
from src.schema.data import SpireConfig
from src.utils.files import file_sha256
from src.utils.metadata import get_git_commit


class ProjectionSettings(BaseModel):
    """Fixed Diamond geometry in nm and the SPIRE sampling resolution."""

    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False)
    width_px: PositiveInt = Field(alias="W")
    image_depth: PositiveInt
    membrane_distance: float
    membrane_thickness: PositiveFloat
    slice_height: PositiveFloat
    slice_thickness: PositiveFloat
    slice_width: PositiveFloat
    structure_type: Literal[1]


class SamplingRanges(BaseModel):
    """Parameter ranges from PLB dataset_03."""

    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False)
    slice_position: str
    unit_cell_scale_nm: tuple[PositiveFloat, PositiveFloat]
    volume_proportion: tuple[float, float]


class DiamondMetadata(SyntheticMetadata):
    """Simulation settings and parameter ranges for a dataset of Diamond projections."""

    # PLB uses this spelling in its exported metadata.
    fixed_parameters: ProjectionSettings = Field(
        validation_alias=AliasChoices("fixed_parameters", "fixed_paramters"),
        serialization_alias="fixed_paramters",
    )
    random_params_ranges: SamplingRanges


class GeneratedMetadata(DiamondMetadata):
    """Simulation settings and simulator version used to reproduce a local dataset."""

    seed: int
    spire_commit: str
    settings_sha256: str


def generate_synthetic(config: SpireConfig, *, template: Path) -> Path:
    """Generate labeled SPIRE projections using the template dataset's parameter ranges.

    Return the dataset directory. If it exists, reuse it only when the generation
    settings match.
    """
    directory = template.parent / config.name
    source = DiamondMetadata.model_validate_json((template / "metadata.json").read_bytes())
    metadata = _generated_metadata(config, source=source)

    if directory.exists():
        saved = GeneratedMetadata.model_validate_json((directory / "metadata.json").read_bytes())
        if saved != metadata:
            raise FileExistsError(
                f"Different SPIRE configuration at {directory}. Choose another spire.name."
            )

        # Mapping checks the NumPy headers and catches truncated files without reading pixels.
        for filename in ("images_0.npy", "params_0.npy"):
            np.load(directory / filename, mmap_mode="r")

        logger.info("Reusing {} SPIRE projections in {}", config.samples, directory)
        return directory

    fixed = source.fixed_parameters.model_dump(by_alias=True)
    ranges = source.random_params_ranges
    rng = random.Random(config.seed)
    draws = [
        fixed
        | sample_diamond(
            rng,
            unit_cell_scale_nm=ranges.unit_cell_scale_nm,
            volume_proportion=ranges.volume_proportion,
        )
        for _ in range(config.samples)
    ]
    labels = np.array(
        [[draw[key] for key in source.params_list] for draw in draws], dtype=np.float32
    )

    build_spire(config.build_dir, workers=config.workers)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp)
        render_shard(
            staging / "images_0.npy",
            build_dir=config.build_dir,
            draws=draws,
            size=source.image_size_px,
            workers=config.workers,
        )
        np.save(staging / "params_0.npy", labels)

        (staging / "metadata.json").write_text(metadata.model_dump_json(by_alias=True, indent=2))
        staging.rename(directory)

    return directory


def _generated_metadata(config: SpireConfig, *, source: DiamondMetadata) -> GeneratedMetadata:
    return GeneratedMetadata(
        n_files=1,
        n_images_per_file=config.samples,
        image_size_px=source.image_size_px,
        nm_per_pixel=source.nm_per_pixel,
        params_list=source.params_list,
        fixed_parameters=source.fixed_parameters,
        random_params_ranges=source.random_params_ranges,
        seed=config.seed,
        spire_commit=get_git_commit(SPIRE),
        settings_sha256=file_sha256(SPIRE / "global_settings.conf"),
    )
