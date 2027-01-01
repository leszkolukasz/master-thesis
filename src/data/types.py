"""Single-channel samples in [0, 1] and original SPIRE labels."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from jaxtyping import Float32
from numpy.typing import NDArray
from torch import Tensor

type GrayImage = NDArray[np.uint8]


class SourceImage(NamedTuple):
    """A grayscale image and its pixel scale before the dataset transform runs."""

    pixels: GrayImage
    pixels_per_nm: float
    augmentation_seed: int | None = None


type Transform = Callable[[SourceImage], Float32[Tensor, "1 H W"]]


@dataclass(frozen=True)
class CrystalParameters:
    """The geometry and viewing direction used to simulate a SPIRE projection.

    Cell size and slice position are in nm. The channel volume is a fraction,
    and the signed Miller indices describe the viewing direction.
    """

    uc_scale_ab: float
    channel_vol_prop: float
    slice_position: float
    h: float
    k: float
    l: float  # noqa: E741 - SPIRE column for the third Miller index


@dataclass(frozen=True)
class SyntheticSample:
    """A cropped SPIRE projection with its original simulation parameters.

    Attributes:
        sample_id: Source identifier in the form `dataset:file_index:index_in_file`.
        image: Grayscale float32 tensor of shape (1, H, W) with intensities in [0, 1].
        parameters: Crystal geometry and slice position used to generate the projection.
    """

    sample_id: str
    image: Float32[Tensor, "1 H W"]
    parameters: CrystalParameters


@dataclass(frozen=True)
class ExperimentalSample:
    """A TEM crop linked to its source micrograph.

    Attributes:
        sample_id: Filename of the individual PLB crop.
        raw_png: Filename of the original TEM micrograph. Crops from the same
            micrograph share this value and should stay in the same dataset split.
        image: Grayscale float32 tensor of shape (1, H, W) with intensities in [0, 1].
    """

    sample_id: str
    raw_png: str
    image: Float32[Tensor, "1 H W"]


@dataclass(frozen=True)
class BackgroundSample:
    """A TEM background without a verified source micrograph ID.

    Attributes:
        sample_id: Unique filename in the merged background directory.
        image: Grayscale float32 tensor of shape (1, H, W) with intensities in [0, 1].
    """

    sample_id: str
    image: Float32[Tensor, "1 H W"]
