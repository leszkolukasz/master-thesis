"""Single-channel samples in [0, 1] and original SPIRE labels."""

from dataclasses import dataclass

from jaxtyping import Float32
from torch import Tensor


@dataclass(frozen=True)
class CrystalParameters:
    """Raw SPIRE parameters in nm, volume fraction and signed direction components."""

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
