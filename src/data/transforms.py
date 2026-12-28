"""Physical rescaling, crop geometry and intensity conversion for SPIRE and TEM."""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple, cast

import cv2
import numpy as np
from jaxtyping import Float32
from numpy.typing import NDArray
from torch import Tensor
from torchvision.transforms import Compose, ToTensor

from src.schema.data import PreprocessingConfig

type GrayImage = NDArray[np.uint8]


class SourceImage(NamedTuple):
    """Grayscale source pixels and their sampling density before rescaling."""

    pixels: GrayImage
    pixels_per_nm: float


type Transform = Callable[[SourceImage], Float32[Tensor, "1 H W"]]


def rescale(source: SourceImage, config: PreprocessingConfig) -> GrayImage:
    """Resize the entire image to the target physical scale before cropping."""
    image, pixels_per_nm = source
    if (
        image.ndim != 2
        or image.dtype != np.uint8
        or not np.isfinite(pixels_per_nm)
        or pixels_per_nm <= 0
    ):
        raise ValueError("Expected uint8 grayscale data and a positive finite pixel density")

    height, width = image.shape
    # Match PLB's operation order and truncation at fractional pixel boundaries.
    target_pixels_per_nm = config.image_size / config.image_size_nm
    new_width = int(width * target_pixels_per_nm / pixels_per_nm)
    new_height = int(height * target_pixels_per_nm / pixels_per_nm)
    if min(new_width, new_height) < config.image_size:
        raise ValueError("Image too small for the requested physical field of view")

    if (new_height, new_width) == image.shape:
        return image

    return cast(GrayImage, cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA))


def center_crop(image: GrayImage, size_px: int) -> GrayImage:
    """Extract the benchmark square, rounding the top-left corner down."""
    height, width = image.shape
    if not 0 < size_px <= min(height, width):
        raise ValueError("Invalid crop size")

    top = (height - size_px) // 2
    left = (width - size_px) // 2
    # ToTensor needs writable memory even for read-only SPIRE mappings.
    return image[top : top + size_px, left : left + size_px].copy()


def evaluation_transform(config: PreprocessingConfig) -> Compose:
    """Use PLB's integer center convention and scale uint8 pixels to [0, 1]."""
    return Compose(
        [
            partial(rescale, config=config),
            partial(center_crop, size_px=config.image_size),
            ToTensor(),
        ]
    )
