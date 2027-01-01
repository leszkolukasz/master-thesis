"""Prepare SPIRE projections and TEM images at a common physical scale."""

from functools import partial

import numpy as np
from torchvision.transforms import Compose, ToTensor

from external.PLB.regression.src.plbregression.transforms import (
    RandomRotatedShiftedCrop,
    rescale_to_resolution,
)
from external.PLB.uvcgan.metrics.benchmark_data import center_crop
from src.data.types import GrayImage, SourceImage
from src.schema.data import PreprocessingConfig


def rescale(source: SourceImage, config: PreprocessingConfig) -> GrayImage:
    """Resize the entire image to the target physical scale before cropping."""
    image, pixels_per_nm = source.pixels, source.pixels_per_nm
    if (
        image.ndim != 2
        or image.dtype != np.uint8
        or not np.isfinite(pixels_per_nm)
        or pixels_per_nm <= 0
    ):
        raise ValueError("Expected uint8 grayscale data and a positive finite pixel density")

    scaled = rescale_to_resolution(
        image,
        pixels_per_nm=pixels_per_nm,
        target_nm=config.image_size_nm,
        target_px=config.image_size,
    )
    if min(scaled.shape) < config.image_size:
        raise ValueError("Image too small for the requested physical field of view")

    return scaled


def evaluation_transform(config: PreprocessingConfig) -> Compose:
    """Rescale, take PLB's benchmark center crop and normalize to [0, 1]."""
    return Compose(
        [
            partial(rescale, config=config),
            partial(center_crop, size=config.image_size),
            ToTensor(),
        ]
    )


def _training_crop(
    source: SourceImage, *, config: PreprocessingConfig, crop: RandomRotatedShiftedCrop
) -> GrayImage:
    rng = (
        np.random.default_rng(source.augmentation_seed)
        if source.augmentation_seed is not None
        else None
    )
    return crop(rescale(source, config), rng=rng)


def synthetic_train_transform(config: PreprocessingConfig) -> Compose:
    """Rescale SPIRE images, randomly rotate and shift the crop, then normalize to [0, 1]."""
    return Compose(
        [
            partial(
                _training_crop,
                config=config,
                crop=RandomRotatedShiftedCrop(
                    target_px=config.image_size,
                    interpolation="cubic",
                    distribution="uniform",
                    allow_background_crop=False,
                    allow_horizontal_flips=False,
                ),
            ),
            ToTensor(),
        ]
    )


def experimental_train_transform(config: PreprocessingConfig) -> Compose:
    """Rescale TEM images, randomly rotate, shift or flip the crop, then normalize to [0, 1]."""
    return Compose(
        [
            partial(
                _training_crop,
                config=config,
                crop=RandomRotatedShiftedCrop(
                    target_px=config.image_size,
                    interpolation="linear",
                    distribution="normal",
                    allow_background_crop=False,
                    allow_horizontal_flips=True,
                ),
            ),
            ToTensor(),
        ]
    )
