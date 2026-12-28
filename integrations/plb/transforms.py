"""UVCGAN training crops from the pinned PLB checkout."""

from functools import partial

from plbregression.transforms import RandomRotatedShiftedCrop
from torchvision.transforms import Compose, ToTensor

from src.data.transforms import rescale
from src.schema.data import PreprocessingConfig


def synthetic_train_transform(config: PreprocessingConfig) -> Compose:
    """Apply PLB's uniform SPIRE crop and scale uint8 pixels to [0, 1]."""
    return Compose(
        [
            partial(rescale, config=config),
            RandomRotatedShiftedCrop(
                target_px=config.image_size,
                interpolation="cubic",
                distribution="uniform",
                allow_background_crop=False,
                allow_horizontal_flips=False,
            ),
            ToTensor(),
        ]
    )


def experimental_train_transform(config: PreprocessingConfig) -> Compose:
    """Apply PLB's TEM flips and normally distributed shifts after physical rescaling."""
    return Compose(
        [
            partial(rescale, config=config),
            RandomRotatedShiftedCrop(
                target_px=config.image_size,
                interpolation="linear",
                distribution="normal",
                allow_background_crop=False,
                allow_horizontal_flips=True,
            ),
            ToTensor(),
        ]
    )
