"""PLB perturbations for normalized grayscale CPU batches."""

from math import isfinite

import numpy as np
import torch
from jaxtyping import Float32
from torch import Tensor

from external.PLB.regression.src.plbregression import noise
from src.utils.typecheck import runtime_check


@runtime_check
def gaussian_noise(
    images: Float32[Tensor, "n 1 h w"], *, sigma: float, seed: int
) -> Float32[Tensor, "n 1 h w"]:
    """Add seeded noise with standard deviation sigma in [0, 1] intensity units."""
    if not isfinite(sigma) or sigma < 0:
        raise ValueError("Expected finite nonnegative noise sigma")

    # PLB defines magnitude as six standard deviations.
    noisy = noise.gaussian_noise(
        images.detach().squeeze(1).numpy(),
        magnitude=6.0 * sigma,
        rng=np.random.default_rng(seed),
    )
    return torch.from_numpy(noisy).unsqueeze(1).float().clamp_(0, 1)


@runtime_check
def gaussian_blur(
    images: Float32[Tensor, "n 1 h w"], *, sigma_px: float, seed: int | None = None
) -> Float32[Tensor, "n 1 h w"]:
    """Blur each image with PLB's reflected boundaries and sigma in pixels. The seed is ignored."""
    if not isfinite(sigma_px) or sigma_px <= 0:
        raise ValueError("Expected finite positive blur sigma_px")

    blurred = noise.gaussian_blur(images.detach().squeeze(1).numpy(), kernel_size=sigma_px)
    return torch.from_numpy(blurred).unsqueeze(1).float()


@runtime_check
def microscopic_noise(
    images: Float32[Tensor, "n 1 h w"], *, strength: float, seed: int
) -> Float32[Tensor, "n 1 h w"]:
    """Blend in PLB's seeded grain, blur and sensor simulation at strength in [0, 1].

    Zero preserves the original float pixels. PLB quantizes the simulated output to uint8.
    """
    if not 0 <= strength <= 1:
        raise ValueError("Expected microscopic noise strength in [0, 1]")
    if strength == 0:
        return images

    sensor_pixels = images.detach().squeeze(1).numpy() * 255.0
    noisy = noise.add_microscopic_noise(
        sensor_pixels, strength=strength, rng=np.random.default_rng(seed)
    )
    return torch.from_numpy(noisy).unsqueeze(1).float().div_(255.0)
