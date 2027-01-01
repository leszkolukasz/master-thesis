"""Image translation interface shared by training and inference."""

from abc import ABC, abstractmethod

import torch
from jaxtyping import Float32
from torch import Tensor, nn

from src.schema.models import Direction
from src.utils.typecheck import runtime_check


class TranslationModel(nn.Module, ABC):
    """Translate one batch on the model device. TranslationRunner handles batching and seeding."""

    directions: frozenset[Direction]

    @abstractmethod
    @runtime_check
    def translate_batch(
        self, images: Float32[Tensor, "n 1 h w"], *, direction: Direction, rng: torch.Generator
    ) -> Float32[Tensor, "n 1 h w"]:
        """Translate a batch of grayscale images in the requested direction.

        Preserve image shape, order and the [0, 1] intensity range. Use rng for any
        random sampling so callers can reproduce the translation.
        """
        ...
