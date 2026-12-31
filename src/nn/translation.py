"""Image translation interface shared by training and inference."""

from abc import ABC, abstractmethod

import torch
from jaxtyping import Float32
from torch import Tensor, nn

from src.schema.translators import Direction
from src.utils.typecheck import runtime_check


class TranslationModel(nn.Module, ABC):
    """Implement one translation batch, including any method-specific sampling steps."""

    directions: frozenset[Direction]

    @abstractmethod
    @runtime_check
    def translate_batch(
        self, images: Float32[Tensor, "n 1 h w"], *, direction: Direction, rng: torch.Generator
    ) -> Float32[Tensor, "n 1 h w"]:
        """Preserve shape, order and [0, 1] range. Use the supplied device RNG for all draws."""
        ...
