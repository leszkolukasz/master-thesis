"""Batched inference shared by deterministic and stochastic image translators."""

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


class Translator:
    """Run an evaluation model in batches and return normalized CPU images in input order."""

    def __init__(self, *, model: TranslationModel, batch_size: int, device: str) -> None:
        if batch_size < 1:
            raise ValueError("Expected positive translation batch size")

        self.model = model.to(device).eval()
        self.batch_size = batch_size
        self.device = torch.device(device)

    @property
    def directions(self) -> frozenset[Direction]:
        return self.model.directions

    @runtime_check
    def translate(
        self, images: Float32[Tensor, "n 1 h w"], *, direction: Direction, seed: int
    ) -> Float32[Tensor, "n 1 h w"]:
        """Use one random stream per call so separate batches never restart the same draw."""
        if direction not in self.directions:
            raise ValueError(f"Translator does not support {direction}")

        rng = torch.Generator(device=self.device).manual_seed(seed)
        batches: list[Tensor] = []
        with torch.inference_mode():
            for batch in images.split(self.batch_size):
                result = self.model.translate_batch(
                    batch.to(self.device), direction=direction, rng=rng
                )
                if result.shape != batch.shape or result.dtype != torch.float32:
                    raise ValueError("Translator must preserve batch shape and float32 dtype")
                batches.append(result.cpu())

        translated = torch.cat(batches)
        if not ((translated >= 0) & (translated <= 1)).all():
            raise ValueError("Translator must return finite image intensities in [0, 1]")
        return translated
