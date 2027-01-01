"""Batched inference shared by deterministic and stochastic translation models."""

from pathlib import Path

import torch
from jaxtyping import Float32
from torch import Tensor

from src.nn.translation import TranslationModel
from src.schema.models import Direction
from src.training.checkpoints import load_translation_model
from src.utils.typecheck import runtime_check


class TranslationRunner:
    """Run a TranslationModel on a collection of images and return the results on CPU.

    The runner moves the supplied model to the selected device and switches it
    to evaluation mode.
    """

    def __init__(self, *, model: TranslationModel, batch_size: int, device: str) -> None:
        if batch_size < 1:
            raise ValueError("Expected positive translation batch size")

        self.model = model.to(device).eval()
        self.batch_size = batch_size
        self.device = torch.device(device)

    @classmethod
    def from_checkpoint(cls, path: Path, *, batch_size: int, device: str) -> "TranslationRunner":
        """Load the translation model and prepare it for batched inference."""
        model = load_translation_model(path)

        return cls(model=model, batch_size=batch_size, device=device)

    @property
    def directions(self) -> frozenset[Direction]:
        return self.model.directions

    @runtime_check
    def translate(
        self, images: Float32[Tensor, "n 1 h w"], *, direction: Direction, seed: int
    ) -> Float32[Tensor, "n 1 h w"]:
        """Translate normalized grayscale images and return them on the CPU in input order.

        The seed controls random sampling across the entire call, including all batches.
        """
        if direction not in self.directions:
            raise ValueError(f"Translation model does not support {direction}")

        # Use one random stream per call so separate batches never restart the same draw.
        rng = torch.Generator(device=self.device).manual_seed(seed)
        batches: list[Tensor] = []
        with torch.inference_mode():
            for batch in images.split(self.batch_size):
                result = self.model.translate_batch(
                    batch.to(self.device), direction=direction, rng=rng
                )
                if result.shape != batch.shape or result.dtype != torch.float32:
                    raise ValueError(
                        "Translation model must preserve batch shape and float32 dtype"
                    )
                batches.append(result.cpu())

        translated = torch.cat(batches)
        if not ((translated >= 0) & (translated <= 1)).all():
            raise ValueError("Translation model must return finite image intensities in [0, 1]")
        return translated
