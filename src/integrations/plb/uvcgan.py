"""PLB generator inference for evaluation smoke tests."""

from collections.abc import Callable

import torch
from jaxtyping import Float32
from loguru import logger
from torch import Tensor

from external.PLB.common.abstract_model import init_weights
from external.PLB.uvcgan.models.generator.vitunet import ViTUNetGenerator
from src.evaluation.translation import TranslationModel
from src.schema.translators import Direction
from src.utils.typecheck import runtime_check


class RandomUVCGAN(TranslationModel):
    """Run two independently initialized PLB generators without pretrained weights."""

    directions: frozenset[Direction] = frozenset({"forward", "reverse"})

    def __init__(
        self,
        *,
        generator: Callable[[], ViTUNetGenerator],
        init_gain: float,
        seed: int,
    ) -> None:
        super().__init__()
        logger.warning("UVCGAN uses random weights. Scores are for pipeline checks only.")

        # Build both networks in PLB order without consuming the caller's CPU RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.synthetic_to_tem = generator()
            init_weights(self.synthetic_to_tem, {"name": "normal", "init_gain": init_gain})
            self.tem_to_synthetic = generator()
            init_weights(self.tem_to_synthetic, {"name": "normal", "init_gain": init_gain})

    @runtime_check
    def translate_batch(
        self, images: Float32[Tensor, "n 1 h w"], *, direction: Direction, rng: torch.Generator
    ) -> Float32[Tensor, "n 1 h w"]:
        """UVCGAN is deterministic after initialization, so it needs no sampling noise."""
        model = self.synthetic_to_tem if direction == "forward" else self.tem_to_synthetic
        if tuple(images.shape[1:]) != tuple(model.image_shape):
            raise ValueError(f"UVCGAN expects {model.image_shape}, got {images.shape[1:]}")

        return model(images)
