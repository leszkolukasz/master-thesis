"""Image-space UVCGAN training with PLB generators and PatchGAN discriminators."""

from collections.abc import Callable, Iterable

import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Optimizer

from external.PLB.common.abstract_model import init_weights
from external.PLB.uvcgan.base.networks import NLayerDiscriminator
from src.data.unpaired import UnpairedBatch
from src.nn.uvcgan import UVCGAN
from src.tasks import Task
from src.utils.typecheck import runtime_check

type OptimizerFactory = Callable[[Iterable[nn.Parameter]], Optimizer]


@runtime_check
def patch_loss(scores: Float[Tensor, "batch 1 h w"], *, real: bool) -> Float[Tensor, ""]:
    """Measure how closely each patch score matches the requested real or fake label."""
    return F.mse_loss(scores, torch.ones_like(scores) if real else torch.zeros_like(scores))


class UVCGANTrainTask(Task[UVCGAN]):
    """Train UVCGAN to translate between unpaired SPIRE and TEM images.

    The generators learn from adversarial, cycle and identity losses. Each
    discriminator learns to distinguish real images from translations in its domain.
    """

    optimizer_names = ("generator", "discriminator")

    def __init__(
        self,
        model: UVCGAN,
        *,
        generator_optimizer: OptimizerFactory,
        discriminator_optimizer: OptimizerFactory,
        cycle_weight: float,
        identity_weight: float,
        discriminator_features: int,
        init_gain: float,
    ) -> None:
        super().__init__(model)
        self.automatic_optimization = False
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.cycle_weight = cycle_weight
        self.identity_weight = identity_weight

        self.discriminators = nn.ModuleDict()
        for domain in ("synthetic", "experimental"):
            discriminator = NLayerDiscriminator(
                image_shape=model.synthetic_to_tem.image_shape, ndf=discriminator_features
            )
            init_weights(discriminator, {"name": "normal", "init_gain": init_gain})
            self.discriminators[domain] = discriminator

    def configure_optimizers(self) -> list[Optimizer]:
        return [
            self.generator_optimizer(self.model.parameters()),
            self.discriminator_optimizer(self.discriminators.parameters()),
        ]

    def _translate(self, batch: UnpairedBatch) -> UnpairedBatch:
        return UnpairedBatch(
            synthetic=self.model.tem_to_synthetic(batch.experimental),
            experimental=self.model.synthetic_to_tem(batch.synthetic),
        )

    @runtime_check
    def _cycle_loss(self, batch: UnpairedBatch, fake: UnpairedBatch) -> Float[Tensor, ""]:
        reconstructed = self._translate(fake)
        return F.l1_loss(reconstructed.synthetic, batch.synthetic) + F.l1_loss(
            reconstructed.experimental, batch.experimental
        )

    def training_step(self, batch: UnpairedBatch, batch_idx: int) -> dict[str, Tensor]:
        """Update the generators and discriminators and return their losses for display."""
        optimizers = self.optimizers()
        if not isinstance(optimizers, list):
            raise RuntimeError("UVCGAN requires two optimizers")

        generator, discriminator = optimizers
        generator.zero_grad()
        discriminator.zero_grad()

        synthetic_disc = self.discriminators["synthetic"]
        experimental_disc = self.discriminators["experimental"]

        # Generator loss
        # Keep the gradient through PatchGAN to the generated images only.
        self.toggle_optimizer(generator)

        fake = self._translate(batch)
        cycle = self._cycle_loss(batch, fake)

        identity = F.l1_loss(
            self.model.tem_to_synthetic(batch.synthetic), batch.synthetic
        ) + F.l1_loss(self.model.synthetic_to_tem(batch.experimental), batch.experimental)

        adversarial = patch_loss(synthetic_disc(fake.synthetic), real=True) + patch_loss(
            experimental_disc(fake.experimental), real=True
        )
        generator_loss = adversarial + self.cycle_weight * cycle + self.identity_weight * identity

        self.untoggle_optimizer(generator)

        # Discriminator loss
        synthetic_fake = patch_loss(synthetic_disc(fake.synthetic.detach()), real=False)
        synthetic_real = patch_loss(synthetic_disc(batch.synthetic), real=True)
        experimental_fake = patch_loss(experimental_disc(fake.experimental.detach()), real=False)
        experimental_real = patch_loss(experimental_disc(batch.experimental), real=True)

        discriminator_loss = synthetic_fake + synthetic_real + experimental_fake + experimental_real

        self.manual_backward(generator_loss + discriminator_loss)
        generator.step()
        discriminator.step()

        self.log_dict(
            {
                "train/loss/generator": generator_loss,
                "train/loss/discriminator": discriminator_loss,
                "train/loss/discriminator_real": synthetic_real + experimental_real,
                "train/loss/discriminator_fake": synthetic_fake + experimental_fake,
                "train/loss/cycle": cycle,
                "train/loss/identity": identity,
                "train/loss/adversarial": adversarial,
            },
            on_step=False,
            on_epoch=True,
            logger=False,
        )

        return {"generator": generator_loss.detach(), "discriminator": discriminator_loss.detach()}

    def validation_step(self, batch: UnpairedBatch, batch_idx: int) -> None:
        """Measure how well each image survives translation to the other domain and back."""
        cycle = self._cycle_loss(batch, self._translate(batch))
        self.log("val/loss/cycle", cycle, on_step=False, on_epoch=True, logger=False)
