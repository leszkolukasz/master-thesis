"""Lightning tasks own optimization and expose only the model needed for inference."""

from lightning.pytorch import LightningModule
from torch import nn


class Task[M: nn.Module](LightningModule):
    """Keep training-only networks outside the inference model."""

    # Multi-optimizer tasks name their optimizers in configure_optimizers order.
    optimizer_names: tuple[str, ...] = ()

    def __init__(self, model: M) -> None:
        super().__init__()
        self.model: M = model

    @property
    def inference_model(self) -> M:
        return self.model
