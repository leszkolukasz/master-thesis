"""Lightning tasks own optimization and expose only the model needed for inference."""

from lightning.pytorch import LightningModule
from torch import nn


class Task[M: nn.Module](LightningModule):
    """Define how Lightning trains a model and which part to use for inference.

    Keep auxiliary networks such as discriminators on the task so evaluation
    can load the model on its own.
    """

    # Multi-optimizer tasks name their optimizers in configure_optimizers order.
    optimizer_names: tuple[str, ...] = ()

    def __init__(self, model: M) -> None:
        super().__init__()
        self.model: M = model

    @property
    def inference_model(self) -> M:
        return self.model
