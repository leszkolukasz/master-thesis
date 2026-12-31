"""Hydra configuration for training and checkpoint initialization."""

from dataclasses import dataclass
from pathlib import Path

from omegaconf import MISSING


@dataclass
class TrainingConfig:
    max_epochs: int = MISSING
    accelerator: str = MISSING
    batch_size: int = MISSING
    num_workers: int = MISSING
    batches_per_epoch: int = MISSING
    validation_batches: int = MISSING
    monitor: str = MISSING
    resume_from: Path | None = None

    def __post_init__(self) -> None:
        if (
            min(self.max_epochs, self.batch_size, self.batches_per_epoch, self.validation_batches)
            < 1
            or self.num_workers < 0
        ):
            raise ValueError("Invalid training budget or worker count")


@dataclass
class InitializationConfig:
    checkpoint: Path = MISSING
    source_module: str = ""


@dataclass
class TaskConfig:
    _target_: str = MISSING


@dataclass
class AdamConfig:
    _target_: str = "torch.optim.Adam"
    _partial_: bool = True
    lr: float = MISSING
    betas: list[float] = MISSING


@dataclass
class UVCGANTaskConfig(TaskConfig):
    _target_: str = "src.tasks.uvcgan.UVCGANTask"
    generator_optimizer: AdamConfig = MISSING
    discriminator_optimizer: AdamConfig = MISSING
    cycle_weight: float = MISSING
    identity_weight: float = MISSING
    discriminator_features: int = MISSING
    init_gain: float = MISSING
