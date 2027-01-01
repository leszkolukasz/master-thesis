"""Hydra configuration for training and checkpoint initialization."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from omegaconf import MISSING

type Precision = Literal[
    16,
    32,
    64,
    "16",
    "32",
    "64",
    "bf16",
    "16-true",
    "16-mixed",
    "bf16-true",
    "bf16-mixed",
    "32-true",
    "64-true",
    "transformer-engine",
    "transformer-engine-float16",
]


@dataclass
class PreviewConfig:
    """Choose which image grids to log during validation and how often to show them."""

    every_n_epochs: int = MISSING
    num_samples: int = MISSING
    grids: dict[str, list[str]] = MISSING

    def __post_init__(self) -> None:
        if self.every_n_epochs < 1 or self.num_samples < 1:
            raise ValueError("Preview interval and sample count must be positive")

    def scheduled(self, epoch: int, max_epochs: int) -> bool:
        """Return whether to log previews for this epoch, counting from one."""
        return bool(self.grids) and (epoch in (1, max_epochs) or epoch % self.every_n_epochs == 0)


@dataclass
class TrainingConfig:
    seed: int = MISSING
    max_epochs: int = MISSING
    accelerator: str = MISSING
    batch_size: int = MISSING
    num_workers: int = MISSING
    precision: Precision = MISSING
    deterministic: bool | Literal["warn"] = MISSING
    limit_train_batches: int | float = MISSING
    limit_val_batches: int | float = MISSING
    fast_dev_run: bool | int = MISSING
    accumulate_grad_batches: int = MISSING
    monitor: str = MISSING
    mode: Literal["min", "max"] = MISSING
    resume_from: Path | None = None

    def __post_init__(self) -> None:
        if (
            min(self.max_epochs, self.batch_size) < 1
            or self.num_workers < 0
            or self.accumulate_grad_batches < 1
        ):
            raise ValueError("Invalid training budget or worker count")

        for name in ("limit_train_batches", "limit_val_batches"):
            limit = getattr(self, name)
            if isinstance(limit, float):
                if not 0 <= limit <= 1:
                    raise ValueError(f"{name} must be in [0, 1] as a fraction")
            elif limit < 0:
                raise ValueError(f"{name} must be a nonnegative batch count")

        if isinstance(self.fast_dev_run, int) and not isinstance(self.fast_dev_run, bool):
            if self.fast_dev_run < 1:
                raise ValueError("fast_dev_run must be a boolean or a positive batch count")


@dataclass
class InitializationConfig:
    """Select a checkpoint and source module to supply weights for a new training run."""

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
class UVCGANTrainTaskConfig(TaskConfig):
    _target_: str = "src.tasks.uvcgan_train.UVCGANTrainTask"
    generator_optimizer: AdamConfig = MISSING
    discriminator_optimizer: AdamConfig = MISSING
    cycle_weight: float = MISSING
    identity_weight: float = MISSING
    discriminator_features: int = MISSING
    init_gain: float = MISSING
