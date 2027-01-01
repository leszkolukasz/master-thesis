"""Show training progress in the terminal and send one set of metrics per epoch to the tracker.

Tasks and callbacks use Lightning's log() and log_dict() to record values. With
logger=False, Lightning still makes epoch values available in trainer.callback_metrics.
EpochMetricsLogger reads that dictionary and sends it to the configured experiment tracker.
"""

from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Any

import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.utilities.data import BType, extract_batch_size
from lightning.pytorch.utilities.types import STEP_OUTPUT
from loguru import logger
from rich.progress import Progress
from torch.optim import Optimizer

from src.evaluation.pipeline import ModelEvaluator, prepare_evaluation
from src.evaluation.runner import TranslationRunner
from src.nn.translation import TranslationModel
from src.schema import TrainConfig
from src.tasks import Task
from src.tracking.protocol import ExperimentTracker
from src.training.previews import ValidationPreviews
from src.utils.seeding import RNGState, capture_rng_state, restore_rng_state, seeded


class BatchProgress(Callback):
    """Show the number of completed batches and the latest values from training_step().

    The bar advances every batch and refreshes the values at most every 0.1 seconds
    and on the last batch.
    """

    def __init__(self, progress: Progress) -> None:
        self.progress = progress
        self.last_refresh = 0.0
        self.bar = progress.add_task("Training", total=None, prefix="", detail="")

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.progress.reset(
            self.bar,
            total=trainer.num_training_batches,
            description=f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs}",
        )

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: BType,
        batch_idx: int,
    ) -> None:
        now = perf_counter()
        if now - self.last_refresh < 0.1 and batch_idx + 1 < trainer.num_training_batches:
            self.progress.advance(self.bar)
            return

        self.last_refresh = now
        detail = ""
        if isinstance(outputs, dict):
            detail = "  ".join(
                f"{key}={float(value):.4f}"
                for key, value in outputs.items()
                if isinstance(value, torch.Tensor) and value.ndim == 0
            )
        self.progress.update(self.bar, advance=1, detail=detail)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.progress.remove_task(self.bar)


class OptimizationMetrics(Callback):
    """Track the learning rate and gradient size for each optimizer.

    With multiple optimizers, Task.optimizer_names supplies the metric suffixes
    in the order that configure_optimizers() returns the optimizers.
    """

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.learning_rates: dict[str, float] = {}

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pl_module.log_dict(self.learning_rates, on_step=False, on_epoch=True, logger=False)

    def on_before_optimizer_step(
        self, trainer: Trainer, pl_module: LightningModule, optimizer: Optimizer
    ) -> None:
        suffix = ""
        if len(trainer.optimizers) > 1:
            if not isinstance(pl_module, Task) or len(pl_module.optimizer_names) != len(
                trainer.optimizers
            ):
                raise ValueError("Provide one name per optimizer")
            suffix = "/" + pl_module.optimizer_names[trainer.optimizers.index(optimizer)]

        self.learning_rates[f"optim/lr{suffix}"] = float(optimizer.param_groups[0]["lr"])
        gradients = [
            parameter.grad
            for group in optimizer.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        ]
        if gradients:
            pl_module.log(
                f"optim/grad_norm{suffix}",
                torch.nn.utils.get_total_norm(gradients),
                on_step=False,
                on_epoch=True,
                batch_size=1,  # Don't weight by batch size.
                logger=False,
            )


@dataclass
class PhaseTiming:
    """Count samples and time batches during one training or validation pass."""

    previous_end: float = field(default_factory=perf_counter)
    batch_start: float = 0.0
    data_s: float = 0.0
    step_s: float = 0.0
    samples: int = 0

    def start_batch(self, batch: BType) -> None:
        self.batch_start = perf_counter()
        self.data_s += self.batch_start - self.previous_end
        self.samples += extract_batch_size(batch)

    def end_batch(self) -> None:
        self.previous_end = perf_counter()
        self.step_s += self.previous_end - self.batch_start

    def metrics(self, phase: str) -> dict[str, float]:
        return {
            f"perf/{phase}_data_s": self.data_s,
            f"perf/{phase}_step_s": self.step_s,
            f"perf/{phase}_samples_per_s": self.samples / max(self.data_s + self.step_s, 1e-9),
        }


class PerformanceMetrics(Callback):
    """Report how long each epoch takes and how many samples it processes per second."""

    def __init__(self) -> None:
        self.total_s = 0.0
        self.validation: PhaseTiming | None = None

    def state_dict(self) -> dict[str, float]:
        return {"total_s": self.total_s}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.total_s = state_dict["total_s"]

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if pl_module.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(pl_module.device)

        self.epoch_start = perf_counter()
        self.train = PhaseTiming(previous_end=self.epoch_start)
        self.validation = None

    def on_train_batch_start(
        self, trainer: Trainer, pl_module: LightningModule, batch: BType, batch_idx: int
    ) -> None:
        self.train.start_batch(batch)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: BType,
        batch_idx: int,
    ) -> None:
        self.train.end_batch()

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.validation = PhaseTiming()

    def on_validation_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: BType,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        assert self.validation is not None
        self.validation.start_batch(batch)

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: BType,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        assert self.validation is not None
        self.validation.end_batch()

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        epoch_s = perf_counter() - self.epoch_start
        self.total_s += epoch_s
        metrics = self.train.metrics("train")
        metrics["perf/epoch_s"] = epoch_s
        metrics["perf/train_total_s"] = self.total_s
        metrics["perf/io_bound_ratio"] = self.train.data_s / max(
            self.train.data_s + self.train.step_s, 1e-9
        )
        if self.validation is not None and self.validation.samples:
            metrics.update(self.validation.metrics("val"))
        if pl_module.device.type == "cuda":
            metrics["perf/max_vram_mb"] = (
                torch.cuda.max_memory_allocated(pl_module.device) / 1024**2
            )

        pl_module.log_dict(metrics, on_step=False, on_epoch=True, logger=False)


class TrainingState(Callback):
    """Save run settings and random generator states so training can resume.

    On resume, check that the run, data and settings match the checkpoint.
    Restore the random generator states just before the next epoch starts.
    """

    def __init__(self, *, config: TrainConfig, run_id: str | None, manifest_digest: str) -> None:
        self.resume_rng: RNGState | None = None
        self.metadata = {
            "train_seed": config.train.seed,
            "model_config": asdict(config.model),
            "task_config": asdict(config.task),
            "preprocessing": asdict(config.preprocessing),
            "manifest_sha256": manifest_digest,
            "run_id": run_id,
        }

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.resume_rng is not None:
            restore_rng_state(self.resume_rng)
            self.resume_rng = None

    def on_save_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        checkpoint.update(self.metadata)
        checkpoint["rng_state"] = capture_rng_state()

    def on_load_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        if "rng_state" not in checkpoint:
            raise ValueError("This checkpoint lacks RNG state. Load weights instead of resuming.")

        self.resume_rng = checkpoint["rng_state"]
        for key in self.metadata:
            if checkpoint[key] != self.metadata[key]:
                raise ValueError(f"Cannot resume with different {key}")


class EpochMetricsLogger(Callback):
    """Send the epoch's metrics to the tracker and show a summary in the terminal."""

    def __init__(self, *, tracker: ExperimentTracker, best_checkpoint: ModelCheckpoint) -> None:
        self.tracker = tracker
        self.best_checkpoint = best_checkpoint

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        metrics = {key: float(value) for key, value in trainer.callback_metrics.items()}
        monitor = self.best_checkpoint.monitor

        if monitor is not None and monitor in metrics:
            # Lightning updates the best checkpoint after this hook.
            current = metrics[monitor]
            best = self.best_checkpoint.best_model_score
            metrics["monitor"] = current
            select_best = min if self.best_checkpoint.mode == "min" else max
            metrics["monitor/best"] = (
                select_best(float(best), current) if best is not None else current
            )

        self.tracker.log_metrics(metrics, step=trainer.current_epoch)
        logger.info(
            "Epoch {} | {}",
            trainer.current_epoch + 1,
            "  ".join(
                f"{key}={value:.5f}"
                for key, value in metrics.items()
                if key.startswith("train/loss")
                or key in {"monitor", "monitor/best", "perf/epoch_s"}
            ),
        )


class ValidationMetrics(Callback):
    """Compute validation scores and periodically show the images used to obtain them.

    The runner references the live model. Only the inputs and evaluator are kept
    between epochs. Each preview uses the current epoch's translations.
    """

    def __init__(self, *, config: TrainConfig, tracker: ExperimentTracker) -> None:
        self.config = config
        self.tracker = tracker
        self.evaluation: ModelEvaluator | None = None
        self.previews: ValidationPreviews | None = None
        self.runner: TranslationRunner | None = None

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.sanity_checking:
            return

        preview = self.tracker.run_id is not None and self.config.preview.scheduled(
            trainer.current_epoch + 1, self.config.train.max_epochs
        )
        if not self.config.validation and not preview:
            return

        if not isinstance(pl_module, Task) or not isinstance(
            pl_module.inference_model, TranslationModel
        ):
            raise TypeError("Image evaluation requires a translation task")

        with seeded(self.config.evaluation.seed):
            if self.runner is None:
                self.runner = TranslationRunner(
                    model=pl_module.inference_model,
                    batch_size=self.config.evaluation.batch_size,
                    device=str(pl_module.device),
                )

            images = {}
            if self.config.validation:
                start = perf_counter()
                if self.evaluation is None:
                    self.evaluation = prepare_evaluation(
                        self.config,
                        split="validation",
                        comparisons=self.config.validation_comparisons,
                        translator=self.runner,
                    )

                output = self.evaluation.evaluate()
                images = output.image_sets
                scores = output.results
                names = {score.evaluation for score in scores}
                if len(names) != len(scores) or names != self.config.validation.keys():
                    raise ValueError("Expected exactly one score per validation entry")

                metrics = {f"val/{score.evaluation}": score.value for score in scores}
                metrics["perf/val_metric_s"] = perf_counter() - start
                pl_module.log_dict(metrics, on_step=False, on_epoch=True, logger=False)

            if preview:
                if self.previews is None:
                    self.previews = ValidationPreviews(
                        config=self.config, translator=self.runner, tracker=self.tracker
                    )
                self.previews.log(images, step=trainer.current_epoch)
