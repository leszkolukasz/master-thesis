"""Lightning callbacks for the shared tracker and Rich display."""

from dataclasses import asdict
from typing import Any

from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.utilities.types import STEP_OUTPUT
from loguru import logger
from rich.progress import Progress

from src.evaluation.pipeline import ModelEvaluator, prepare_evaluation
from src.evaluation.runner import TranslationRunner
from src.nn.translation import TranslationModel
from src.schema import TrainConfig
from src.tasks import Task
from src.tracking.protocol import ExperimentTracker
from src.utils.seeding import RNGState, capture_rng_state, restore_rng_state, seeded


class BatchProgress(Callback):
    """Show training batches inside the same Rich session as data preparation."""

    def __init__(self, progress: Progress) -> None:
        self.progress = progress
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
        batch: object,
        batch_idx: int,
    ) -> None:
        self.progress.advance(self.bar)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.progress.remove_task(self.bar)


class TrainingRun(Callback):
    """Log epoch means and attach reconstruction metadata to Lightning checkpoints."""

    def __init__(
        self, *, config: TrainConfig, tracker: ExperimentTracker, manifest_digest: str
    ) -> None:
        self.tracker = tracker
        self.resume_rng: RNGState | None = None
        self.metadata = {
            "train_seed": config.train.seed,
            "model_config": asdict(config.model),
            "task_config": asdict(config.task),
            "preprocessing": asdict(config.preprocessing),
            "manifest_sha256": manifest_digest,
            "run_id": tracker.run_id,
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

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        metrics = {key: float(value) for key, value in trainer.callback_metrics.items()}
        self.tracker.log_metrics(metrics, step=trainer.current_epoch)
        logger.info(
            "Epoch {} | {}",
            trainer.current_epoch + 1,
            "  ".join(f"{key}={value:.5f}" for key, value in metrics.items()),
        )


class ValidationMetrics(Callback):
    """Measure realism after Lightning enters evaluation mode, using the live inference model."""

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        self.evaluation: ModelEvaluator | None = None

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.sanity_checking:
            return
        if not isinstance(pl_module, Task) or not isinstance(
            pl_module.inference_model, TranslationModel
        ):
            raise TypeError("Image evaluation requires a translation task")

        with seeded(self.config.evaluation.seed):
            if self.evaluation is None:
                # The runner references the live model, whose weights change in place.
                runner = TranslationRunner(
                    model=pl_module.inference_model,
                    batch_size=self.config.evaluation.batch_size,
                    device=str(pl_module.device),
                )
                self.evaluation = prepare_evaluation(
                    self.config,
                    split="validation",
                    comparisons=self.config.validation,
                    translator=runner,
                )

            scores = self.evaluation.evaluate().results

        metrics = {
            f"validation/{s.evaluation}/{s.candidate}/{s.extractor}/{s.metric}": s.value
            for s in scores
        }
        # Keep scores available to ModelCheckpoint. Only TrainingRun writes to our tracker.
        pl_module.log_dict(metrics, on_step=False, on_epoch=True, logger=False)
