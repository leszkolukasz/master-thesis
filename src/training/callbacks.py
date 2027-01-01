"""Lightning callbacks for the shared tracker and Rich display."""

from dataclasses import asdict
from typing import Any

import torch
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
        self.seed = config.seed
        self.metadata = {
            "model_config": asdict(config.model),
            "task_config": asdict(config.task),
            "preprocessing": asdict(config.preprocessing),
            "manifest_sha256": manifest_digest,
            "run_id": tracker.run_id,
        }

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # Reproduce stochastic layers (including PLB PatchGAN dropout) after resume.
        torch.manual_seed(self.seed + trainer.current_epoch)

    def on_save_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        checkpoint.update(self.metadata)

    def on_load_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: dict[str, Any]
    ) -> None:
        for key in ("model_config", "task_config", "preprocessing", "manifest_sha256", "run_id"):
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

        with torch.random.fork_rng(
            devices=[pl_module.device] if pl_module.device.type == "cuda" else []
        ):
            if self.evaluation is None:
                self.evaluation = prepare_evaluation(
                    self.config, split="validation", comparisons=self.config.validation
                )

            runner = TranslationRunner(
                model=pl_module.inference_model,
                batch_size=self.config.evaluation.batch_size,
                device=str(pl_module.device),
            )

            # TODO: coś lepszego
            for score in self.evaluation.evaluate(runner).results:
                key = "/".join(
                    ("validation", score.evaluation, score.candidate, score.extractor, score.metric)
                )

                # TODO: wgl gdzie to bedzie zalogowane?
                pl_module.log(key, score.value, logger=False)
