"""Train an image translation model and optionally evaluate its best checkpoint."""

from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch import Callback, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from loguru import logger
from omegaconf import DictConfig
from torch import nn

from src.data.unpaired import UnpairedDataModule
from src.evaluation.pipeline import prepare_evaluation
from src.evaluation.reporting import log_results
from src.evaluation.runner import TranslationRunner
from src.schema import TrainConfig, register_configs
from src.tasks import Task
from src.tracking.metadata import configure_tracker_group, log_run_metadata
from src.tracking.protocol import ExperimentTracker, RunStatus
from src.training.callbacks import (
    BatchProgress,
    EpochMetricsLogger,
    OptimizationMetrics,
    PerformanceMetrics,
    TrainingState,
    ValidationMetrics,
)
from src.training.checkpoints import checkpoint_directory, initialize_weights_from_donor
from src.utils import configure_runtime_typecheck, log_step, setup_logging
from src.utils.device import resolve_device
from src.utils.hydra import typed_config, typed_instantiate
from src.utils.progress import progress_session
from src.utils.seeding import derive_seed, seeded

register_configs()


def run_training(config: TrainConfig, *, tracker: ExperimentTracker, output_dir: Path) -> None:
    """Train or resume a task on the splits recorded in the dataset manifest.

    If test comparisons are configured, evaluate the best checkpoint on the
    test split after training.
    """
    seed_everything(config.train.seed, workers=True)

    chkpt_directory = checkpoint_directory(
        config.storage.checkpoints,
        run_id=tracker.run_id,
        hydra_output_dir=output_dir,
        resume_from=config.train.resume_from,
    )
    logger.info("Checkpoint directory {}", chkpt_directory)

    with log_step("Loading PLB splits"):
        data = UnpairedDataModule(config)

    manifest_digest = log_run_metadata(config, tracker=tracker)

    with seeded(derive_seed(config.train.seed, "model")):
        model = typed_instantiate[nn.Module](config.model)

    initialize_weights_from_donor(model, config.initialization)

    with seeded(derive_seed(config.train.seed, "task")):
        task = typed_instantiate[Task](config.task, model=model)

    # TODO: Decide which PLB validation constraints should govern checkpoint selection.
    best_chkpt_callback = ModelCheckpoint(
        dirpath=chkpt_directory,
        filename="best",
        monitor=config.train.monitor,
        mode=config.train.mode,
        enable_version_counter=False,
    )

    latest_chkpt_callback = ModelCheckpoint(
        dirpath=chkpt_directory,
        filename="last",
        every_n_epochs=1,
        enable_version_counter=False,
    )

    with log_step("Training", spinner=False), progress_session() as progress:
        callbacks: list[Callback] = [
            BatchProgress(progress),
            OptimizationMetrics(),
            PerformanceMetrics(),
            EpochMetricsLogger(tracker=tracker, best_checkpoint=best_chkpt_callback),
            TrainingState(config=config, run_id=tracker.run_id, manifest_digest=manifest_digest),
            best_chkpt_callback,
            latest_chkpt_callback,
        ]
        if config.validation or (config.preview.grids and tracker.run_id is not None):
            callbacks.append(ValidationMetrics(config=config, tracker=tracker))

        trainer = Trainer(
            accelerator=config.train.accelerator,
            devices=1,
            max_epochs=config.train.max_epochs,
            precision=config.train.precision,
            deterministic=config.train.deterministic,
            limit_train_batches=config.train.limit_train_batches,
            limit_val_batches=config.train.limit_val_batches,
            fast_dev_run=config.train.fast_dev_run,
            accumulate_grad_batches=config.train.accumulate_grad_batches,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            reload_dataloaders_every_n_epochs=1,  # Refresh sampling and augmentation streams.
            callbacks=callbacks,
        )
        trainable = sum(param.numel() for param in task.parameters() if param.requires_grad)
        logger.info(
            "{} | {} | {} | {:.2f}M trainable parameters",
            type(model).__name__,
            trainer.strategy.root_device,
            config.train.precision,
            trainable / 1e6,
        )
        trainer.fit(task, datamodule=data, ckpt_path=config.train.resume_from)

    if best_chkpt_callback.best_model_path:
        logger.info("Best checkpoint {}", best_chkpt_callback.best_model_path)
        if tracker.run_id is not None:
            tracker.log_artifact(best_chkpt_callback.best_model_path)

    if config.test:
        if not best_chkpt_callback.best_model_path:
            raise RuntimeError("No best checkpoint available for test evaluation")
        with (
            seeded(config.evaluation.seed),
            log_step("Evaluating best checkpoint on the test split"),
        ):
            runner = TranslationRunner.from_checkpoint(
                Path(best_chkpt_callback.best_model_path),
                device=resolve_device(config.evaluation.device),
                batch_size=config.evaluation.batch_size,
            )
            evaluation = prepare_evaluation(
                config, split="test", comparisons=config.test, translator=runner
            )
            results = evaluation.evaluate().results
            log_results(results, tracker=tracker, artifacts_dir=output_dir / "artifacts")


@hydra.main(config_path="../../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    config = typed_config(cfg, TrainConfig)

    log_path = setup_logging()
    configure_runtime_typecheck(config.typecheck)

    # Potentially resume training from `run_id` saved in checkpoint.
    if config.train.resume_from:
        saved_run_id = torch.load(config.train.resume_from, map_location="cpu", weights_only=True)[
            "run_id"
        ]
        if config.tracker.resume_id not in (None, saved_run_id):
            raise ValueError("Tracker resume_id differs from the checkpoint run ID")
        config.tracker.resume_id = saved_run_id

    configure_tracker_group(config.tracker)
    tracker = typed_instantiate[ExperimentTracker](config.tracker)
    status: RunStatus = "failed"
    try:
        run_training(config, tracker=tracker, output_dir=Path(HydraConfig.get().runtime.output_dir))
        status = "success"
    except KeyboardInterrupt:
        status = "interrupted"
        raise SystemExit(130) from None
    finally:
        logger.complete()
        tracker.finalize(status, system_log_path=str(log_path))


if __name__ == "__main__":
    main()
