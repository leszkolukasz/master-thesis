"""Fit a configured Lightning task on the frozen training and validation splits."""

from dataclasses import asdict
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
from src.tracking.protocol import ExperimentTracker, RunStatus
from src.training.callbacks import BatchProgress, TrainingRun, ValidationMetrics
from src.training.checkpoints import checkpoint_directory, initialize_weights
from src.utils import configure_runtime_typecheck, log_step, setup_logging
from src.utils.device import resolve_device
from src.utils.files import file_sha256
from src.utils.hydra import typed_config, typed_instantiate
from src.utils.progress import progress_session

register_configs()


def run_training(config: TrainConfig, *, tracker: ExperimentTracker, output_dir: Path) -> None:
    """Fit a single-device task and keep the latest and best validation checkpoints."""
    seed_everything(config.seed, workers=True)

    train_config = config.train
    chkpt_directory = checkpoint_directory(
        config.storage.checkpoints,
        run_id=tracker.run_id,
        output_dir=output_dir,
        resume_from=train_config.resume_from,
    )
    logger.info("Checkpoint directory {}", chkpt_directory)

    with log_step("Loading PLB splits"):
        data = UnpairedDataModule(config)
        manifest = config.manifest_directory / "metadata.json"
        digest = file_sha256(manifest)

    params = asdict(config)
    tracker.log_hyperparams({**params, "manifest/sha256": digest})

    model = typed_instantiate[nn.Module](config.model)
    initialize_weights(model, config.initialization)
    task = typed_instantiate[Task](config.task, model=model)

    best = ModelCheckpoint(
        dirpath=chkpt_directory,
        filename="best",
        monitor=train_config.monitor,
        mode="min",
        enable_version_counter=False,
    )

    latest = ModelCheckpoint(
        dirpath=chkpt_directory,
        filename="last",
        every_n_epochs=1,
        enable_version_counter=False,
    )

    with log_step("Training", spinner=False), progress_session() as progress:
        callbacks: list[Callback] = [
            BatchProgress(progress),
            TrainingRun(config=config, tracker=tracker, manifest_digest=digest),
            best,
            latest,
        ]
        if config.validation:
            callbacks.append(ValidationMetrics(config))

        trainer = Trainer(
            accelerator=train_config.accelerator,
            devices=1,
            max_epochs=train_config.max_epochs,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=True,
            num_sanity_val_steps=0,
            reload_dataloaders_every_n_epochs=1,
            callbacks=callbacks,
        )
        trainer.fit(task, datamodule=data, ckpt_path=train_config.resume_from)

    if best.best_model_path:
        logger.info("Best checkpoint {}", best.best_model_path)
        if tracker.run_id is not None:
            tracker.log_artifact(best.best_model_path)

    if config.test:
        if not best.best_model_path:
            raise RuntimeError("No best checkpoint available for test evaluation")
        with log_step("Evaluating best checkpoint on the test split"):
            evaluation = prepare_evaluation(config, split="test", comparisons=config.test)
            runner = TranslationRunner.from_checkpoint(
                Path(best.best_model_path),
                device=resolve_device(config.evaluation.device),
                batch_size=config.evaluation.batch_size,
            )
            results = evaluation.evaluate(runner).results
            log_results(results, tracker=tracker, artifacts_dir=output_dir / "artifacts")


@hydra.main(config_path="../../configs", config_name="train")
def main(cfg: DictConfig) -> None:
    config = typed_config(cfg, TrainConfig)

    log_path = setup_logging()
    configure_runtime_typecheck(config.typecheck)
    if config.train.resume_from:
        saved_run_id = torch.load(config.train.resume_from, map_location="cpu", weights_only=True)[
            "run_id"
        ]
        if config.tracker.resume_id not in (None, saved_run_id):
            raise ValueError("Tracker resume_id differs from the checkpoint run ID")
        config.tracker.resume_id = saved_run_id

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
