"""Compare image sets on a validation or test split without training a model."""

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import DictConfig

from external.PLB.evaluation.src.plbevaluation.evaluator import EvaluationResult
from src.evaluation.pipeline import load_runner_from_checkpoint, prepare_evaluation_pipeline
from src.evaluation.reporting import log_results, preview_grid
from src.schema import EvaluateConfig, register_configs
from src.tracking.metadata import configure_tracker_group, log_run_metadata
from src.tracking.protocol import ExperimentTracker, RunStatus
from src.utils import configure_runtime_typecheck, log_step, setup_logging
from src.utils.hydra import typed_config, typed_instantiate
from src.utils.seeding import seeded

register_configs()


@hydra.main(config_path="../../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    config = typed_config(cfg, EvaluateConfig)

    system_log_path = setup_logging()
    configure_runtime_typecheck(config.typecheck)
    configure_tracker_group(config.tracker)
    tracker = typed_instantiate[ExperimentTracker](config.tracker)
    status: RunStatus = "failed"
    try:
        with logger.catch(reraise=True), seeded(config.evaluation.seed):
            logger.info("Tracker run ID: {}", tracker.run_id)
            artifacts_dir = Path(HydraConfig.get().runtime.output_dir) / "artifacts"
            run_evaluation(config, tracker=tracker, artifacts_dir=artifacts_dir)
            status = "success"
    except KeyboardInterrupt:
        status = "interrupted"
        raise SystemExit(130) from None
    finally:
        logger.complete()
        tracker.finalize(status, system_log_path=str(system_log_path))


def run_evaluation(
    config: EvaluateConfig, *, tracker: ExperimentTracker, artifacts_dir: Path
) -> list[EvaluationResult]:
    """Compare the selected image sets, save the results and return all scores."""
    logger.info("Evaluating {} on the {} split", config.manifest_name, config.split)
    log_run_metadata(config, tracker=tracker)

    with log_step("Preparing evaluation inputs"):
        runner = load_runner_from_checkpoint(config)
        pipeline = prepare_evaluation_pipeline(
            config,
            split=config.split,
            comparisons=config.comparisons,
            runner=runner,
        )

    with log_step("Computing evaluation metrics"):
        output = pipeline.evaluate()
        for name, samples in output.image_sets.items():
            logger.info("{} contains {} images", name, len(samples.images))

        if config.preview_images_per_set and tracker.run_id is not None:
            rows = list(output.image_sets)
            preview = preview_grid(
                output.image_sets, rows=rows, num_samples=config.preview_images_per_set
            )
            tracker.log_hyperparams({"preview/rows": rows})
            tracker.log_image(preview, name="preview")

    log_results(output.results, tracker=tracker, artifacts_dir=artifacts_dir)
    return output.results


if __name__ == "__main__":
    main()
