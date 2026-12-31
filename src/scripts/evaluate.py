"""Run a configured evaluation on a frozen manifest split."""

from dataclasses import asdict
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import DictConfig
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from external.PLB.evaluation.src.plbevaluation.evaluator import EvaluationResult
from src.evaluation.pipeline import load_checkpoint_runner, prepare_evaluation
from src.evaluation.reporting import log_results
from src.schema import EvaluateConfig, register_configs
from src.tracking.protocol import ExperimentTracker, RunStatus
from src.utils import configure_runtime_typecheck, log_step, setup_logging
from src.utils.files import file_sha256
from src.utils.hydra import typed_config, typed_instantiate
from src.utils.metadata import get_git_commit, get_git_dirty

register_configs()


@hydra.main(config_path="../../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    config = typed_config(cfg, EvaluateConfig)

    system_log_path = setup_logging()
    configure_runtime_typecheck(config.typecheck)
    tracker = typed_instantiate[ExperimentTracker](config.tracker)
    status: RunStatus = "failed"
    try:
        with logger.catch(reraise=True):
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
    """Run the experiment and publish its result table and comparison plots."""
    manifest_directory = config.manifest_directory

    logger.info("Evaluating {} on the {} split", config.manifest_name, config.split)
    plb = Path("external/PLB")
    params = asdict(config)
    params.update(
        {
            "git/commit": get_git_commit(),
            "git/dirty": get_git_dirty(),
            "plb/commit": get_git_commit(plb),
            "plb/dirty": get_git_dirty(plb),
        }
    )
    tracker.log_hyperparams(params)

    with log_step("Preparing evaluation inputs"):
        translator = load_checkpoint_runner(config)
        evaluation = prepare_evaluation(
            config,
            split=config.split,
            comparisons=config.comparisons,
            translator=translator,
        )
        metadata_path = manifest_directory / "metadata.json"
        tracker.log_hyperparams({"manifest/sha256": file_sha256(metadata_path)})

    with log_step("Computing evaluation metrics"):
        output = evaluation.evaluate()
        for name, samples in output.image_sets.items():
            logger.info("{} contains {} images", name, len(samples.images))

        if config.preview_images_per_set and tracker.run_id is not None:
            columns = min(
                config.preview_images_per_set, *(len(s.images) for s in output.image_sets.values())
            )
            images = [
                image
                for samples in output.image_sets.values()
                for image in samples.images[:columns]
            ]
            preview = make_grid(images, nrow=columns)
            tracker.log_hyperparams({"preview/rows": list(output.image_sets)})
            tracker.log_image(to_pil_image(preview), name="preview")

    log_results(output.results, tracker=tracker, artifacts_dir=artifacts_dir)
    return output.results


if __name__ == "__main__":
    main()
