"""Run a configured evaluation on a frozen manifest split."""

import hashlib
from dataclasses import asdict
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import make_grid

from external.PLB.evaluation.src.plbevaluation.evaluator import EvaluationResult
from src.evaluation.image_sets import build_image_sets
from src.evaluation.pipeline import build_evaluator, build_feature_cache, build_translators
from src.evaluation.reporting import log_results
from src.schema import EvaluateConfig, register_configs
from src.tracking.protocol import ExperimentTracker, RunStatus
from src.utils import configure_runtime_typecheck, log_step, setup_logging
from src.utils.hydra import typed_instantiate
from src.utils.metadata import get_git_commit, get_git_dirty

register_configs()


@hydra.main(config_path="../../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_object(cfg)
    if not isinstance(config, EvaluateConfig):
        raise TypeError("Expected EvaluateConfig")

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
    manifest_directory = config.storage.manifests / config.manifest_name

    logger.info("Evaluating {} on the {} split", config.manifest_name, config.split)
    plb = Path("external/PLB")
    params = asdict(config)
    params.pop("tracker")  # Do not log tracking URIs, which may contain credentials.
    params.update(
        {
            "git/commit": get_git_commit(),
            "git/dirty": get_git_dirty(),
            "plb/commit": get_git_commit(plb),
            "plb/dirty": get_git_dirty(plb),
        }
    )
    tracker.log_hyperparams(params)
    evaluator = build_evaluator(config)

    with log_step("Preparing evaluation inputs"):
        inputs = build_image_sets(
            config,
            manifest_directory=manifest_directory,
            split=config.split,
            image_sets=config.image_sets,
            translators=build_translators(config),
        )
        metadata = (manifest_directory / "metadata.json").read_bytes()
        tracker.log_hyperparams({"manifest/sha256": hashlib.sha256(metadata).hexdigest()})
        for name, samples in inputs.image_sets.items():
            logger.info("{} contains {} images", name, len(samples.images))

        if config.preview_images_per_set and tracker.run_id is not None:
            columns = min(
                config.preview_images_per_set, *(len(s.images) for s in inputs.image_sets.values())
            )
            images = [
                image
                for samples in inputs.image_sets.values()
                for image in samples.images[:columns]
            ]
            preview = make_grid(images, nrow=columns)
            tracker.log_hyperparams({"preview/rows": list(inputs.image_sets)})
            tracker.log_image(to_pil_image(preview), name="preview")

    with log_step("Loading feature extractors"):
        cache = build_feature_cache(config, inputs.image_sets)

    with log_step("Extracting features and computing metrics"), cache.evaluation() as features:
        results = evaluator.evaluate(features)

    log_results(results, tracker=tracker, artifacts_dir=artifacts_dir)
    return results


if __name__ == "__main__":
    main()
