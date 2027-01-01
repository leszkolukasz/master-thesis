import csv
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf, open_dict

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from external.PLB.evaluation.src.plbevaluation.metrics import MMD, GaussianKernel, PolynomialKernel
from src.evaluation.image_sets import EvaluationInputs
from src.evaluation.pipeline import build_evaluator
from src.schema import EvaluateConfig, register_configs
from src.schema.evaluation import DinoConfig
from src.scripts.evaluate import run_evaluation
from src.tracking.protocol import ExperimentTracker
from src.utils.hydra import typed_instantiate


def evaluate_config(*overrides: str) -> EvaluateConfig:
    register_configs()
    root = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(root)):
        cfg = compose(config_name="evaluate", overrides=list(overrides), return_hydra_config=True)
        with patch.object(HydraConfig.instance(), "cfg", None):
            HydraConfig.instance().set_config(cfg)
            with open_dict(cfg):
                del cfg.hydra
            config = OmegaConf.to_object(cfg)
    assert isinstance(config, EvaluateConfig)
    return config


@pytest.mark.parametrize("tracker", ["mlflow", "wandb"])
def test_tracker_inherits_evaluation_tags(tracker: str) -> None:
    config = evaluate_config(f"tracker={tracker}")
    assert (
        config.tracker.tags
        == config.tags
        == [
            "dataset:plb_dev",
            f"tracker:{tracker}",
        ]
    )


def test_calibration(tmp_path: Path) -> None:
    config = evaluate_config(
        f"storage.manifests={tmp_path}",
        "evaluation.device=cpu",
        "evaluation.batch_size=2",
        "evaluation.metrics.gaussian_mmd.kernel.bandwidths=[0.25,0.75]",
    )
    assert isinstance(config.evaluation.extractors["dino"], DinoConfig)
    assert config.split == "validation"
    assert config.manifest_name == f"{config.dataset.name}_v4"

    evaluator = build_evaluator(config.evaluation, config.comparisons)
    gaussian = evaluator.metrics["gaussian_mmd"]
    polynomial = evaluator.metrics["polynomial_mmd"]
    assert isinstance(gaussian, MMD) and isinstance(gaussian.kernel, GaussianKernel)
    assert gaussian.kernel.bandwidths == (0.25, 0.75)
    assert isinstance(polynomial, MMD) and isinstance(polynomial.kernel, PolynomialKernel)

    spec = config.comparisons["realism"]
    config.evaluation.extractors["dino_140"] = replace(
        config.evaluation.extractors["dino"], image_size=140
    )
    spec.metrics["dino_140"] = ["polynomial_mmd"]
    sets: dict[str, ImageSet] = {}
    for i, name in enumerate(config.evaluation.image_sets.sampled):
        ids = tuple(f"{name}-{j}" for j in range(3))
        sets[name] = ImageSet(
            images=torch.full((3, 1, 96, 96), i / 10),
            sample_ids=ids,
            source_ids=ids,
            group_ids=ids,
        )

    manifest = tmp_path / config.manifest_name
    manifest.mkdir()
    (manifest / "metadata.json").write_text("{}")
    tracker = Mock(spec=ExperimentTracker)
    inputs = EvaluationInputs(image_sets=sets, parameters_by_source={})
    with (
        patch("src.evaluation.pipeline.sample_image_sets", return_value=inputs),
        patch(
            "timm.create_model",
            return_value=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()),
        ) as load,
    ):
        scores = run_evaluation(config, tracker=tracker, artifacts_dir=tmp_path)
        assert load.call_count == 2
        load.assert_any_call(
            "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224
        )

    assert len(scores) == 15
    tracker.log_metrics.assert_not_called()
    results_path = tmp_path / "results.csv"
    tracker.log_artifact.assert_called_once_with(str(results_path))
    with results_path.open() as file:
        rows = list(csv.DictReader(file))
    assert [dict(row, value=float(row["value"])) for row in rows] == [
        asdict(score) for score in scores
    ]
    assert [call.kwargs["name"] for call in tracker.log_image.call_args_list] == [
        "preview",
        "comparison_01",
        "comparison_02",
    ]
    assert not list(tmp_path.glob("*.json"))
    assert {score.candidate for score in scores} == set(spec.candidates)


def test_run_metadata_logs_shared_provenance(tmp_path: Path) -> None:
    from src.tracking.metadata import log_run_metadata
    from src.utils.files import file_sha256

    config = evaluate_config(f"storage.manifests={tmp_path}")
    manifest = tmp_path / config.manifest_name
    manifest.mkdir()
    (manifest / "metadata.json").write_text("{}")
    tracker = Mock(spec=ExperimentTracker)

    digest = log_run_metadata(config, tracker=tracker)

    assert digest == file_sha256(manifest / "metadata.json")
    params = tracker.log_hyperparams.call_args.args[0]
    assert {key: params[key] for key in asdict(config)} == asdict(config)
    assert params["manifest/sha256"] == digest
    assert {"git/commit", "git/dirty", "plb/commit", "plb/dirty"} <= params.keys()


@pytest.mark.parametrize(
    "override",
    [
        "split=train",
        "evaluation.metrics.gaussian_mmd.kernel.degree=3",
        "evaluation.extractors.dino.image_size=bad",
        "comparisons.realism.type=single",
    ],
)
def test_bad_override(override: str) -> None:
    with pytest.raises(ConfigCompositionException):
        evaluate_config(override)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("evaluation.batch_size=0", "batch size"),
        ("+comparisons.realism.metrics.cem=[gaussian_mmd]", "checkpoint_path"),
        ("comparisons.realism.reference=typo", "Unknown image set"),
        ("comparisons.realism.metrics.dino=[unknown]", "Unknown metric"),
        ("+comparisons.realism.metrics.typo=[gaussian_mmd]", "Unknown extractor"),
    ],
)
def test_invalid_experiment(override: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_config(override)


def test_disable_tracker() -> None:
    config = evaluate_config("tracker=none")
    tracker = typed_instantiate[ExperimentTracker](config.tracker)
    assert tracker.run_id is None


def test_wandb_records_evaluation_images() -> None:
    from PIL import Image

    config = evaluate_config(
        "tracker=wandb",
        "tracker.mode=offline",
        "tracker.group=pilot",
        "tracker.group_description=calibration",
    )

    with patch("wandb.init") as start_run:
        tracker = typed_instantiate[ExperimentTracker](config.tracker)
        run = start_run.return_value

        assert start_run.call_args.kwargs["project"] == "master-thesis"
        assert start_run.call_args.kwargs["group"] == "pilot"
        assert start_run.call_args.kwargs["notes"] == "calibration"
        assert start_run.call_args.kwargs["mode"] == "offline"

        tracker.log_image(Image.new("L", (4, 4)), name="preview")
        tracker.finalize("success")

        run.log.assert_called_once()
        assert "preview" in run.log.call_args.args[0]
        run.finish.assert_called_once_with(exit_code=0)


@pytest.mark.parametrize(
    ("candidates", "backgrounds", "translates"),
    [
        (None, False, False),
        ("[real,synthetic,synthetic_background]", True, False),
        ("[real,synthetic,generated]", False, True),
    ],
)
def test_standalone_inputs(candidates: str | None, backgrounds: bool, translates: bool) -> None:
    overrides = [] if candidates is None else [f"comparisons.realism.candidates={candidates}"]
    if translates:
        overrides.append("checkpoint.run_id=run-1")
    config = evaluate_config(*overrides)
    assert ("backgrounds" in config.evaluation.image_sets.sampled) is backgrounds
    assert config.evaluation.image_sets.uses_translation is translates
    if backgrounds:
        assert "synthetic_background" in config.evaluation.image_sets.derived
        assert "synthetic" in config.evaluation.image_sets.sampled


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["checkpoint.path=a.ckpt", "checkpoint.run_id=b"],
    ],
)
def test_checkpoint_translation_requires_one_source(overrides: list[str]) -> None:
    with pytest.raises(ValueError, match="checkpoint.path or checkpoint.run_id"):
        evaluate_config(
            "comparisons.realism.candidates=[real,synthetic,generated]",
            *overrides,
        )


def test_common_sample_budget_allows_individual_overrides() -> None:
    config = evaluate_config(
        "comparisons.realism.candidates=[real,synthetic,synthetic_background]",
        "evaluation.num_samples=8",
        "evaluation.image_sets.sampled.synthetic.num_samples=16",
    )
    sampled = config.evaluation.image_sets.sampled
    assert sampled["real"].num_samples == sampled["real_reference"].num_samples == 8
    assert sampled["synthetic"].num_samples == sampled["backgrounds"].num_samples == 16


def test_tracker_preview_steps() -> None:
    from PIL import Image

    image = Image.new("L", (4, 4))
    with patch("wandb.init") as start_run:
        tracker = typed_instantiate[ExperimentTracker](evaluate_config("tracker=wandb").tracker)
        tracker.log_image(image, name="preview/forward", step=4)
        tracker.log_metrics({"monitor": 0.4}, step=4)
        assert [call.kwargs for call in start_run.return_value.log.call_args_list] == [
            {"step": 4, "commit": False},
            {"step": 4, "commit": True},
        ]

    with (
        patch("mlflow.log_image") as log_image,
        patch("mlflow.set_tracking_uri"),
        patch("mlflow.set_experiment"),
        patch("mlflow.start_run"),
    ):
        tracker = typed_instantiate[ExperimentTracker](evaluate_config("tracker=mlflow").tracker)
        tracker.log_image(image, name="preview/forward", step=4)
        log_image.assert_called_once_with(image, key="preview/forward", step=4)
