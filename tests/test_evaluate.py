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
            "experiment:calibration",
            f"tracker:{tracker}",
        ]
    )


def test_calibration(tmp_path: Path) -> None:
    config = evaluate_config(
        "experiment=calibration",
        f"storage.manifests={tmp_path}",
        "device=cpu",
        "batch_size=2",
        "metrics.gaussian_mmd.kernel.bandwidths=[0.25,0.75]",
    )
    assert isinstance(config.extractors["dino"], DinoConfig)
    assert config.split == "validation"
    assert config.manifest_name == f"{config.dataset.name}_v3"

    evaluator = build_evaluator(config)
    gaussian = evaluator.metrics["gaussian_mmd"]
    polynomial = evaluator.metrics["polynomial_mmd"]
    assert isinstance(gaussian, MMD) and isinstance(gaussian.kernel, GaussianKernel)
    assert gaussian.kernel.bandwidths == (0.25, 0.75)
    assert isinstance(polynomial, MMD) and isinstance(polynomial.kernel, PolynomialKernel)

    spec = config.evaluations["realism"]
    config.extractors["dino_140"] = replace(config.extractors["dino"], image_size=140)
    spec.metrics["dino_140"] = ["polynomial_mmd"]
    sets: dict[str, ImageSet] = {}
    for i, name in enumerate([spec.reference, *spec.candidates]):
        ids = tuple(f"{name}-{j}" for j in range(3))
        sets[name] = ImageSet(
            images=torch.full((3, 1, 4, 4), i / 10),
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
        patch("src.scripts.evaluate.build_image_sets", return_value=inputs),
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


@pytest.mark.parametrize(
    "override",
    [
        "split=train",
        "metrics.gaussian_mmd.kernel.degree=3",
        "extractors.dino.image_size=bad",
        "evaluations.realism.type=single",
    ],
)
def test_bad_override(override: str) -> None:
    with pytest.raises(ConfigCompositionException):
        evaluate_config(override)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("batch_size=0", "batch size"),
        ("evaluations.realism.reference=typo", "Unknown image set"),
        ("evaluations.realism.metrics.dino=[unknown]", "Unknown metric"),
        ("+evaluations.realism.metrics.typo=[gaussian_mmd]", "Unknown extractor"),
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


def test_random_uvcgan_matches_plb_in_both_directions() -> None:
    from external.PLB.common.abstract_model import init_weights
    from external.PLB.uvcgan.models.generator.vitunet import ViTUNetGenerator
    from src.evaluation.pipeline import build_translators
    from src.integrations.plb.uvcgan import RandomUVCGAN
    from src.schema.translators import RandomUVCGANConfig

    config = evaluate_config("experiment=uvcgan_random", "batch_size=2", "device=cpu")
    spec = config.translators["uvcgan_random"]
    assert isinstance(spec, RandomUVCGANConfig)
    inputs = torch.linspace(0, 1, 3 * 96 * 96).reshape(3, 1, 96, 96)

    state = torch.get_rng_state()
    translator = build_translators(config)["uvcgan_random"]
    assert isinstance(translator.model, RandomUVCGAN)
    forward = translator.translate(inputs, direction="forward", seed=1)
    reverse = translator.translate(inputs, direction="reverse", seed=2)
    assert torch.equal(torch.get_rng_state(), state)
    assert not torch.equal(forward, reverse)

    # Recreate PLB's two independently initialized networks in the same order.
    options = asdict(spec.generator)
    options.pop("_target_")
    options.pop("_partial_")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(spec.seed)
        for actual in (forward, reverse):
            reference = ViTUNetGenerator(**options).eval()
            init_weights(reference, {"name": "normal", "init_gain": spec.init_gain})
            expected = torch.cat([reference(batch) for batch in inputs.split(2)])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert not actual.requires_grad

    with pytest.raises(ValueError, match="UVCGAN expects"):
        translator.translate(inputs[:, :, :-1], direction="forward", seed=1)


def test_translator_can_also_be_loaded_under_an_alias() -> None:
    config = evaluate_config(
        "experiment=uvcgan_random",
        "+translators@translators.second=uvcgan_random",
        "translators.second.seed=17",
    )
    assert set(config.translators) == {"uvcgan_random", "second"}
    assert config.translators["uvcgan_random"] != config.translators["second"]
