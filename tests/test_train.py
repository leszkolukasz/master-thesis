"""Offline UVCGAN training, resumption and inference on a tiny PLB manifest."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from src.evaluation.image_sets import ImageSetPlan
from src.evaluation.pipeline import (
    load_runner_from_checkpoint,
    prepare_evaluation_pipeline,
    prepare_image_provider,
)
from src.evaluation.runner import TranslationRunner
from src.nn.uvcgan import UVCGAN
from src.schema import TrainConfig, register_configs
from src.schema.image_sets import DerivedImageSetConfig
from src.schema.training import InitializationConfig, UVCGANTrainTaskConfig
from src.scripts.train import run_training
from src.tracking.null_tracker import NullTracker
from src.tracking.protocol import ExperimentTracker
from src.training.checkpoints import checkpoint_directory, initialize_weights_from_donor, load_model
from src.utils.hydra import typed_instantiate
from src.utils.seeding import derive_seed, seeded
from tests.data.test_manifests import make_manifest_config, prepare
from tests.test_evaluate import evaluate_config


def train_config(*overrides: str) -> TrainConfig:
    register_configs()
    root = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(root)):
        cfg = compose(
            config_name="train",
            overrides=[
                "tracker=none",
                "tags=[]",
                "train.accelerator=cpu",
                "train.max_epochs=1",
                "train.limit_train_batches=1",
                "train.limit_val_batches=1",
                "train.batch_size=2",
                "task.discriminator_features=4",
                *overrides,
            ],
        )
        config = OmegaConf.to_object(cfg)
    assert isinstance(config, TrainConfig)
    return config


def test_task_selects_overridable_model() -> None:
    from src.schema.models import UVCGANConfig

    config = train_config(
        "task=uvcgan_train",
        "model=uvcgan",
        "train.batch_size=4",
        "evaluation.num_samples=8",
        "manifest_name=pilot",
    )
    assert isinstance(config.model, UVCGANConfig)
    assert config.manifest_directory == config.storage.manifests / "pilot"
    assert config.train.batch_size == 4
    assert {spec.num_samples for spec in config.evaluation.image_sets.sampled.values()} == {8}


def test_trainer_options_from_config() -> None:
    config = train_config(
        "train.mode=max",
        "train.precision=16-mixed",
        "train.deterministic=warn",
        "train.limit_train_batches=2",
        "train.limit_val_batches=0.5",
        "train.fast_dev_run=3",
        "train.accumulate_grad_batches=2",
    )
    assert config.train.mode == "max"
    assert config.train.precision == "16-mixed"
    assert config.train.deterministic == "warn"
    assert config.train.limit_train_batches == 2
    assert config.train.limit_val_batches == 0.5
    assert config.train.fast_dev_run == 3
    assert config.train.accumulate_grad_batches == 2


@pytest.mark.parametrize(
    "override",
    [
        "train.limit_train_batches=1.5",
        "train.limit_val_batches=-1",
        "train.fast_dev_run=0",
        "train.accumulate_grad_batches=0",
    ],
)
def test_invalid_trainer_options(override: str) -> None:
    with pytest.raises(ValueError):
        train_config(override)


def test_uvcgan_matches_plb_in_both_directions() -> None:
    from external.PLB.common.abstract_model import init_weights
    from external.PLB.uvcgan.models.generator.vitunet import ViTUNetGenerator
    from src.schema.models import UVCGANConfig

    spec = train_config().model
    assert isinstance(spec, UVCGANConfig)
    inputs = torch.linspace(0, 1, 3 * 96 * 96).reshape(3, 1, 96, 96)

    state = torch.get_rng_state()
    model_seed = derive_seed(train_config().train.seed, "model_initialization")
    with seeded(model_seed):
        runner = TranslationRunner(
            model=typed_instantiate[UVCGAN](spec), batch_size=2, device="cpu"
        )
    forward = runner.translate(inputs, direction="forward", seed=1)
    reverse = runner.translate(inputs, direction="reverse", seed=2)
    assert torch.equal(torch.get_rng_state(), state)
    assert not torch.equal(forward, reverse)

    # Recreate PLB's two independently initialized networks in the same order.
    options = asdict(spec.generator)
    options.pop("_target_")
    options.pop("_partial_")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(model_seed)
        for actual in (forward, reverse):
            reference = ViTUNetGenerator(**options).eval()
            init_weights(reference, {"name": "normal", "init_gain": spec.init_gain})
            expected = torch.cat([reference(batch) for batch in inputs.split(2)])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert not actual.requires_grad

    with pytest.raises(ValueError, match="UVCGAN expects"):
        runner.translate(inputs[:, :, :-1], direction="forward", seed=1)


def test_resume_excludes_initialization() -> None:
    config = train_config(
        "+initialization@initialization.synthetic_to_tem=module",
        "initialization.synthetic_to_tem.checkpoint=source.ckpt",
    )
    source = config.initialization["synthetic_to_tem"]
    assert isinstance(source, InitializationConfig)
    with pytest.raises(ValueError, match="initialization"):
        replace(config, train=replace(config.train, resume_from=source.checkpoint))


def training_fixture(tmp_path: Path) -> TrainConfig:
    manifest_config = make_manifest_config(tmp_path)
    directory = tmp_path / manifest_config.dataset.experimental_images
    directory.mkdir()
    for i in range(40):
        Image.new("L", (200, 200), i * 5).save(directory / f"{i}.jpg")

    metadata = dict(
        n_files=1,
        n_images_per_file=10,
        image_size_px=128,
        nm_per_pixel=2,
        params_list=["l", "k", "h", "slice_position", "channel_vol_prop", "uc_scale_ab"],
    )
    rng = np.random.default_rng(42)

    for source in manifest_config.synthetic_directories.values():
        folder = tmp_path / source
        (folder / "metadata.json").write_text(json.dumps(metadata))
        np.save(folder / "images_0.npy", rng.integers(0, 256, (10, 128, 128), dtype=np.uint8))
        np.save(folder / "params_0.npy", np.zeros((10, 6), dtype=np.float32))

    manifest = prepare(manifest_config)
    config = replace(
        train_config(),
        manifest_name=manifest.name,
        dataset=manifest_config.dataset,
        storage=manifest_config.storage,
    )
    config.preview.num_samples = 2
    config.storage.checkpoints = tmp_path / "weights"
    return config


def test_training_roundtrip(tmp_path: Path) -> None:
    config = replace(training_fixture(tmp_path), validation={}, test={})
    tracker = Mock(spec=ExperimentTracker, run_id="run-1")
    with patch("timm.create_model") as load_encoder:
        run_training(config, tracker=tracker, output_dir=tmp_path)

    # Previews can run without any validation comparisons or feature extractors.
    load_encoder.assert_not_called()
    assert [call.kwargs["name"] for call in tracker.log_image.call_args_list] == [
        f"preview/{name}" for name in config.preview.grids
    ]

    metrics = tracker.log_metrics.call_args.args[0]
    assert all(np.isfinite(value) for value in metrics.values())
    assert {"train/loss/generator", "train/loss/discriminator", "val/loss/cycle"} <= metrics.keys()

    assert metrics["monitor/current"] == metrics["monitor/best"] == metrics["val/loss/cycle"]
    assert metrics["train/loss/discriminator"] == pytest.approx(
        metrics["train/loss/discriminator_real"] + metrics["train/loss/discriminator_fake"]
    )
    assert isinstance(config.task, UVCGANTrainTaskConfig)
    assert metrics["train/loss/generator"] == pytest.approx(
        metrics["train/loss/adversarial"]
        + config.task.cycle_weight * metrics["train/loss/cycle"]
        + config.task.identity_weight * metrics["train/loss/identity"]
    )
    for name in ("generator", "discriminator"):
        assert metrics[f"optim/grad_norm/{name}"] > 0
    assert metrics["optim/lr/generator"] == pytest.approx(config.task.generator_optimizer.lr)
    assert metrics["optim/lr/discriminator"] == pytest.approx(
        config.task.discriminator_optimizer.lr
    )
    assert 0 <= metrics["perf/io_bound_ratio"] <= 1
    for phase in ("train", "val"):
        seconds = metrics[f"perf/{phase}_data_s"] + metrics[f"perf/{phase}_step_s"]
        assert metrics[f"perf/{phase}_samples_per_s"] * seconds == pytest.approx(2)
    assert "perf/max_vram_mb" not in metrics

    directory = config.storage.checkpoints / "run-1"
    best = directory / "best.ckpt"
    last = directory / "last.ckpt"
    tracker.log_artifact.assert_called_once_with(str(best))
    assert not (tmp_path / "checkpoints").exists()
    assert load_model(best).training
    runner = TranslationRunner.from_checkpoint(best, device="cpu", batch_size=2)
    assert not runner.model.training
    original = typed_instantiate[UVCGAN](config.model)
    assert isinstance(runner.model, UVCGAN)
    for name in ("synthetic_to_tem", "tem_to_synthetic"):
        initial = original.get_submodule(name)
        trained = runner.model.get_submodule(name)
        assert any(
            not torch.equal(a, b)
            for a, b in zip(initial.parameters(), trained.parameters(), strict=True)
        )

    evaluation = evaluate_config(
        "comparisons.realism.candidates=[real,synthetic,generated]",
        f"checkpoint.path={best}",
        "evaluation.device=cpu",
    )
    by_path = load_runner_from_checkpoint(evaluation)
    assert by_path is not None
    by_run = evaluate_config(
        "comparisons.realism.candidates=[real,synthetic,generated]",
        f"storage.checkpoints={config.storage.checkpoints}",
        "checkpoint.run_id=run-1",
        "evaluation.device=cpu",
    )
    reloaded = load_runner_from_checkpoint(by_run)
    assert reloaded is not None
    torch.testing.assert_close(by_path.model.state_dict(), reloaded.model.state_dict())
    images = torch.linspace(0, 1, 2 * 96 * 96).reshape(2, 1, 96, 96)
    for direction in runner.directions:
        expected = runner.translate(images, direction=direction, seed=1)
        torch.testing.assert_close(
            reloaded.translate(images, direction=direction, seed=1), expected
        )

    initialize_weights_from_donor(
        original,
        {
            "synthetic_to_tem": InitializationConfig(
                checkpoint=best, source_module="tem_to_synthetic"
            )
        },
    )
    torch.testing.assert_close(
        original.synthetic_to_tem.state_dict(), runner.model.tem_to_synthetic.state_dict()
    )

    config.train.resume_from = last
    config.train.max_epochs = 2
    run_training(config, tracker=tracker, output_dir=tmp_path / "resumed")
    checkpoint = torch.load(last, map_location="cpu", weights_only=True)
    assert [call.kwargs["step"] for call in tracker.log_metrics.call_args_list] == [0, 1]
    resumed = tracker.log_metrics.call_args.args[0]
    assert resumed["monitor/best"] == min(metrics["monitor/current"], resumed["monitor/current"])
    assert resumed["perf/train_total_s"] == pytest.approx(
        metrics["perf/epoch_s"] + resumed["perf/epoch_s"]
    )
    assert len(checkpoint["optimizer_states"]) == 2
    for optimizer in checkpoint["optimizer_states"]:
        assert next(iter(optimizer["state"].values()))["step"] == 2

    # Resuming at the epoch boundary must use the same second draw and optimizer state.
    config.train.resume_from = None
    uninterrupted = tmp_path / "uninterrupted"
    run_training(config, tracker=NullTracker(run_name="local", tags=[]), output_dir=uninterrupted)
    reference = torch.load(
        uninterrupted / "checkpoints/last.ckpt", map_location="cpu", weights_only=True
    )
    for key in ("state_dict", "optimizer_states"):
        torch.testing.assert_close(checkpoint[key], reference[key], atol=0, rtol=0)


def test_checkpoint_ownership(tmp_path: Path) -> None:
    root = tmp_path / "weights"
    last = root / "first" / "last.ckpt"
    last.parent.mkdir(parents=True)
    last.touch()

    with pytest.raises(FileExistsError):
        checkpoint_directory(root, run_id="first", hydra_output_dir=tmp_path, resume_from=None)
    with pytest.raises(ValueError, match="second"):
        checkpoint_directory(root, run_id="second", hydra_output_dir=tmp_path, resume_from=last)
    assert (
        checkpoint_directory(root, run_id=None, hydra_output_dir=tmp_path, resume_from=last)
        == last.parent
    )


def test_missing_test_source_fails_before_fit(tmp_path: Path) -> None:
    config = training_fixture(tmp_path)
    path = config.storage.manifests / config.manifest_name / "metadata.json"
    metadata = json.loads(path.read_bytes())
    del metadata["synthetic"]["test"]
    path.write_text(json.dumps(metadata))

    tracker = Mock(spec=ExperimentTracker, run_id=None)
    with pytest.raises(ValueError, match="synthetic"):
        run_training(config, tracker=tracker, output_dir=tmp_path)
    assert not (tmp_path / "checkpoints").exists()


def test_training_evaluates_live_model_and_best_checkpoint(tmp_path: Path) -> None:
    config = training_fixture(tmp_path)
    config.evaluation.device = "cpu"
    config.train.max_epochs = 2
    config.validation["fidelity/polynomial"] = replace(
        config.validation["dino_mmd"], metric="polynomial_mmd"
    )
    config.train.monitor = "val/dino_mmd"
    config.train.mode = "max"  # Exercise the opposite direction from the default loss monitor.
    for sample in config.evaluation.image_sets.sampled.values():
        sample.num_samples = 2

    tracker = Mock(spec=ExperimentTracker, run_id=None)
    validation_encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())
    test_encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())
    with (
        patch("timm.create_model", side_effect=[validation_encoder, test_encoder]) as encoder,
        patch.object(ImageSetPlan, "build", wraps=ImageSetPlan.build) as build_plan,
        patch.object(validation_encoder, "forward", wraps=validation_encoder.forward) as encode,
        patch.object(
            TranslationRunner, "from_checkpoint", wraps=TranslationRunner.from_checkpoint
        ) as load,
    ):
        run_training(config, tracker=tracker, output_dir=tmp_path)

    params = tracker.log_hyperparams.call_args_list[0].args[0]
    assert {key: params[key] for key in asdict(config)} == asdict(config)
    assert {"manifest/sha256", "git/commit", "git/dirty", "plb/commit", "plb/dirty"} <= (
        params.keys()
    )
    assert build_plan.call_count == 2  # Once for validation and once for test.
    assert encoder.call_count == 2
    # One fixed reference batch and one fresh generated batch per epoch.
    assert encode.call_count == 1 + config.train.max_epochs
    assert load.call_count == 1
    assert load.call_args.args[0] == tmp_path / "checkpoints/best.ckpt"
    assert len(tracker.log_metrics.call_args_list) == 2
    assert all(call.args[0]["perf/val_metric_s"] > 0 for call in tracker.log_metrics.call_args_list)
    for call in tracker.log_metrics.call_args_list:
        assert {"val/dino_mmd", "val/fidelity/polynomial", "val/loss/cycle"} <= call.args[0].keys()
    scores = [call.args[0][config.train.monitor] for call in tracker.log_metrics.call_args_list]
    best = torch.load(tmp_path / "checkpoints/best.ckpt", map_location="cpu", weights_only=True)
    assert best["epoch"] == scores.index(max(scores))
    assert tracker.log_metrics.call_args.args[0]["monitor/best"] == max(scores)
    assert len((tmp_path / "artifacts/results.csv").read_text().splitlines()) == 7


def test_epoch_without_validation(tmp_path: Path) -> None:
    config = replace(training_fixture(tmp_path), validation={}, test={})
    config.train.limit_val_batches = 0
    config.train.monitor = "train/loss/generator"
    tracker = Mock(spec=ExperimentTracker, run_id=None)

    run_training(config, tracker=tracker, output_dir=tmp_path)

    metrics = tracker.log_metrics.call_args.args[0]
    assert metrics["perf/train_samples_per_s"] > 0
    assert not any(key.startswith(("perf/val_", "val/")) for key in metrics)


def test_validation_config() -> None:
    config = train_config("validation.dino_mmd.metric=polynomial_mmd", "train.monitor=val/dino_mmd")
    comparison = config.validation_comparisons["dino_mmd"]
    assert comparison.candidates == ["generated"]
    assert comparison.metrics == {"dino": ["polynomial_mmd"]}
    assert config.test["realism"].metrics == {"dino": ["gaussian_mmd", "polynomial_mmd"]}

    with pytest.raises(ValueError, match="Unknown metric"):
        train_config("validation.dino_mmd.metric=unknown")
    with pytest.raises(ValueError, match="val/loss"):
        replace(config, validation={"loss/cycle": config.validation["dino_mmd"]})


def test_preview_schedule_and_shared_translations(tmp_path: Path) -> None:
    config = training_fixture(tmp_path)
    config.train.max_epochs = 4
    config.preview.every_n_epochs = 3
    config.preview.num_samples = 1
    config.test = {}
    config.evaluation.device = "cpu"
    for sample in config.evaluation.image_sets.sampled.values():
        sample.num_samples = 2

    tracker = Mock(spec=ExperimentTracker, run_id="previews")
    encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())
    with (
        patch("timm.create_model", return_value=encoder),
        patch.object(
            TranslationRunner, "translate", autospec=True, side_effect=TranslationRunner.translate
        ) as translate,
    ):
        run_training(config, tracker=tracker, output_dir=tmp_path)

    logged = tracker.log_image.call_args_list
    assert [call.kwargs for call in logged] == [
        {"name": f"preview/{direction}", "step": step}
        for step in (0, 2, 3)
        for direction in ("forward", "reverse")
    ]
    # Each epoch translates two samples for MMD. Only the three missing rows need a preview pass.
    assert [len(call.args[1]) for call in translate.call_args_list] == [
        2,
        1,
        1,
        1,
        2,
        2,
        1,
        1,
        1,
        2,
        1,
        1,
        1,
    ]
    first, last = (np.asarray(logged[index].args[0]) for index in (0, -2))
    # The header and row labels sit outside the original 96 px crops.
    assert (first[:30, -100:] < 255).any()
    for y in (30, 130, 230):
        assert (first[y : y + 96, :-100] < 255).any()
    np.testing.assert_array_equal(first[30:126, -100:-4], last[30:126, -100:-4])


def test_invalid_preview_config() -> None:
    with pytest.raises(ValueError, match="Unknown image set"):
        train_config("preview.grids.forward=[missing]")
    with pytest.raises(ValueError, match="positive"):
        train_config("preview.every_n_epochs=0")


def test_validation_only_loads_requested_samples(tmp_path: Path) -> None:
    config = training_fixture(tmp_path)
    config.evaluation.device = "cpu"
    sampled = config.evaluation.image_sets.sampled
    sampled["synthetic"].num_samples = 2
    sampled["real_reference"].num_samples = 2
    # The full unused sets would exceed the available validation data.
    sampled["backgrounds"].replacement = False
    runner = Mock(spec=TranslationRunner, directions={"forward", "reverse"})
    metrics_only = prepare_image_provider(
        config, split="validation", comparisons=config.validation_comparisons, runner=runner
    )
    with_preview = prepare_image_provider(
        config,
        split="validation",
        comparisons=config.validation_comparisons,
        runner=runner,
        preview=config.preview,
    )

    fixed = metrics_only.fixed_sets
    preview = with_preview.fixed_sets
    assert set(fixed) == {"synthetic", "real_reference"}
    assert set(preview) == {"synthetic", "real_reference", "real"}
    assert len(preview["real"].images) == config.preview.num_samples
    assert set(preview["real"].group_ids).isdisjoint(preview["real_reference"].group_ids)
    for name in fixed:
        assert fixed[name].sample_ids == preview[name].sample_ids


def test_cache_follows_translation_dependencies(tmp_path: Path) -> None:
    config = training_fixture(tmp_path)
    config.evaluation.device = "cpu"
    graph = config.evaluation.image_sets
    graph.sampled["synthetic"].num_samples = 2
    graph.sampled["real_reference"].num_samples = 2
    graph.derived["noisy"] = DerivedImageSetConfig(
        source="real_reference", transforms=[{"type": "gaussian_noise", "sigma": 0.1}]
    )
    graph.derived["product"] = DerivedImageSetConfig(
        source="noisy", transforms=[{"type": "multiply", "other": "generated"}]
    )
    graph.derived["blurred"] = DerivedImageSetConfig(
        source="product", transforms=[{"type": "gaussian_blur", "sigma_px": 1.0}]
    )
    comparison = replace(config.test["realism"], reference="noisy", candidates=["blurred"])
    runner = Mock(spec=TranslationRunner, directions={"forward"})
    runner.translate.side_effect = [torch.zeros(2, 1, 96, 96), torch.ones(2, 1, 96, 96)]
    encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())
    with (
        patch("timm.create_model", return_value=encoder),
        patch.object(encoder, "forward", wraps=encoder.forward) as encode,
    ):
        pipeline = prepare_evaluation_pipeline(
            config, split="test", comparisons={"noise": comparison}, runner=runner
        )
        first = pipeline.evaluate()
        second = pipeline.evaluate()

    assert first.image_sets["noisy"] is second.image_sets["noisy"]
    assert not torch.equal(first.image_sets["blurred"].images, second.image_sets["blurred"].images)
    assert runner.translate.call_count == 2
    assert encode.call_count == 3  # One fixed reference and two fresh candidates.


def test_evaluation_isolated_from_training_autocast(tmp_path: Path) -> None:
    config = training_fixture(tmp_path)
    for name in ("real_reference", "synthetic"):
        config.evaluation.image_sets.sampled[name].num_samples = 2

    comparison = replace(config.test["realism"], candidates=["synthetic"])
    encoder = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())
    with patch("timm.create_model", return_value=encoder):
        pipeline = prepare_evaluation_pipeline(
            config, split="test", comparisons={"realism": comparison}
        )

    # Use a matrix product to detect autocast inside the metric.
    metric = Mock(minimum_samples=2)
    metric.side_effect = lambda a, b: (a @ b.T).mean()
    for name in pipeline.evaluator.metrics:
        pipeline.evaluator.metrics[name] = metric

    expected = pipeline.evaluate()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = pipeline.evaluate()
        assert torch.is_autocast_enabled("cpu")

    assert actual.results == expected.results
