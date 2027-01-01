"""Reproducibility across workers, training seeds and evaluation settings."""

import random
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from src.data.unpaired import UnpairedDataModule
from src.evaluation.sampling import sample_image_sets
from src.scripts.train import run_training
from src.utils.seeding import capture_rng_state, derive_seed, restore_rng_state, seeded
from tests.test_train import training_fixture


def test_rng_isolation_and_replay() -> None:
    def draw() -> list[float]:
        return [random.random(), float(np.random.random()), torch.rand(1).item()]

    assert derive_seed(42, "epoch", 1) != derive_seed(43, "epoch", 0)
    assert derive_seed(42, "epoch", 1) == derive_seed(42, "epoch", 1)
    assert derive_seed(42, "sampling", "synthetic") != derive_seed(42, "sampling", "experimental")

    state = capture_rng_state()
    expected = draw()
    restore_rng_state(state)
    with pytest.raises(RuntimeError), seeded(1):
        draw()
        raise RuntimeError
    assert draw() == expected


def test_data_streams(tmp_path: Path) -> None:
    config = training_fixture(tmp_path)
    data = UnpairedDataModule(config)
    data.trainer = Mock()
    data.trainer.fit_loop.epoch_progress.current.processed = 0

    def images(*, training: bool = True) -> torch.Tensor:
        loader = data.train_dataloader() if training else data.val_dataloader()
        return torch.cat([torch.cat(batch, dim=1) for batch in loader])

    reference = images()
    config.train.num_workers = 2
    assert torch.equal(reference, images())
    config.train.num_workers = 0
    config.train.batch_size = 4
    assert torch.equal(reference, images())

    config.evaluation.seed += 1
    assert torch.equal(reference, images())
    data.trainer.fit_loop.epoch_progress.current.processed = 1
    assert not torch.equal(reference, images())

    config.evaluation.num_samples = 2
    for sample in config.evaluation.image_sets.sampled.values():
        sample.num_samples = 2

    def validation_ids() -> dict[str, tuple[str, ...]]:
        inputs = sample_image_sets(
            config,
            manifest_directory=config.manifest_directory,
            split="validation",
            sets_to_sample=config.evaluation.image_sets.sampled,
        )
        return {name: samples.sample_ids for name, samples in inputs.image_sets.items()}

    validation = images(training=False)
    ids = validation_ids()
    config.train.seed += 1
    assert torch.equal(validation, images(training=False))
    assert ids == validation_ids()


def test_training_stream_isolation(tmp_path: Path) -> None:
    config = training_fixture(tmp_path)
    config.train.deterministic = True
    config.train.max_epochs = 3
    config.test = {}
    config.evaluation.device = "cpu"
    for sample in config.evaluation.image_sets.sampled.values():
        sample.num_samples = 2

    def train(name: str) -> dict[str, object]:
        tracker = Mock(run_id=None)
        directory = tmp_path / name
        run_training(config, tracker=tracker, output_dir=directory)
        checkpoint = torch.load(
            directory / "checkpoints/last.ckpt", map_location="cpu", weights_only=True
        )
        return {
            "weights": checkpoint["state_dict"],
            "optimizers": checkpoint["optimizer_states"],
            "training": [
                {key: value for key, value in call.args[0].items() if key.startswith("train/")}
                for call in tracker.log_metrics.call_args_list
            ],
        }

    def encoder(*args: object, **kwargs: object) -> torch.nn.Module:
        torch.rand(10)  # Simulate random initialization by a third-party encoder.
        return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())

    with patch("timm.create_model", side_effect=encoder):
        reference = train("with_validation")

    config.validation = {}
    for name, workers in [("without_validation", 0), ("repeat", 0), ("workers", 2)]:
        config.train.num_workers = workers
        torch.testing.assert_close(reference, train(name), rtol=0, atol=0)

    config.train.num_workers = 0
    config.train.seed += 1
    assert train("other_seed")["training"] != reference["training"]
