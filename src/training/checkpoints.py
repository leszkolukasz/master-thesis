"""Restore inference weights independently of optimizers and auxiliary networks."""

from pathlib import Path

import torch
from torch import nn

from src.nn.translation import TranslationModel
from src.schema.training import InitializationConfig
from src.utils.hydra import typed_instantiate


def load_model(path: Path) -> nn.Module:
    """Rebuild the inference model from a trusted thesis Lightning checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = typed_instantiate[nn.Module](checkpoint["model_config"])
    state = {
        name.removeprefix("model."): value
        for name, value in checkpoint["state_dict"].items()
        if name.startswith("model.")
    }
    model.load_state_dict(state, strict=True)
    return model.eval()


def initialize_weights(model: nn.Module, initialization: dict[str, InitializationConfig]) -> None:
    """Copy compatible weights by module path. An empty path denotes the whole model."""
    for target, source in initialization.items():
        donor = load_model(source.checkpoint).get_submodule(source.source_module)
        model.get_submodule(target).load_state_dict(donor.state_dict(), strict=True)


def load_translation_model(
    path: Path | None = None, *, run_id: str | None = None, checkpoint_root: Path | None = None
) -> TranslationModel:
    """Reject checkpoints for tasks without an image translation interface."""
    if run_id is not None:
        if path is not None or checkpoint_root is None:
            raise ValueError("Specify either a checkpoint path or a run ID with checkpoint storage")
        path = run_directory(checkpoint_root, run_id) / "best.ckpt"
    if path is None:
        raise ValueError("Specify a checkpoint path or run ID")

    model = load_model(path)
    if not isinstance(model, TranslationModel):
        raise TypeError("Expected a translation model")
    return model


def run_directory(root: Path, run_id: str) -> Path:
    """Resolve a single tracker ID below the configured checkpoint root."""
    if not run_id.strip() or Path(run_id).name != run_id or run_id == "..":
        raise ValueError(f"Invalid tracker run ID: {run_id!r}")

    return root / run_id


def checkpoint_directory(
    root: Path, *, run_id: str | None, output_dir: Path, resume_from: Path | None
) -> Path:
    """Keep Lightning's best score and files together across Hydra invocations."""
    if run_id is None:
        return resume_from.parent if resume_from else output_dir / "checkpoints"

    directory = run_directory(root, run_id)
    if resume_from is None:
        if any((directory / name).exists() for name in ("best.ckpt", "last.ckpt")):
            raise FileExistsError(f"Run {run_id} already has checkpoints. Set train.resume_from.")
    elif resume_from.parent.resolve() != directory.resolve():
        raise ValueError(f"Expected a checkpoint in {directory} for run {run_id}")

    return directory
