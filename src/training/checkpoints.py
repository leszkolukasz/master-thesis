"""Save checkpoints by run and reuse trained weights for inference or initialization."""

from pathlib import Path

import torch
from torch import nn

from src.nn.translation import TranslationModel
from src.schema.training import InitializationConfig
from src.utils.hydra import typed_instantiate
from src.utils.seeding import seeded


def load_model(path: Path) -> nn.Module:
    """Rebuild the inference model and load its weights from a trusted training checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model_config = dict(checkpoint["model_config"])
    model_config.pop("seed", None)  # Legacy UVCGAN checkpoints included initialization seeds.
    with seeded(0):  # Initialization is discarded by strict weight loading.
        model = typed_instantiate[nn.Module](model_config)
    state = {
        name.removeprefix("model."): value
        for name, value in checkpoint["state_dict"].items()
        if name.startswith("model.")
    }
    model.load_state_dict(state, strict=True)
    return model


def load_translation_model(
    path: Path | None = None, *, run_id: str | None = None, checkpoint_root: Path | None = None
) -> TranslationModel:
    """Load a translation model from a path or the best local checkpoint for a run ID."""
    if (path is None) == (run_id is None):
        raise ValueError("Provide exactly one of path or run_id")

    if path is None:
        if checkpoint_root is None or run_id is None:
            raise ValueError("Provide checkpoint_root when loading by run_id")

        path = checkpoint_root / run_id / "best.ckpt"

    model = load_model(path)
    if not isinstance(model, TranslationModel):
        raise TypeError("Expected a translation model")

    return model


def initialize_weights_from_donor(
    model: nn.Module, initialization: dict[str, InitializationConfig]
) -> None:
    """Initialize selected parts of a model with weights from previous runs.

    Each entry maps a target module to a checkpoint and source module.
    An empty module path selects the whole model.
    """
    for target, source in initialization.items():
        donor = load_model(source.checkpoint).get_submodule(source.source_module)
        model.get_submodule(target).load_state_dict(donor.state_dict(), strict=True)


def checkpoint_directory(
    root: Path, *, run_id: str | None, hydra_output_dir: Path, resume_from: Path | None
) -> Path:
    """Choose where to save the best and latest checkpoints for a training run.

    Tracked runs use their run ID. Untracked runs use the Hydra output directory.
    Resuming keeps both checkpoints in the original directory.
    """

    if run_id is None:
        return resume_from.parent if resume_from else hydra_output_dir / "checkpoints"

    chkpt_directory = root / run_id
    if resume_from is None:
        if any((chkpt_directory / name).exists() for name in ("best.ckpt", "last.ckpt")):
            raise FileExistsError(f"Run {run_id} already has checkpoints. Set train.resume_from.")
    elif resume_from.parent.resolve() != chkpt_directory.resolve():
        raise ValueError(f"Expected a checkpoint in {chkpt_directory} for run {run_id}")

    return chkpt_directory
