from collections.abc import Mapping
from typing import Any, Literal, Protocol, runtime_checkable

from PIL import Image

type RunStatus = Literal["success", "failed", "interrupted"]


@runtime_checkable
class ExperimentTracker(Protocol):
    """Define what a run uses to record metrics, hyperparameters and its final status."""

    @property
    def run_id(self) -> str | None:
        """Identify the underlying tracker run, when it has one."""
        ...

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        """Record a snapshot of metrics at the given epoch index."""
        ...

    def log_hyperparams(self, params: dict[str, Any]) -> None:
        """Record the run's configuration, typically once before training starts."""
        ...

    def log_image(self, image: Image.Image, *, name: str, step: int | None = None) -> None:
        """Record a standalone image or a preview at the given zero-based epoch."""
        ...

    def log_artifact(self, path: str) -> None:
        """Upload or link a file produced by the run."""
        ...

    def finalize(self, status: RunStatus, system_log_path: str | None = None) -> None:
        """Close the run with a terminal status."""
        ...
