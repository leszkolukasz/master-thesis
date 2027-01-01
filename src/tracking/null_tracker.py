from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    from src.tracking.protocol import RunStatus


class NullTracker:
    """Record nothing, so a run can skip the experiment store without branching.

    Every argument is accepted for interface compatibility and ignored.
    """

    def __init__(
        self,
        *,
        run_name: str,
        tags: Sequence[str],
        group: str | None = None,
        group_description: str | None = None,
        resume_id: str | None = None,
    ) -> None:
        pass

    @property
    def run_id(self) -> str | None:
        return None

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        pass

    def log_hyperparams(self, params: dict[str, Any]) -> None:
        pass

    def log_image(self, image: Image.Image, *, name: str, step: int | None = None) -> None:
        """Record a standalone image or a preview at the given zero-based epoch."""
        pass

    def log_artifact(self, path: str) -> None:
        pass

    def finalize(self, status: "RunStatus", system_log_path: str | None = None) -> None:
        pass
