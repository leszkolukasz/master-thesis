from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    from src.tracking.protocol import RunStatus


class NullTracker:
    """Run experiments locally with all tracker operations disabled."""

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
        """Ignore the image because tracking is disabled."""
        pass

    def log_artifact(self, path: str) -> None:
        pass

    def finalize(self, status: "RunStatus", system_log_path: str | None = None) -> None:
        pass
