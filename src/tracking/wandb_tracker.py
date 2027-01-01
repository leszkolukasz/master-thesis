from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import wandb
from PIL import Image

if TYPE_CHECKING:
    from src.tracking.protocol import RunStatus

WandbMode = Literal["online", "offline", "disabled", "shared"]


class WandbTracker:
    """Record a run in Weights & Biases.

    The constructor starts the W&B run immediately, so a tracker built before training
    records a run even when training later fails.

    Args:
        project: W&B project that collects the run.
        run_name: Display name of the run; W&B generates one when omitted.
        tags: Tags attached to the run.
        group: Sweep name that groups trials in the W&B UI; ``None`` leaves the run alone.
        group_description: Optional run notes describing the sweep group.
        resume_id: Existing run id to continue; ``None`` starts a new run.
        mode: W&B mode; ``None`` keeps the default from W&B's environment settings.
    """

    def __init__(
        self,
        project: str,
        *,
        run_name: str | None = None,
        tags: list[str] | None = None,
        group: str | None = None,
        group_description: str | None = None,
        resume_id: str | None = None,
        mode: WandbMode | None = None,
    ) -> None:
        self._run = wandb.init(
            project=project,
            name=run_name,
            tags=tags,
            group=group,
            notes=group_description,
            id=resume_id,
            resume="allow" if resume_id is not None else None,
            job_type="sweep" if group is not None else "evaluation",
            mode=mode,
            reinit="finish_previous",
        )

    @property
    def run_id(self) -> str | None:
        return getattr(self._run, "id", None)

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        self._run.log(dict(metrics), step=step, commit=True)

    def log_hyperparams(self, params: dict[str, Any]) -> None:
        self._run.config.update(params, allow_val_change=True)

    def log_image(self, image: Image.Image, *, name: str, step: int | None = None) -> None:
        """Record an image directly in the run history."""
        data = {name: wandb.Image(image)}
        if step is None:
            self._run.log(data)
        else:
            # EpochMetricsLogger commits previews and scalars together at the end of the epoch.
            self._run.log(data, step=step, commit=False)

    def log_artifact(self, path: str) -> None:
        self._run.save(path, policy="now")

    def finalize(self, status: "RunStatus", system_log_path: str | None = None) -> None:
        if system_log_path is not None and Path(system_log_path).is_file():
            self._run.save(system_log_path, policy="now")
        if status == "interrupted":
            self._run.mark_preempting()
            self._run.finish(exit_code=130)
            return
        self._run.finish(exit_code=0 if status == "success" else 1)
