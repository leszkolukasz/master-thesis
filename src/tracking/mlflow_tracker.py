import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import mlflow
from PIL import Image

if TYPE_CHECKING:
    from src.tracking.protocol import RunStatus

_MAX_PARAM_LENGTH = 5000

_INVALID_METRIC_CHARACTERS = re.compile(r"[^A-Za-z0-9_\-./ :]")
_METRIC_NAME_REPLACEMENTS = {"@": "_at_"}


def _metric_name(name: str) -> str:
    """Make a metric name acceptable to MLflow, which rejects ``@`` and similar characters."""
    for character, replacement in _METRIC_NAME_REPLACEMENTS.items():
        name = name.replace(character, replacement)
    return _INVALID_METRIC_CHARACTERS.sub("_", name)


def _flatten(params: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten(cast(dict[str, Any], value), name))
        elif value is not None:
            flat[name] = str(value)[:_MAX_PARAM_LENGTH]
    return flat


def _tag_map(tags: Sequence[str] | None) -> dict[str, str]:
    """Convert labels and key:value pairs to MLflow tags."""
    pairs: dict[str, str] = {}
    for tag in tags or ():
        key, separator, value = tag.partition(":")
        pairs[key] = value if separator else "true"
    return pairs


class MLFlowTracker:
    """Start or resume an MLflow run to record parameters, metrics and artifacts.

    Args:
        experiment_name: Experiment that groups related runs.
        tracking_uri: MLflow server or local database to use.
        run_name: Optional display name for a new run.
        tags: Labels in key:value format. A plain label gets the value "true".
        group: Name shared by runs in a sweep.
        group_description: What the sweep compares.
        resume_id: ID of an existing run to continue.
    """

    def __init__(
        self,
        experiment_name: str,
        tracking_uri: str | None = None,
        run_name: str | None = None,
        tags: Sequence[str] | None = None,
        group: str | None = None,
        group_description: str | None = None,
        resume_id: str | None = None,
    ) -> None:
        if tracking_uri is not None:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        run_tags = _tag_map(tags)
        if group is not None:
            run_tags["sweep_group"] = group
        if group_description is not None:
            run_tags["sweep_description"] = group_description
        if resume_id is not None:
            mlflow.start_run(run_id=resume_id)
            if run_tags:
                mlflow.set_tags(run_tags)
        else:
            mlflow.start_run(run_name=run_name, tags=run_tags or None)

    @property
    def run_id(self) -> str | None:
        run = mlflow.active_run()
        return None if run is None else run.info.run_id

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        mlflow.log_metrics(
            {_metric_name(name): value for name, value in metrics.items()}, step=step
        )

    def log_hyperparams(self, params: dict[str, Any]) -> None:
        run = mlflow.active_run()
        existing = set(run.data.params) if run is not None else set()
        new_params = {
            name: value for name, value in _flatten(params).items() if name not in existing
        }
        if new_params:
            mlflow.log_params(new_params)

    def log_image(self, image: Image.Image, *, name: str, step: int | None = None) -> None:
        """Record a standalone image or a preview at the given zero-based epoch."""
        if step is None:
            mlflow.log_image(image, artifact_file=f"{name}.png")
        else:
            mlflow.log_image(image, key=name, step=step)

    def log_artifact(self, path: str) -> None:
        mlflow.log_artifact(path)

    def finalize(self, status: "RunStatus", system_log_path: str | None = None) -> None:
        if system_log_path is not None and Path(system_log_path).is_file():
            mlflow.log_artifact(system_log_path)
        terminal = {
            "success": "FINISHED",
            "failed": "FAILED",
            "interrupted": "KILLED",
        }[status]
        mlflow.end_run(status=terminal)
