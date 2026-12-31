from dataclasses import dataclass, field

from omegaconf import MISSING


@dataclass
class TrackerConfig:
    _target_: str = MISSING
    run_name: str = MISSING
    tags: list[str] = field(default_factory=list)
    group: str | None = None
    group_description: str | None = None
    resume_id: str | None = None


@dataclass
class WandbTrackerConfig(TrackerConfig):
    _target_: str = "src.tracking.wandb_tracker.WandbTracker"
    project: str = MISSING
    mode: str | None = None


@dataclass
class MLFlowTrackerConfig(TrackerConfig):
    _target_: str = "src.tracking.mlflow_tracker.MLFlowTracker"
    experiment_name: str = MISSING
    tracking_uri: str = MISSING


@dataclass
class NullTrackerConfig(TrackerConfig):
    _target_: str = "src.tracking.null_tracker.NullTracker"
    run_name: str = "none"
