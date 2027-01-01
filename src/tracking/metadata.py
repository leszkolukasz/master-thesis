"""Record experiment configuration and repository provenance through a tracker."""

from dataclasses import asdict
from pathlib import Path

from src.schema import BaseConfig
from src.schema.tracker import TrackerConfig
from src.tracking.protocol import ExperimentTracker
from src.utils.files import file_sha256
from src.utils.hydra import multirun_group
from src.utils.metadata import get_git_commit, get_git_dirty

PLB_REPOSITORY = Path("external/PLB")


def configure_tracker_group(tracker: TrackerConfig) -> None:
    """Infer the Hydra multirun group for fresh runs without an explicit group."""
    if tracker.resume_id is None and tracker.group is None:
        tracker.group = multirun_group()


def log_run_metadata(
    config: BaseConfig, *, tracker: ExperimentTracker, plb_repository: Path = PLB_REPOSITORY
) -> str:
    """Log the resolved config, manifest digest and Git state, returning the digest."""
    digest = file_sha256(config.manifest_directory / "metadata.json")
    params = asdict(config)
    params.update(
        {
            "manifest/sha256": digest,
            "git/commit": get_git_commit(),
            "git/dirty": get_git_dirty(),
            "plb/commit": get_git_commit(plb_repository),
            "plb/dirty": get_git_dirty(plb_repository),
        }
    )
    tracker.log_hyperparams(params)
    return digest
