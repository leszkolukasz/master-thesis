import subprocess
from pathlib import Path


def _run_git(*args: str, repository: Path) -> str | None:
    try:
        result = subprocess.run(
            ("git", *args), cwd=repository, check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def get_git_commit(repository: Path = Path(".")) -> str:
    """Return the current commit hash, or ``unknown`` when git is unavailable."""
    return _run_git("rev-parse", "HEAD", repository=repository) or "unknown"


def get_git_dirty(repository: Path = Path(".")) -> bool:
    """Report whether the working tree has uncommitted changes."""
    status = _run_git("status", "--porcelain", repository=repository)
    return bool(status)
