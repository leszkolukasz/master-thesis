"""File operations shared by dataset and experiment scripts."""

import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Return a file's SHA-256 checksum as a hexadecimal string."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: object) -> None:
    """Save data as formatted JSON, replacing the destination only after the write succeeds."""
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)
