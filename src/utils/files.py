"""File operations shared by dataset and experiment scripts."""

import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Hash a file without loading it into memory in full."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data: object) -> None:
    """Write sorted JSON to a sibling file before replacing the destination."""
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)
