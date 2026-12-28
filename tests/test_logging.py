import subprocess
import sys
from pathlib import Path

from src.utils.logging_setup import LOG_FILE_NAME


def test_hydra_logging(tmp_path: Path) -> None:
    # Isolate global logging handlers from pytest and the other tests.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import hydra
import logging
from loguru import logger
from src.utils import setup_logging

@hydra.main(config_path=None)
def main(cfg):
    setup_logging()
    logging.getLogger("lightning").info("library event")
    logger.debug("file only")

main()
""",
            f"hydra.run.dir={tmp_path}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stderr.count("library event") == 1
    assert "file only" not in result.stderr

    log = (tmp_path / LOG_FILE_NAME).read_text()
    assert log.count("library event") == 1
    assert "file only" in log
