import logging
from pathlib import Path
from typing import Any, cast

from hydra.core.hydra_config import HydraConfig
from loguru import logger
from rich.text import Text

from src.utils.progress import CONSOLE

LOG_FILE_NAME = "system_events.log"

_NOISY_LOGGERS = ("hydra", "lightning", "lightning.fabric", "mlflow", "torch", "wandb")


class InterceptHandler(logging.Handler):
    """Forward stdlib ``logging`` records to loguru so every library shares one sink."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        def patch(log_record: object) -> None:
            cast(Any, log_record).update(
                name=record.name,
                function=record.funcName,
                line=record.lineno,
            )

        logger.patch(patch).opt(exception=record.exc_info).log(level, record.getMessage())


def _console_sink(message: str) -> None:
    CONSOLE.print(Text.from_ansi(message), end="", soft_wrap=True)


def setup_logging() -> Path:
    """Send loguru and stdlib logs to stderr and to a file inside the current Hydra run.

    Needs an active Hydra run: the log path comes from its output directory.

    Returns:
        The path of the run's system log, which trackers upload when the run ends.
    """
    logging.basicConfig(handlers=[InterceptHandler()], level=logging.DEBUG, force=True)

    for name in _NOISY_LOGGERS:
        module_logger = logging.getLogger(name)
        module_logger.handlers = [InterceptHandler()]
        module_logger.propagate = False

    logger.remove()
    logger.add(_console_sink, level="INFO", colorize=True, backtrace=False, diagnose=False)

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    log_path = output_dir / LOG_FILE_NAME
    logger.add(log_path, level="DEBUG", backtrace=True, diagnose=False, enqueue=True)

    return log_path
