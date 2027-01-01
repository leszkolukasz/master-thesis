import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from hydra.core.hydra_config import HydraConfig
from loguru import logger
from rich.text import Text

from src.utils.progress import CONSOLE

if TYPE_CHECKING:
    from loguru import Record

LOG_FILE_NAME = "system_events.log"

_NOISY_LOGGERS = (
    "hydra",
    "lightning",
    "lightning.fabric",
    "lightning.pytorch",
    "pytorch_lightning",
    "mlflow",
    "torch",
    "wandb",
)


class InterceptHandler(logging.Handler):
    """Route messages from Python's logging module through Loguru."""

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


def _show_on_console(record: "Record") -> bool:
    """Keep library startup messages and known dependency warnings in the run log."""
    name = record["name"] or ""
    if name == "py.warnings":
        message = record["message"]
        return not (
            "torch.meshgrid: in an upcoming release" in message
            or "`isinstance(treespec, LeafSpec)` is deprecated" in message
        )

    if name.split(".")[0] in {"lightning", "pytorch_lightning", "timm", "httpx", "httpx2"}:
        return record["level"].no >= logging.WARNING
    return True


def setup_logging() -> Path:
    """Show logs in the terminal and save a detailed log for the active Hydra run.

    Return the log file path so the tracker can attach it to the run.
    """
    logging.captureWarnings(True)
    logging.basicConfig(handlers=[InterceptHandler()], level=logging.DEBUG, force=True)

    for name in _NOISY_LOGGERS:
        module_logger = logging.getLogger(name)
        module_logger.handlers = [InterceptHandler()]
        module_logger.propagate = False

    logger.remove()
    logger.add(
        _console_sink,
        filter=_show_on_console,
        level="INFO",
        colorize=True,
        backtrace=False,
        diagnose=False,
    )

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    log_path = output_dir / LOG_FILE_NAME
    logger.add(log_path, level="DEBUG", backtrace=True, diagnose=False, enqueue=True)

    return log_path
