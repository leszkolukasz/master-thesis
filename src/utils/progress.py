import time
from collections.abc import Generator, Iterable, Iterator, Sized
from contextlib import contextmanager

from loguru import logger
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text

CONSOLE = Console(stderr=True)
_ACTIVE_PROGRESS: Progress | None = None
_PROGRESS_DEPTH = 0


def _prefix() -> str:
    return "  " * _PROGRESS_DEPTH + ("└── " if _PROGRESS_DEPTH else "")


def _build_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[dim]{task.fields[prefix]}[/][bold cyan]{task.description}"),
        BarColumn(),
        _StepColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        TextColumn("[yellow]{task.fields[detail]}"),
        console=CONSOLE,
        transient=True,
    )


class _StepColumn(ProgressColumn):
    """Show ``completed/total`` for tasks that know their length, and nothing for spinners."""

    def render(self, task: Task) -> Text:
        if task.total is None:
            return Text("")
        return Text(f"{task.completed}/{task.total}", style="progress.download")


@contextmanager
def _progress_session() -> Generator[Progress]:
    """Share one Rich live display across nested steps, tracks and downloads."""
    global _ACTIVE_PROGRESS, _PROGRESS_DEPTH
    if _ACTIVE_PROGRESS is not None:
        _PROGRESS_DEPTH += 1
        try:
            yield _ACTIVE_PROGRESS
        finally:
            _PROGRESS_DEPTH -= 1
        return

    progress = _build_progress()
    _ACTIVE_PROGRESS = progress
    _PROGRESS_DEPTH = 0
    try:
        with progress:
            yield progress
    finally:
        _ACTIVE_PROGRESS = None
        _PROGRESS_DEPTH = 0


class track[T]:
    """Iterate over ``sequence`` with a nestable Rich progress bar and postfix updates."""

    def __init__(
        self,
        sequence: Iterable[T],
        description: str,
        *,
        total: int | None = None,
    ) -> None:
        self._sequence = sequence
        self._description = description
        if total is not None:
            self._total = total
        else:
            self._total = len(sequence) if isinstance(sequence, Sized) else None
        self._progress: Progress | None = None
        self._task_id: TaskID | None = None
        self._detail = ""

    def set_postfix(self, **metrics: float | int | str) -> None:
        formatted = "  ".join(
            f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
            for key, value in metrics.items()
        )
        self._detail = f"• {formatted}" if formatted else ""
        if self._progress is not None and self._task_id is not None:
            self._progress.update(self._task_id, detail=self._detail)

    def __iter__(self) -> Iterator[T]:
        with _progress_session() as progress:
            self._progress = progress
            self._task_id = progress.add_task(
                self._description,
                total=self._total,
                detail=self._detail,
                prefix=_prefix(),
            )
            try:
                for item in self._sequence:
                    yield item
                    progress.advance(self._task_id)
            finally:
                progress.remove_task(self._task_id)
                self._task_id = None
                self._progress = None


@contextmanager
def log_step(title: str, *, spinner: bool = True) -> Generator[None]:
    """Log a step boundary with elapsed time and optionally show a live spinner.

    A nested ``spinner=True`` joins the active live display and gets its own task and elapsed
    timer. Set ``spinner=False`` only when you explicitly want log lines without a task.
    """
    logger.info("==> {}", title)
    start = time.perf_counter()
    try:
        if spinner:
            with _progress_session() as progress:
                task_id = progress.add_task(title, total=None, detail="", prefix=_prefix())
                try:
                    yield
                finally:
                    progress.remove_task(task_id)
        else:
            yield
    except Exception:
        elapsed = time.perf_counter() - start
        logger.error("✘ {} failed ({:.1f}s)", title, elapsed)
        raise

    elapsed = time.perf_counter() - start
    logger.info("✔ {} ({:.1f}s)", title, elapsed)
