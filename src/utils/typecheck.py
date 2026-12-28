from collections.abc import Callable
from functools import wraps
from typing import cast

from beartype import beartype

_runtime_typecheck_enabled = False


def configure_runtime_typecheck(enabled: bool) -> None:
    """Turn beartype validation on or off for every ``runtime_check`` wrapper."""
    global _runtime_typecheck_enabled
    _runtime_typecheck_enabled = enabled


def runtime_check[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Validate annotated arguments and return values while the flag is on."""
    checked = beartype(func)

    @wraps(func)
    def dispatch(*args: P.args, **kwargs: P.kwargs) -> R:
        return checked(*args, **kwargs) if _runtime_typecheck_enabled else func(*args, **kwargs)

    return cast(Callable[P, R], dispatch)
