"""Enable or disable runtime type checks for the thesis and PLB evaluation code together."""

from external.PLB.evaluation.src.plbevaluation.typecheck import (
    configure_runtime_typecheck,
    runtime_check,
)

__all__ = ["configure_runtime_typecheck", "runtime_check"]
