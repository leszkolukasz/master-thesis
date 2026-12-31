"""Share one runtime checking switch with the standalone evaluation package."""

from external.PLB.evaluation.src.plbevaluation.typecheck import (
    configure_runtime_typecheck,
    runtime_check,
)

__all__ = ["configure_runtime_typecheck", "runtime_check"]
