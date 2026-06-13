"""Layer 2 — FAST-inspired six-cable parallel feed cabin (CDPR).

Coarse stage: six pull-only cables with positive-tension QP allocation;
fine stage: bounded Stewart-platform correction. The two-stage error
budget is the structural echo of the cognition layer's coarse-fine split.
"""

from .geometry import CdprGeometry
from .simulate import SimResult, WindModel, make_feed_scan_trajectory, simulate
from .stewart import ErrorBudget, StewartStage, error_budget
from .tension import TensionSolution, allocate

__all__ = [
    "CdprGeometry",
    "ErrorBudget",
    "SimResult",
    "StewartStage",
    "TensionSolution",
    "WindModel",
    "allocate",
    "error_budget",
    "make_feed_scan_trajectory",
    "simulate",
]
