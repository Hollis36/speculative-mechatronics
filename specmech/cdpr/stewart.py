"""Stewart-platform fine-correction stage on top of the coarse cable drive.

This is the structural echo of the cognition layer's coarse-fine split
(design spec §1, the unifying thesis table): the six-cable drive is the
cheap-and-fast FOREGROUND stage that gets the cabin close; the Stewart
platform is the precise BACKGROUND stage that absorbs whatever residual
the coarse stage hands over — exactly as the 1 ms keyword preflight
commits coarse motion while the slow LLM reviewer refines it. The
coupling quantity passed between the stages is the residual pose error,
and `error_budget` is the instrument that makes that handoff measurable.

FAST's real feed cabin carries exactly such a rigid Stewart platform
beneath the cable-driven shell. We model only its kinematic effect: a
per-axis bounded correction (±stroke) of the cabin position error.
Whenever the coarse error exceeds the stroke on some axis the platform
SATURATES and the excess leaks through — the saturation fraction is the
design signal that the coarse stage (or the stroke) is undersized.
Actuator dynamics and the platform's own control loop are roadmap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .simulate import SimResult


@dataclass(frozen=True)
class StewartStage:
    """Kinematic fine stage with symmetric per-axis stroke (meters)."""

    stroke: float = 0.05

    def __post_init__(self) -> None:
        if self.stroke < 0.0:
            raise ValueError(f"stroke must be non-negative, got {self.stroke}")

    def correct(self, residual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split a residual error into (correction, remaining_error).

        `correction` is what the platform actually moves (clipped per axis
        to ±stroke); `remaining_error = residual - correction` is what
        leaks past the fine stage. Accepts a single (3,) residual or a
        batched (..., 3) array — clipping is elementwise either way.
        New arrays are returned; the input is never modified.
        """
        res = np.asarray(residual, dtype=float)
        correction = np.clip(res, -self.stroke, self.stroke)
        return correction, res - correction


@dataclass(frozen=True)
class ErrorBudget:
    """Two-level error budget of one run (all RMS values in meters).

    Attributes:
        coarse_rms: RMS of the cable-stage position error norm.
        fine_rms: RMS of the error remaining AFTER the Stewart correction.
        saturation_fraction: fraction of timesteps where at least one axis
            of the error exceeded the stroke (the platform clipped).
    """

    coarse_rms: float
    fine_rms: float
    saturation_fraction: float


def error_budget(result: SimResult, stage: StewartStage) -> ErrorBudget:
    """Compute the coarse vs post-Stewart error budget for a finished run.

    The Stewart correction is applied per timestep to the recorded coarse
    error (positions - targets); because the stage is purely kinematic
    here, this post-hoc application is exact — the cable-stage dynamics
    are unaffected by whether the fine stage is mounted.
    """
    errors = result.positions - result.targets                 # (T, 3)
    _, remaining = stage.correct(errors)
    saturated = np.any(np.abs(errors) > stage.stroke, axis=1)  # (T,)
    return ErrorBudget(
        coarse_rms=_rms_norm(errors),
        fine_rms=_rms_norm(remaining),
        saturation_fraction=float(np.mean(saturated)),
    )


def _rms_norm(errors: np.ndarray) -> float:
    """RMS of the per-step Euclidean error norm: sqrt(mean ||e_k||^2)."""
    return float(np.sqrt(np.mean(np.sum(errors * errors, axis=1))))
