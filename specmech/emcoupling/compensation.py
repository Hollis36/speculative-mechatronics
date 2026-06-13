"""Closed-loop re-grasp compensation: structure -> EM performance -> retry.

The classroom miniature of the Duan programme's third step. The arm
places N blocks (array elements) with millimetre-scale error; the
*measured* placement errors predict the array gain loss; while the loss
exceeds spec, the arm re-grasps the worst block and re-places it more
carefully. This is the layer-3 instance of the repo's unifying control
idea — cheap-and-fast in the foreground (blind pick-and-place,
sigma_place), expensive-and-precise in the background (visually servoed
re-grasp, sigma_regrasp < sigma_place).

Modelling assumptions (stated, because they get reviewed):

* Errors are observable. The whole compensation premise is that the
  structural displacement field is measured (camera / probe), exactly as
  in the full-scale electromechanical-coupling workflow where the antenna
  surface is photogrammetry-measured before electrical compensation.
* Re-grasp precision improves: the re-grasp residual is drawn from
  N(0, sigma_regrasp) per axis with sigma_regrasp < sigma_place, because
  the retry servoes on the measured pose instead of placing blind. The
  loop converges *because* the background stage is finer than the
  foreground stage; with sigma_regrasp >= sigma_place the loop would be
  a random walk, so the config rejects that regime outright.
* Verify before commit. A re-draw of the worst element can occasionally
  *worsen* the gain (e.g. when the old errors were large but mutually
  phase-aligned, so breaking the alignment hurts). Since placements are
  measured, the controller evaluates the predicted gain of the new pose
  and, if it is worse, re-seats the block at its previously measured
  pose (idealized as exact — the pose is known, not estimated). Each
  iteration therefore never increases the loss: the trace is monotone
  non-increasing by construction, mirroring layer 1's
  verify-before-commit policy.
* Which block is "worst": the one with the largest |dz|. At broadside
  only boresight errors contribute to gain loss (see array_factor), so
  the largest |dz| is the largest phase-error contributor.

Everything is pure: the only state lives in the caller-provided seeded
``numpy.random.Generator``, and all results are frozen dataclasses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from specmech.emcoupling import array_factor as af

# ---------------------------------------------------------------------------
# Configuration and result records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompensationConfig:
    """Parameters of one place-measure-regrasp campaign.

    Attributes:
        n: number of array elements (blocks).
        d: nominal element spacing (metres).
        lam: wavelength (metres).
        sigma_place: per-axis std of the initial blind placement error (m).
        sigma_regrasp: per-axis std of a re-grasp residual (m); must be
            strictly smaller than sigma_place (see module docstring).
        threshold_db: gain-loss spec; the loop stops once loss <= this.
        max_iterations: re-grasp budget; the loop always terminates.
    """

    n: int
    d: float
    lam: float
    sigma_place: float
    sigma_regrasp: float
    threshold_db: float
    max_iterations: int

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"need at least one element, got n={self.n}")
        if self.d <= 0.0 or self.lam <= 0.0:
            raise ValueError(f"spacing/wavelength must be positive, got d={self.d}, lam={self.lam}")
        if self.sigma_place <= 0.0:
            raise ValueError(f"sigma_place must be positive, got {self.sigma_place}")
        if not 0.0 <= self.sigma_regrasp < self.sigma_place:
            raise ValueError(
                "re-grasp must be more precise than placement: need "
                f"0 <= sigma_regrasp < sigma_place, got sigma_regrasp={self.sigma_regrasp}, "
                f"sigma_place={self.sigma_place}"
            )
        if self.threshold_db < 0.0:
            raise ValueError(f"threshold_db must be >= 0, got {self.threshold_db}")
        if self.max_iterations < 0:
            raise ValueError(f"max_iterations must be >= 0, got {self.max_iterations}")


@dataclass(frozen=True)
class CompensationTrace:
    """One re-grasp attempt: who was re-grasped and what it bought.

    ``iteration`` is 1-based (iteration 0 is the initial blind placement,
    recorded in the outcome, not here). ``accepted`` is False when the
    re-draw made the predicted gain worse and the block was re-seated at
    its previous pose (loss_after_db == loss_before_db in that case).
    """

    iteration: int
    worst_element: int
    loss_before_db: float
    loss_after_db: float
    accepted: bool


@dataclass(frozen=True)
class CompensationOutcome:
    """Full record of one campaign; ``trace`` is the per-iteration tuple."""

    config: CompensationConfig
    initial_errors: tuple[tuple[float, float], ...]
    final_errors: tuple[tuple[float, float], ...]
    initial_loss_db: float
    final_loss_db: float
    trace: tuple[CompensationTrace, ...]
    converged: bool


# ---------------------------------------------------------------------------
# The compensation loop
# ---------------------------------------------------------------------------


def _freeze(errors: np.ndarray) -> tuple[tuple[float, float], ...]:
    """Snapshot a (n, 2) error array as an immutable tuple of (dx, dz)."""
    return tuple((float(dx), float(dz)) for dx, dz in errors)


def run_compensation(
    config: CompensationConfig,
    rng: np.random.Generator,
) -> CompensationOutcome:
    """Place N blocks, then re-grasp the worst until within spec.

    Draw order is fixed (initial (n, 2) placement, then 2 values per
    re-grasp attempt), so a given seed reproduces the exact campaign.

    Loop invariants:
      * loss never increases (verify-before-commit, module docstring);
      * at most ``config.max_iterations`` re-grasps, so it terminates;
      * ``converged`` is True iff the final loss meets ``threshold_db``.
    """
    errors = rng.normal(0.0, config.sigma_place, size=(config.n, 2))
    initial = _freeze(errors)
    loss = af.gain_loss_db(errors, config.n, config.d, config.lam)
    initial_loss = loss

    steps: list[CompensationTrace] = []
    iteration = 0
    while loss > config.threshold_db and iteration < config.max_iterations:
        iteration += 1
        worst = int(np.argmax(np.abs(errors[:, 1])))
        candidate = errors.copy()
        candidate[worst] = rng.normal(0.0, config.sigma_regrasp, size=2)
        candidate_loss = af.gain_loss_db(candidate, config.n, config.d, config.lam)

        accepted = candidate_loss <= loss
        if accepted:
            errors = candidate
            new_loss = candidate_loss
        else:
            new_loss = loss  # re-seated at the previous measured pose
        steps.append(
            CompensationTrace(
                iteration=iteration,
                worst_element=worst,
                loss_before_db=loss,
                loss_after_db=new_loss,
                accepted=accepted,
            )
        )
        loss = new_loss

    return CompensationOutcome(
        config=config,
        initial_errors=initial,
        final_errors=_freeze(errors),
        initial_loss_db=initial_loss,
        final_loss_db=loss,
        trace=tuple(steps),
        converged=loss <= config.threshold_db,
    )
