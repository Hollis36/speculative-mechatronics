"""Positive-tension allocation for the redundant cable set (QP).

With 6 cables and a 3-DOF cabin the structure matrix A (3x6) has a
3-dimensional nullspace, so infinitely many tension vectors realise the
same wrench. We pick the one closest to a reference (default: midrange of
the winch limits) — the classic minimum-deviation allocation that keeps all
winches comfortably away from slack and saturation:

    min  ||t - t_ref||^2   s.t.   A t = w_req,   t_min <= t <= t_max

Sign convention (the classic CDPR trap, so spelled out once here):
`structure_matrix` columns are unit vectors from the cabin TOWARD the
anchors and tensions are non-negative, so `A @ t` is the net force the
cables exert ON the cabin. Newton's law for the cabin reads

    m a = A t + m g_vec + f_wind,        g_vec = (0, 0, -9.81)

so the wrench the CABLES must supply is  w_req = m a_des - m g_vec.
Static hover (a_des = 0) therefore needs  A t = (0, 0, +m*9.81): the
cables carry the cabin's weight upward. Cables can only pull, hence the
hard t >= t_min >= 0 bound — gravity is what makes this set feasible.

Solver strategy (all deterministic, no randomness involved):
1. closed-form equality-constrained QP (ignore bounds); if the result is
   already inside the box we are done at machine precision — this is the
   hot path for the whole nominal workspace;
2. otherwise bounded least squares (scipy lsq_linear) to test whether the
   wrench is in the feasible cone at all;
3. if it is, polish with SLSQP toward t_ref under the exact constraints.

When the wrench is OUTSIDE the cone we never raise: the simulator needs a
best-effort tension vector every step (a real winch controller cannot throw
an exception mid-flight), so we return feasible=False, the bounded
least-squares tensions, and the nonzero force residual as the diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear, minimize

# Equality tolerance on ||A t - w_req|| (newtons). Tight enough that a
# "feasible" answer is dynamically indistinguishable from exact, loose
# enough for SLSQP's constraint satisfaction.
_EQ_TOL = 1e-6


@dataclass(frozen=True)
class TensionSolution:
    """Result of one allocation call.

    Attributes:
        tensions: (num_cables,) tension vector, always inside [t_min, t_max].
        feasible: True iff the requested wrench is met within _EQ_TOL.
        residual: ||A t - w_req|| in newtons (≈0 when feasible; the
            magnitude of the unmet force when not).
    """

    tensions: np.ndarray
    feasible: bool
    residual: float


def allocate(
    A: np.ndarray,
    w_req: np.ndarray,
    t_min: float = 5.0,
    t_max: float = 200.0,
    t_ref: np.ndarray | None = None,
) -> TensionSolution:
    """Allocate cable tensions realising wrench `w_req` (see module docstring).

    Args:
        A: 3 x num_cables structure matrix (unit columns toward anchors).
        w_req: (3,) force the cables must apply to the cabin, in newtons.
        t_min: lower tension bound (>= 0; keeps cables taut, never pushing).
        t_max: upper tension bound (winch/cable rating).
        t_ref: (num_cables,) preferred tensions; defaults to midrange.
    """
    a = np.asarray(A, dtype=float)
    w = np.asarray(w_req, dtype=float)
    if a.ndim != 2 or a.shape[0] != 3:
        raise ValueError(f"structure matrix must be 3 x n, got shape {a.shape}")
    if w.shape != (3,):
        raise ValueError(f"wrench must have shape (3,), got {w.shape}")
    if t_min < 0.0:
        raise ValueError(f"cables pull only: t_min must be >= 0, got {t_min}")
    if t_max <= t_min:
        raise ValueError(f"need t_max > t_min, got [{t_min}, {t_max}]")

    n = a.shape[1]
    ref = np.full(n, 0.5 * (t_min + t_max)) if t_ref is None else np.asarray(t_ref, dtype=float)
    if ref.shape != (n,):
        raise ValueError(f"t_ref must have shape ({n},), got {ref.shape}")

    # -- 1. closed form: min ||t - ref||^2 s.t. A t = w, bounds ignored.
    # t = ref + A^T (A A^T)^{-1} (w - A ref). Exact, so the hover test can
    # demand 1e-6 force accuracy without leaning on iterative tolerances.
    t_eq = _equality_qp(a, w, ref)
    if t_eq is not None and np.all(t_eq >= t_min - 1e-12) and np.all(t_eq <= t_max + 1e-12):
        return _solution(a, w, t_eq, t_min, t_max)

    # -- 2. feasibility probe / best effort: closest achievable wrench
    # under the box bounds alone.
    best_effort = lsq_linear(a, w, bounds=(t_min, t_max))
    t_be = np.clip(best_effort.x, t_min, t_max)
    sol_be = _solution(a, w, t_be, t_min, t_max)
    if not sol_be.feasible:
        return sol_be          # wrench outside the cone: report, don't raise

    # -- 3. polish toward t_ref on the (nonempty) feasible set.
    result = minimize(
        lambda t: 0.5 * float(np.dot(t - ref, t - ref)),
        x0=t_be,
        jac=lambda t: t - ref,
        method="SLSQP",
        bounds=[(t_min, t_max)] * n,
        constraints=[{"type": "eq", "fun": lambda t: a @ t - w, "jac": lambda t: a}],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    if result.success:
        sol_polished = _solution(a, w, np.clip(result.x, t_min, t_max), t_min, t_max)
        if sol_polished.feasible:
            return sol_polished
    return sol_be              # polish failed; the best-effort point already meets the wrench


# ------------------------------------------------------------------ helpers


def _equality_qp(a: np.ndarray, w: np.ndarray, ref: np.ndarray) -> np.ndarray | None:
    """Closed-form solution of the equality-only QP, or None if A is degenerate."""
    try:
        lam = np.linalg.solve(a @ a.T, w - a @ ref)
    except np.linalg.LinAlgError:
        return None
    return ref + a.T @ lam


def _solution(
    a: np.ndarray, w: np.ndarray, t: np.ndarray, t_min: float, t_max: float
) -> TensionSolution:
    """Package tensions (clipped into the box) with their force residual."""
    clipped = np.clip(t, t_min, t_max)
    residual = float(np.linalg.norm(a @ clipped - w))
    return TensionSolution(tensions=clipped, feasible=residual <= _EQ_TOL, residual=residual)
