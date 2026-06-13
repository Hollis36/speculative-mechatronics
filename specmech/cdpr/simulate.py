"""Closed-loop cabin dynamics: PD tracking + tension allocation + wind.

Control structure each step (the cheap-and-fast coarse stage of layer 2):

    trajectory --> PD + feedforward --> desired force --> tension QP
                                                            |
    cabin state <-- semi-implicit Euler <-- A t + gravity + wind

The PD runs on the point-mass cabin (mass default 5.0 kg) with gravity
feedforward; the allocation QP (tension.py) turns the desired force into
six positive cable tensions; the plant then feels whatever force those
tensions actually produce plus an Ornstein-Uhlenbeck wind gust. Wind is
horizontal only — FAST's dominant cabin disturbance is lateral gusting,
and a vertical component would muddy the gravity-tensionability story.

Semi-implicit (symplectic) Euler is used because explicit Euler injects
energy into the lightly damped closed loop at dt = 0.01 s; semi-implicit
keeps the hover test honest to sub-millimetre without a smaller step.

Determinism: every random draw flows through the caller's seeded
numpy Generator — same seed, same SimResult, bit for bit.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .geometry import CdprGeometry
from .tension import allocate

GRAVITY = 9.81                       # m/s^2, acting along -z
_FD_EPS = 1e-3                       # s, finite-difference step for trajectory derivatives

Trajectory = Callable[[float], np.ndarray]


# ---------------------------------------------------------------- wind model


@dataclass(frozen=True)
class WindModel:
    """Ornstein-Uhlenbeck gust force per horizontal axis.

    `rms` is the stationary standard deviation of the force on each of x
    and y (newtons); `theta` the mean-reversion rate (1/s). We integrate
    the OU process with its EXACT discretisation (alpha = exp(-theta dt))
    rather than Euler-Maruyama, so the gust statistics do not depend on dt
    — calm/windy comparisons stay fair if someone changes the timestep.
    """

    theta: float = 1.5
    rms: float = 2.0

    def step(self, state: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Advance the gust force one step; returns a NEW (3,) array (z always 0)."""
        alpha = math.exp(-self.theta * dt)
        noise_std = self.rms * math.sqrt(max(0.0, 1.0 - alpha * alpha))
        gust = rng.standard_normal(2)
        return np.array(
            (
                state[0] * alpha + noise_std * gust[0],
                state[1] * alpha + noise_std * gust[1],
                0.0,
            )
        )


# --------------------------------------------------------------- trajectories


def make_feed_scan_trajectory(
    radius: float = 0.5,
    z: float = 1.0,
    period: float = 20.0,
    ramp: float = 4.0,
) -> Trajectory:
    """Feed-scanning arc: a circle of `radius` at height `z`, one revolution
    per `period`, with the radius smoothstep-ramped over the first `ramp`
    seconds so the cabin starts from a center hover with zero velocity and
    zero acceleration — no step input to excite the PD loop at t = 0.

    The returned callable accepts ANY float t (clamped internally), which
    lets the simulator take centered finite differences near t = 0.
    """

    def trajectory(t: float) -> np.ndarray:
        s = min(max(t / ramp, 0.0), 1.0)
        r = radius * (3.0 * s * s - 2.0 * s * s * s)      # smoothstep
        angle = 2.0 * math.pi * t / period
        return np.array((r * math.cos(angle), r * math.sin(angle), z))

    return trajectory


# -------------------------------------------------------------------- result


@dataclass(frozen=True)
class SimResult:
    """Time series of one closed-loop run (all arrays share the step axis).

    Attributes:
        times: (T,) seconds.
        positions: (T, 3) cabin position at each step (pre-update state).
        targets: (T, 3) trajectory reference at each step.
        tensions: (T, num_cables) allocated cable tensions (N).
        feasible: (T,) bool, allocation met the requested wrench exactly.
    """

    times: np.ndarray
    positions: np.ndarray
    targets: np.ndarray
    tensions: np.ndarray
    feasible: np.ndarray


# ----------------------------------------------------------------- simulator


def simulate(
    geometry: CdprGeometry,
    trajectory: Trajectory,
    *,
    duration: float,
    rng: np.random.Generator,
    wind: WindModel | None = None,
    dt: float = 0.01,
    mass: float = 5.0,
    kp: float = 20.0,
    kd: float = 9.0,
    t_min: float = 5.0,
    t_max: float = 200.0,
) -> SimResult:
    """Run the coarse cable stage for `duration` seconds.

    Gains: kp/kd are PER UNIT MASS (acceleration gains), so the loop
    behaviour does not silently change with cabin mass. Defaults give a
    ~4.5 rad/s, near-critically-damped loop — deliberately soft, so wind
    leaves a visible residual for the Stewart stage to clean up (that
    handoff IS the experiment in exp02).

    The trajectory callable must be defined for t in [-1 ms, duration+1 ms]
    because reference velocity/acceleration come from centered differences.
    """
    if duration <= 0.0:
        raise ValueError(f"duration must be positive, got {duration}")
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    wind_model = wind if wind is not None else WindModel()
    n_steps = max(1, round(duration / dt))
    g_vec = np.array((0.0, 0.0, -GRAVITY))

    # State: start ON the trajectory with its own velocity, so the hover
    # test measures controller drift, not an artificial initial transient.
    position = np.asarray(trajectory(0.0), dtype=float).copy()
    velocity = _reference_velocity(trajectory, 0.0)
    gust = np.zeros(3)

    times = np.empty(n_steps)
    positions = np.empty((n_steps, 3))
    targets = np.empty((n_steps, 3))
    tensions = np.empty((n_steps, geometry.num_cables))
    feasible = np.empty(n_steps, dtype=bool)

    for k in range(n_steps):
        now = k * dt
        target = np.asarray(trajectory(now), dtype=float)
        v_ref = _reference_velocity(trajectory, now)
        a_ff = _reference_acceleration(trajectory, now)

        # PD + feedforward in acceleration units, then the cable wrench:
        # m a = A t + m g  =>  w_req = m a_des - m g  (gravity feedforward).
        a_des = a_ff + kp * (target - position) + kd * (v_ref - velocity)
        w_req = mass * a_des - mass * g_vec

        structure = geometry.structure_matrix(position)
        sol = allocate(structure, w_req, t_min=t_min, t_max=t_max)
        gust = wind_model.step(gust, dt, rng)

        times[k] = now
        positions[k] = position
        targets[k] = target
        tensions[k] = sol.tensions
        feasible[k] = sol.feasible

        # Plant: the cabin feels the ACTUAL allocated tensions (clipped,
        # possibly infeasible best-effort), gravity, and the gust.
        accel = (structure @ sol.tensions + mass * g_vec + gust) / mass
        velocity = velocity + dt * accel       # semi-implicit Euler:
        position = position + dt * velocity    # new velocity moves position

    return SimResult(
        times=times, positions=positions, targets=targets, tensions=tensions, feasible=feasible
    )


# ------------------------------------------------------------------ helpers


def _reference_velocity(trajectory: Trajectory, t: float) -> np.ndarray:
    """Centered-difference reference velocity (works for any trajectory fn)."""
    ahead = np.asarray(trajectory(t + _FD_EPS), dtype=float)
    behind = np.asarray(trajectory(t - _FD_EPS), dtype=float)
    return (ahead - behind) / (2.0 * _FD_EPS)


def _reference_acceleration(trajectory: Trajectory, t: float) -> np.ndarray:
    """Centered second difference; exact zero for constant trajectories."""
    ahead = np.asarray(trajectory(t + _FD_EPS), dtype=float)
    here = np.asarray(trajectory(t), dtype=float)
    behind = np.asarray(trajectory(t - _FD_EPS), dtype=float)
    return (ahead - 2.0 * here + behind) / (_FD_EPS * _FD_EPS)
