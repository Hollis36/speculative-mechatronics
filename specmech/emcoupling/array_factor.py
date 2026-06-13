"""Far-field array factor of a linear phased array with placement errors.

Layer-3 miniature of the Duan electromechanical-coupling thesis: the
*structural* displacement field (where the arm actually put each block)
maps directly onto *electromagnetic* performance (array gain, beam
pointing). Stacked classroom blocks stand in for phased-array elements.

Geometry and conventions
------------------------
N elements lie nominally on the x axis at x_i = i*d (uniform spacing d),
radiating toward +z (boresight). Element i is displaced by a placement
error (dx_i, dz_i): dx along the array axis, dz along boresight. The
observation direction at angle theta from broadside is the unit vector
u = (sin(theta), cos(theta)), so the far-field path-length advance of
element i relative to the origin is r_i . u, giving the phase

    phase_i(theta) = k * ((x_i + dx_i) * sin(theta) + dz_i * cos(theta)),

with k = 2*pi/lam. Uniform excitation, normalized by N:

    AF(theta) = (1/N) * sum_i exp(j * phase_i(theta)),  |AF| <= 1.

Why dz eats broadside gain while dx does not
--------------------------------------------
At broadside (theta = 0) sin(theta) = 0, so the dx term vanishes
*exactly*: transverse placement errors are invisible to the broadside
beam. They matter for scanned beams, where they perturb the linear
phase taper and therefore shift the pointing direction and raise
sidelobes. Longitudinal (boresight) errors dz, by contrast, enter at
broadside with full weight cos(0) = 1: they decohere the in-phase
summation and directly eat peak gain. This asymmetry is the layer-3
teaching point — which structural error axis matters depends on the
electromagnetic operating point.

Discrete Ruze-like small-error law (derivation)
-----------------------------------------------
Write phi_i = k*dz_i for the broadside phase errors. Then

    AF(0) = (1/N) * sum_i exp(j*phi_i).

Per realization, a second-order Taylor expansion gives

    |AF(0)|^2 = 1 - k^2 * s_z^2 + O(phi^4),

where s_z^2 is the *realized* (biased) sample variance of the dz_i —
i.e. for zero-mean errors, |AF|^2 ~ 1 - (k*sigma_z)^2 with sigma_z the
realized RMS of dz. Taking the expectation over i.i.d. Gaussian
dz_i ~ N(0, sigma_z^2) and using E[exp(j(phi_i - phi_m))] =
exp(-(k*sigma_z)^2) for i != m yields the *exact* ensemble result

    E[|AF(0)|^2] = 1/N + (1 - 1/N) * exp(-(k*sigma_z)^2)
                 ~ 1 - (1 - 1/N) * (k*sigma_z)^2        (small errors)
                 -> exp(-(k*sigma_z)^2)                 (N -> inf),

the discrete analogue of Ruze's reflector-surface-tolerance formula.
`ruze_loss_db` and `quadratic_loss_db` implement the exact and
quadratic forms; the Monte Carlo tests anchor both.
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validated_errors(errors: object, n: int, d: float, lam: float) -> np.ndarray:
    """Return errors as a fresh float array of shape (n, 2), or raise.

    Centralized so every public function rejects malformed input the same
    way — a shape mismatch here usually means the caller swapped (dx, dz)
    columns for rows, which would silently corrupt the physics.
    """
    if n < 1:
        raise ValueError(f"need at least one element, got n={n}")
    if d <= 0.0 or lam <= 0.0:
        raise ValueError(f"spacing and wavelength must be positive, got d={d}, lam={lam}")
    err = np.asarray(errors, dtype=float)
    if err.shape != (n, 2):
        raise ValueError(f"errors must have shape ({n}, 2) = (element, [dx, dz]), got {err.shape}")
    if not np.all(np.isfinite(err)):
        raise ValueError("errors contain non-finite values")
    return err


def zero_errors(n: int) -> np.ndarray:
    """Placement errors of a perfectly built array: shape (n, 2) of zeros."""
    if n < 1:
        raise ValueError(f"need at least one element, got n={n}")
    return np.zeros((n, 2))


# ---------------------------------------------------------------------------
# Array factor and derived figures of merit
# ---------------------------------------------------------------------------


def array_factor(
    theta_grid: np.ndarray | float,
    errors: object,
    n: int,
    d: float,
    lam: float,
) -> np.ndarray:
    """Complex array factor AF(theta), normalized by N.

    Args:
        theta_grid: angle(s) from broadside, radians (scalar or array).
        errors: per-element placement errors, shape (n, 2) columns (dx, dz).
        n: element count; d: nominal spacing; lam: wavelength (same units as d).

    Returns:
        Complex ndarray with the same shape as ``np.asarray(theta_grid)``.
        For the error-free array AF(0) = 1 exactly (every term is e^{j0}).
    """
    err = _validated_errors(errors, n, d, lam)
    k = 2.0 * math.pi / lam
    theta = np.asarray(theta_grid, dtype=float)
    flat = np.atleast_1d(theta).reshape(-1)

    x = np.arange(n) * d + err[:, 0]  # actual positions along the array axis
    z = err[:, 1]  # boresight displacement
    # (len(theta), n) phase matrix: rows are angles, columns are elements.
    phase = k * (np.outer(np.sin(flat), x) + np.outer(np.cos(flat), z))
    af = np.exp(1j * phase).sum(axis=1) / n
    return af.reshape(theta.shape)


def gain_loss_db(errors: object, n: int, d: float, lam: float) -> float:
    """Broadside gain loss in dB caused by placement errors.

    Defined as -20*log10(|AF(0; errors)| / |AF(0; no errors)|). The ideal
    denominator is exactly 1 (uniform in-phase sum normalized by N), so
    this reduces to -20*log10(|AF(0; errors)|). Note the factor 20, not
    10: gain is a *power* quantity, G proportional to |AF|^2, so the dB
    loss is -10*log10(|AF|^2) = -20*log10(|AF|). At broadside only the
    dz (boresight) errors contribute — see the module docstring.

    Returns +inf for a fully destructive error pattern (|AF(0)| = 0).
    """
    af0 = array_factor(0.0, errors, n, d, lam)
    amp = float(np.abs(af0))
    if amp <= 0.0:
        return math.inf
    return -20.0 * math.log10(amp)


def pointing_shift(
    errors: object,
    n: int,
    d: float,
    lam: float,
    *,
    num_points: int = 9001,
    span: float = math.pi / 2,
) -> float:
    """Beam pointing shift: argmax of |AF| on a fine symmetric theta grid.

    For the error-free broadside array the peak sits at theta = 0; placement
    errors (notably a systematic dz gradient along the array, which tilts
    the effective aperture plane) move it. A linear gradient dz_i = c * x_i
    steers the peak to theta = -arctan(c): the elements are cophased where
    sin(theta) + c*cos(theta) = 0. Resolution is span*2/(num_points-1)
    radians; ``num_points`` must be odd so the grid contains theta = 0
    exactly and the ideal array reports a shift of exactly 0.0.
    """
    if num_points < 3 or num_points % 2 == 0:
        raise ValueError(f"num_points must be odd and >= 3, got {num_points}")
    if not 0.0 < span <= math.pi / 2:
        raise ValueError(f"span must be in (0, pi/2], got {span}")
    # Integer-offset construction instead of linspace: the centre sample is
    # *exactly* 0.0 (linspace leaves a ~1e-16 residual there), so the ideal
    # array reports a pointing shift of exactly zero.
    offsets = np.arange(num_points) - num_points // 2
    grid = offsets * (2.0 * span / (num_points - 1))
    mag = np.abs(array_factor(grid, errors, n, d, lam))
    return float(grid[int(np.argmax(mag))])


# ---------------------------------------------------------------------------
# Analytic small-error laws (anchors for Monte Carlo and the sigma sweep)
# ---------------------------------------------------------------------------


def ruze_loss_db(sigma_z: float, n: int, lam: float) -> float:
    """Expected broadside gain loss for i.i.d. Gaussian dz ~ N(0, sigma_z^2).

    Exact for Gaussian phase errors (no small-angle approximation):

        E[|AF(0)|^2] = 1/N + (1 - 1/N) * exp(-(k*sigma_z)^2)

    (derivation in the module docstring), reported as
    -10*log10(E[|AF|^2]) — the dB loss of the *ensemble-mean power*,
    which is what a Monte Carlo power average converges to. The 1/N
    floor is the incoherent residual: even fully randomized phases
    leave N power-summed contributions out of the N^2 coherent maximum.
    """
    if n < 1:
        raise ValueError(f"need at least one element, got n={n}")
    if lam <= 0.0 or sigma_z < 0.0:
        raise ValueError(f"need lam > 0 and sigma_z >= 0, got lam={lam}, sigma_z={sigma_z}")
    k = 2.0 * math.pi / lam
    mean_power = 1.0 / n + (1.0 - 1.0 / n) * math.exp(-((k * sigma_z) ** 2))
    return -10.0 * math.log10(mean_power)


def quadratic_loss_db(sigma_z: float, n: int, lam: float) -> float:
    """Quadratic small-error form of `ruze_loss_db`.

    From E[|AF|^2] ~ 1 - (1 - 1/N)*(k*sigma_z)^2 and -10*log10(1-x) ~
    (10/ln 10)*x for small x:

        loss_dB ~ (10/ln 10) * (1 - 1/N) * (k*sigma_z)^2.

    As N -> inf this is the textbook |AF|^2 ~ 1 - (k*sigma_z)^2 law;
    the finite-N factor (1 - 1/N) appears because the N sample errors
    share a common (random) mean phase that costs no gain.
    """
    if n < 1:
        raise ValueError(f"need at least one element, got n={n}")
    if lam <= 0.0 or sigma_z < 0.0:
        raise ValueError(f"need lam > 0 and sigma_z >= 0, got lam={lam}, sigma_z={sigma_z}")
    k = 2.0 * math.pi / lam
    return (10.0 / math.log(10.0)) * (1.0 - 1.0 / n) * (k * sigma_z) ** 2
