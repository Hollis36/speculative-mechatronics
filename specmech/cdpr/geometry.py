"""FAST-inspired cable-robot geometry: tower anchors and structure matrix.

The Five-hundred-meter Aperture Spherical Telescope (FAST) suspends its
feed cabin from six cables anchored to towers around the dish rim; gravity
pre-tensions the cable set so every cable can stay taut while only PULLING.
We reproduce that arrangement at classroom scale: six anchors evenly spaced
on a circle (default radius 3.0 m at height 2.5 m) above a cabin workspace
near (0, 0, 1.0).

Coordinate frame: z up, gravity along -z. This matters for tensionability —
the cabin hangs BELOW the anchor ring, so its weight is the wrench that
keeps all six cables loaded; without gravity a pull-only 3x6 cable set
could not resist a downward force.

Why a point mass: the real FAST cabin is a 6-DOF rigid body whose
orientation is cable-controlled too. A 3-DOF point-mass cabin keeps the
structure matrix 3x6 (redundancy 3) and the tension-allocation story crisp;
the full 6-DOF rigid cabin with 8+ cables is roadmap (design spec §9).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Cables shorter than this are treated as a degenerate configuration (the
# cabin sitting ON an anchor) — the unit vector is undefined there.
_MIN_CABLE_LENGTH = 1e-9


@dataclass(frozen=True)
class CdprGeometry:
    """Anchor layout of the six-cable parallel feed cabin.

    Attributes:
        radius: circle radius of the tower anchors (m).
        height: common z of all anchors (m).
        num_cables: number of cables/anchors (regular polygon spacing).
    """

    radius: float = 3.0
    height: float = 2.5
    num_cables: int = 6

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError(f"radius must be positive, got {self.radius}")
        if self.num_cables < 3:
            raise ValueError(f"need at least 3 cables for a 3-DOF cabin, got {self.num_cables}")

    # ------------------------------------------------------------ layout

    def anchors(self) -> np.ndarray:
        """(num_cables, 3) anchor points, evenly spaced on the tower circle.

        Anchor i sits at angle 2*pi*i/num_cables; a fresh array is returned
        on every call so callers can never corrupt the geometry.
        """
        angles = 2.0 * np.pi * np.arange(self.num_cables) / self.num_cables
        return np.column_stack(
            (
                self.radius * np.cos(angles),
                self.radius * np.sin(angles),
                np.full(self.num_cables, self.height),
            )
        )

    # ------------------------------------------------- cabin-dependent maps

    def cable_lengths(self, p: np.ndarray) -> np.ndarray:
        """(num_cables,) straight-line cable lengths from cabin position `p`.

        Cables are modelled as massless and sag-free (FAST's catenary sag is
        a real effect but irrelevant at 3 m scale).
        """
        pos = self._validated_position(p)
        return np.linalg.norm(self.anchors() - pos, axis=1)

    def structure_matrix(self, p: np.ndarray) -> np.ndarray:
        """3 x num_cables matrix A of UNIT vectors from cabin `p` toward anchors.

        Column i is the direction cable i pulls the cabin, so for tensions
        t >= 0 the net cable force ON the cabin is `A @ t`. Keeping columns
        unit-length means tensions are directly in newtons — the allocation
        QP bounds (t_min, t_max) then map onto real winch limits.

        Raises ValueError if the cabin coincides with an anchor (unit vector
        undefined) — better to fail loudly than feed NaN to the solver.
        """
        pos = self._validated_position(p)
        offsets = self.anchors() - pos          # (n, 3) cabin -> anchor
        lengths = np.linalg.norm(offsets, axis=1)
        if np.any(lengths < _MIN_CABLE_LENGTH):
            raise ValueError(f"cabin position {pos} coincides with an anchor")
        return (offsets / lengths[:, None]).T   # (3, n)

    # ------------------------------------------------------------ helpers

    @staticmethod
    def _validated_position(p: np.ndarray) -> np.ndarray:
        """Coerce `p` to a float (3,) array without mutating the caller's copy."""
        pos = np.asarray(p, dtype=float)
        if pos.shape != (3,):
            raise ValueError(f"cabin position must have shape (3,), got {pos.shape}")
        if not np.all(np.isfinite(pos)):
            raise ValueError(f"cabin position must be finite, got {pos}")
        return pos
