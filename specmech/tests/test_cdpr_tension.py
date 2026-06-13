"""Unit tests for positive-tension allocation.

The analytic anchor: static hover at the symmetric workspace center. With
the cabin at (0,0,1) under default geometry, every cable's unit vector has
z-component uz = 1.5/sqrt(11.25); by symmetry the QP solution is six equal
tensions t* = m*g / (6*uz), computable by hand — so the tests can pin the
solver to physics instead of to itself.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from specmech.cdpr.geometry import CdprGeometry
from specmech.cdpr.tension import allocate

MASS = 5.0
GRAVITY = 9.81
CENTER = np.array([0.0, 0.0, 1.0])
# Cables must push the cabin's weight UP: A t = -m g_vec = (0, 0, +mg).
HOVER_WRENCH = np.array([0.0, 0.0, MASS * GRAVITY])


def _hover_setup() -> tuple[np.ndarray, np.ndarray]:
    geo = CdprGeometry()
    a = geo.structure_matrix(CENTER)
    return a, HOVER_WRENCH


class HoverAllocationTest(unittest.TestCase):
    """Static hover at the center: feasible, exact, symmetric, analytic."""

    def setUp(self) -> None:
        self.a, self.w = _hover_setup()
        self.sol = allocate(self.a, self.w)

    def test_feasible_and_exact(self) -> None:
        self.assertTrue(self.sol.feasible)
        np.testing.assert_allclose(self.a @ self.sol.tensions, self.w, atol=1e-6)
        self.assertLess(self.sol.residual, 1e-6)

    def test_within_bounds(self) -> None:
        self.assertTrue(np.all(self.sol.tensions >= 5.0))
        self.assertTrue(np.all(self.sol.tensions <= 200.0))

    def test_symmetric(self) -> None:
        """Symmetric geometry + symmetric wrench => six equal tensions."""
        np.testing.assert_allclose(self.sol.tensions, self.sol.tensions[0], atol=1e-9)

    def test_analytic_value(self) -> None:
        """t* = m g / (6 uz) with uz = 1.5/sqrt(3^2 + 1.5^2) — hand-checkable."""
        uz = 1.5 / math.sqrt(3.0**2 + 1.5**2)
        expected = MASS * GRAVITY / (6.0 * uz)
        np.testing.assert_allclose(self.sol.tensions, expected, atol=1e-9)

    def test_pulling_only(self) -> None:
        """No negative tension ever — cables cannot push."""
        self.assertTrue(np.all(self.sol.tensions >= 0.0))


class InfeasibleWrenchTest(unittest.TestCase):
    """A wrench outside the feasible cone must be reported, not raised."""

    def setUp(self) -> None:
        self.a, _ = _hover_setup()
        # Max achievable |Fx| with t_max=200 is ~349 N (sum of favorable
        # horizontal components); 2000 N sideways is far outside the cone.
        self.w = np.array([2000.0, 0.0, MASS * GRAVITY])
        self.sol = allocate(self.a, self.w)

    def test_flagged_infeasible_with_residual(self) -> None:
        self.assertFalse(self.sol.feasible)
        self.assertGreater(self.sol.residual, 1.0)

    def test_best_effort_tensions_still_valid(self) -> None:
        """Even infeasible answers must be physically realisable tensions."""
        self.assertTrue(np.all(np.isfinite(self.sol.tensions)))
        self.assertTrue(np.all(self.sol.tensions >= 5.0))
        self.assertTrue(np.all(self.sol.tensions <= 200.0))

    def test_residual_is_unmet_force(self) -> None:
        """The reported residual must equal ||A t - w|| of the returned t."""
        self.assertAlmostEqual(
            self.sol.residual, float(np.linalg.norm(self.a @ self.sol.tensions - self.w)), places=9
        )


class AllocationBehaviourTest(unittest.TestCase):
    """Determinism, custom references, and input validation."""

    def setUp(self) -> None:
        self.a, self.w = _hover_setup()

    def test_deterministic(self) -> None:
        first = allocate(self.a, self.w)
        second = allocate(self.a, self.w)
        np.testing.assert_array_equal(first.tensions, second.tensions)
        self.assertEqual(first.feasible, second.feasible)
        self.assertEqual(first.residual, second.residual)

    def test_custom_t_ref_still_meets_wrench(self) -> None:
        sol = allocate(self.a, self.w, t_ref=np.full(6, 20.0))
        self.assertTrue(sol.feasible)
        np.testing.assert_allclose(self.a @ sol.tensions, self.w, atol=1e-6)

    def test_off_center_wrench_feasible(self) -> None:
        """A moderate lateral wrench inside the cone stays feasible and bounded."""
        sol = allocate(self.a, np.array([20.0, -10.0, MASS * GRAVITY]))
        self.assertTrue(sol.feasible)
        self.assertTrue(np.all(sol.tensions >= 5.0))
        self.assertTrue(np.all(sol.tensions <= 200.0))

    def test_negative_t_min_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate(self.a, self.w, t_min=-1.0)

    def test_bad_wrench_shape_rejected(self) -> None:
        with self.assertRaises(ValueError):
            allocate(self.a, np.zeros(2))


if __name__ == "__main__":
    unittest.main()
