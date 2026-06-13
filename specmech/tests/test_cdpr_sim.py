"""Unit tests for the closed-loop simulator, wind model, and Stewart stage.

The Stewart budget tests run on a HAND-BUILT SimResult with two timesteps
whose RMS values are computable on paper — the budget arithmetic is pinned
to numbers, not to the code under test.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from specmech.cdpr.geometry import CdprGeometry
from specmech.cdpr.simulate import SimResult, WindModel, make_feed_scan_trajectory, simulate
from specmech.cdpr.stewart import StewartStage, error_budget

HOVER = np.array([0.0, 0.0, 1.0])


def _hover_trajectory(_t: float) -> np.ndarray:
    return HOVER.copy()


class HoverSimTest(unittest.TestCase):
    """Zero wind + constant target: the cabin must not drift past 1 mm."""

    def setUp(self) -> None:
        self.result = simulate(
            CdprGeometry(),
            _hover_trajectory,
            duration=2.0,
            rng=np.random.default_rng(0),
            wind=WindModel(rms=0.0),
        )

    def test_stays_within_one_millimetre(self) -> None:
        errors = np.linalg.norm(self.result.positions - self.result.targets, axis=1)
        self.assertLess(float(np.max(errors)), 1e-3)

    def test_all_steps_feasible(self) -> None:
        self.assertTrue(bool(np.all(self.result.feasible)))

    def test_tensions_positive_and_bounded(self) -> None:
        self.assertTrue(np.all(self.result.tensions >= 5.0))
        self.assertTrue(np.all(self.result.tensions <= 200.0))


class WindyTrackingTest(unittest.TestCase):
    """Default 2 N RMS gusts: error stays bounded, run is finite throughout."""

    def setUp(self) -> None:
        self.result = simulate(
            CdprGeometry(),
            make_feed_scan_trajectory(),
            duration=6.0,
            rng=np.random.default_rng(42),
        )

    def test_error_bounded(self) -> None:
        errors = np.linalg.norm(self.result.positions - self.result.targets, axis=1)
        self.assertLess(float(np.max(errors)), 0.15)

    def test_everything_finite(self) -> None:
        for name in ("times", "positions", "targets", "tensions"):
            with self.subTest(field=name):
                self.assertTrue(np.all(np.isfinite(getattr(self.result, name))))

    def test_result_shapes_consistent(self) -> None:
        n = self.result.times.shape[0]
        self.assertEqual(self.result.positions.shape, (n, 3))
        self.assertEqual(self.result.targets.shape, (n, 3))
        self.assertEqual(self.result.tensions.shape, (n, 6))
        self.assertEqual(self.result.feasible.shape, (n,))


class DeterminismTest(unittest.TestCase):
    """Same seed => bit-identical runs (all randomness flows through rng)."""

    def _run(self) -> SimResult:
        return simulate(
            CdprGeometry(),
            make_feed_scan_trajectory(),
            duration=3.0,
            rng=np.random.default_rng(7),
        )

    def test_same_seed_identical(self) -> None:
        first, second = self._run(), self._run()
        np.testing.assert_array_equal(first.positions, second.positions)
        np.testing.assert_array_equal(first.tensions, second.tensions)
        np.testing.assert_array_equal(first.feasible, second.feasible)


class WindModelTest(unittest.TestCase):
    """OU gusts: horizontal only, zero when rms=0, exact discretisation decay."""

    def test_calm_model_stays_zero(self) -> None:
        wind = WindModel(rms=0.0)
        state = np.zeros(3)
        rng = np.random.default_rng(1)
        for _ in range(10):
            state = wind.step(state, 0.01, rng)
        np.testing.assert_array_equal(state, np.zeros(3))

    def test_vertical_component_always_zero(self) -> None:
        wind = WindModel()
        state = np.zeros(3)
        rng = np.random.default_rng(2)
        for _ in range(100):
            state = wind.step(state, 0.01, rng)
            self.assertEqual(state[2], 0.0)

    def test_deterministic_decay_without_noise(self) -> None:
        """With rms=0 a nonzero state decays by exactly exp(-theta dt)."""
        wind = WindModel(theta=1.5, rms=0.0)
        state = np.array([4.0, -2.0, 0.0])
        out = wind.step(state, 0.1, np.random.default_rng(3))
        np.testing.assert_allclose(out[:2], state[:2] * math.exp(-0.15), atol=1e-15)


class StewartClippingTest(unittest.TestCase):
    """Per-axis stroke clipping, checked against hand arithmetic."""

    def setUp(self) -> None:
        self.stage = StewartStage(stroke=0.05)

    def test_saturating_axis_splits_correctly(self) -> None:
        correction, remaining = self.stage.correct(np.array([0.08, -0.02, 0.0]))
        np.testing.assert_allclose(correction, [0.05, -0.02, 0.0], atol=1e-15)
        np.testing.assert_allclose(remaining, [0.03, 0.0, 0.0], atol=1e-15)

    def test_within_stroke_fully_corrected(self) -> None:
        residual = np.array([0.01, -0.04, 0.02])
        correction, remaining = self.stage.correct(residual)
        np.testing.assert_allclose(correction, residual, atol=1e-15)
        np.testing.assert_allclose(remaining, np.zeros(3), atol=1e-15)

    def test_input_not_mutated(self) -> None:
        residual = np.array([0.08, 0.0, 0.0])
        self.stage.correct(residual)
        np.testing.assert_array_equal(residual, np.array([0.08, 0.0, 0.0]))

    def test_negative_stroke_rejected(self) -> None:
        with self.assertRaises(ValueError):
            StewartStage(stroke=-0.01)


class ErrorBudgetTest(unittest.TestCase):
    """Budget arithmetic on a hand-built two-step SimResult.

    Errors are (0.03,0,0) then (0.09,0,0) with stroke 0.05:
      coarse_rms = sqrt((0.03^2 + 0.09^2)/2) = sqrt(0.0045)
      remaining  = 0 and 0.04  => fine_rms = sqrt(0.0008)
      saturation = 1 of 2 steps = 0.5
    """

    def setUp(self) -> None:
        self.result = SimResult(
            times=np.array([0.0, 0.01]),
            positions=np.array([[0.03, 0.0, 1.0], [0.09, 0.0, 1.0]]),
            targets=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
            tensions=np.zeros((2, 6)),
            feasible=np.array([True, True]),
        )
        self.budget = error_budget(self.result, StewartStage(stroke=0.05))

    def test_coarse_rms(self) -> None:
        self.assertAlmostEqual(self.budget.coarse_rms, math.sqrt(0.0045), places=12)

    def test_fine_rms(self) -> None:
        self.assertAlmostEqual(self.budget.fine_rms, math.sqrt(0.0008), places=12)

    def test_saturation_fraction(self) -> None:
        self.assertAlmostEqual(self.budget.saturation_fraction, 0.5, places=12)

    def test_generous_stroke_removes_everything(self) -> None:
        budget = error_budget(self.result, StewartStage(stroke=0.5))
        self.assertEqual(budget.fine_rms, 0.0)
        self.assertEqual(budget.saturation_fraction, 0.0)


if __name__ == "__main__":
    unittest.main()
