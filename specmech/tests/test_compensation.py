"""Unit tests for `specmech.emcoupling.compensation`.

The loop's contract is behavioural, so the tests pin down its invariants:
the loss trace is monotone non-increasing (verify-before-commit), the
loop terminates within budget, the worst |dz| element is the re-grasp
target, and a seed fully determines the campaign.
"""

from __future__ import annotations

import dataclasses
import unittest

import numpy as np

from specmech.emcoupling import array_factor as afm
from specmech.emcoupling import compensation as comp

LAM = 0.030
D = LAM / 2


def _config(**overrides: object) -> comp.CompensationConfig:
    """Baseline campaign; tests override single fields to probe behaviour."""
    base: dict = {
        "n": 8,
        "d": D,
        "lam": LAM,
        "sigma_place": 3e-3,
        "sigma_regrasp": 0.8e-3,
        "threshold_db": 0.3,
        "max_iterations": 20,
    }
    return comp.CompensationConfig(**{**base, **overrides})


class ConfigValidationTest(unittest.TestCase):
    def test_regrasp_must_beat_placement_precision(self) -> None:
        """sigma_regrasp >= sigma_place would make the loop a random walk
        with no convergence guarantee — rejected outright."""
        with self.assertRaises(ValueError):
            _config(sigma_regrasp=3e-3)  # equal
        with self.assertRaises(ValueError):
            _config(sigma_regrasp=5e-3)  # worse
        with self.assertRaises(ValueError):
            _config(sigma_regrasp=-1e-3)  # negative

    def test_rejects_degenerate_geometry_and_budget(self) -> None:
        with self.assertRaises(ValueError):
            _config(n=0)
        with self.assertRaises(ValueError):
            _config(d=0.0)
        with self.assertRaises(ValueError):
            _config(lam=-LAM)
        with self.assertRaises(ValueError):
            _config(sigma_place=0.0)
        with self.assertRaises(ValueError):
            _config(threshold_db=-0.1)
        with self.assertRaises(ValueError):
            _config(max_iterations=-1)


class TrivialCampaignTest(unittest.TestCase):
    def test_already_within_spec_means_no_regrasp(self) -> None:
        out = comp.run_compensation(_config(threshold_db=99.0), np.random.default_rng(0))
        self.assertEqual(out.trace, ())
        self.assertTrue(out.converged)
        self.assertEqual(out.initial_errors, out.final_errors)
        self.assertEqual(out.initial_loss_db, out.final_loss_db)

    def test_zero_budget_terminates_unconverged(self) -> None:
        out = comp.run_compensation(
            _config(threshold_db=0.0, max_iterations=0), np.random.default_rng(1)
        )
        self.assertEqual(out.trace, ())
        self.assertFalse(out.converged)


class LoopInvariantsTest(unittest.TestCase):
    def test_loss_trace_monotone_non_increasing_and_terminates(self) -> None:
        """Across many seeds: the dB loss path never rises, the chain of
        before/after losses is gapless, the budget bounds the trace, and
        `converged` is exactly 'final loss within spec'."""
        cfg = _config(threshold_db=0.2, max_iterations=25)
        for seed in range(10):
            with self.subTest(seed=seed):
                out = comp.run_compensation(cfg, np.random.default_rng(seed))
                self.assertLessEqual(len(out.trace), cfg.max_iterations)

                losses = [out.initial_loss_db] + [s.loss_after_db for s in out.trace]
                for before, after in zip(losses[:-1], losses[1:], strict=True):
                    self.assertLessEqual(after, before)
                for step, prev_loss in zip(out.trace, losses[:-1], strict=True):
                    self.assertEqual(step.loss_before_db, prev_loss)

                self.assertEqual(out.final_loss_db, losses[-1])
                self.assertEqual(out.converged, out.final_loss_db <= cfg.threshold_db)
                if not out.converged:
                    self.assertEqual(len(out.trace), cfg.max_iterations)

    def test_rejected_regrasp_keeps_previous_loss(self) -> None:
        cfg = _config(threshold_db=0.0, max_iterations=40)
        for seed in range(6):
            out = comp.run_compensation(cfg, np.random.default_rng(seed))
            for step in out.trace:
                if not step.accepted:
                    self.assertEqual(step.loss_after_db, step.loss_before_db)


class WorstElementTest(unittest.TestCase):
    def test_first_regrasp_targets_largest_dz(self) -> None:
        """At broadside only dz matters, so the worst block is the largest
        |dz| — not the largest total displacement."""
        out = comp.run_compensation(_config(threshold_db=0.01), np.random.default_rng(2))
        self.assertGreater(len(out.trace), 0)
        dz = np.abs(np.asarray(out.initial_errors)[:, 1])
        self.assertEqual(out.trace[0].worst_element, int(np.argmax(dz)))


class ConsistencyTest(unittest.TestCase):
    def test_losses_recompute_from_recorded_errors(self) -> None:
        cfg = _config()
        out = comp.run_compensation(cfg, np.random.default_rng(5))
        recomputed_initial = afm.gain_loss_db(
            np.asarray(out.initial_errors), cfg.n, cfg.d, cfg.lam
        )
        recomputed_final = afm.gain_loss_db(np.asarray(out.final_errors), cfg.n, cfg.d, cfg.lam)
        self.assertAlmostEqual(out.initial_loss_db, recomputed_initial, places=12)
        self.assertAlmostEqual(out.final_loss_db, recomputed_final, places=12)


class DeterminismTest(unittest.TestCase):
    def test_same_seed_same_campaign(self) -> None:
        cfg = _config()
        first = comp.run_compensation(cfg, np.random.default_rng(123))
        second = comp.run_compensation(cfg, np.random.default_rng(123))
        self.assertEqual(first, second)  # frozen dataclasses compare by value

    def test_different_seeds_differ(self) -> None:
        cfg = _config()
        first = comp.run_compensation(cfg, np.random.default_rng(123))
        second = comp.run_compensation(cfg, np.random.default_rng(124))
        self.assertNotEqual(first.initial_errors, second.initial_errors)


class ImmutabilityTest(unittest.TestCase):
    def test_records_are_frozen(self) -> None:
        out = comp.run_compensation(_config(), np.random.default_rng(0))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            out.final_loss_db = 0.0  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            out.config.n = 99  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
