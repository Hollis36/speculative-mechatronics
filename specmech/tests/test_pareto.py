"""Unit tests for aggregation and the Pareto front extraction."""

from __future__ import annotations

import unittest

from specmech.cognition.pareto import PolicySummary, aggregate, pareto_front
from specmech.cognition.replay import EpisodeRecord


def _record(ttc: float, wrong: bool, regret: float) -> EpisodeRecord:
    """Minimal record with only the fields aggregation reads varied."""
    return EpisodeRecord(
        text="t",
        preflight_action="pick:red",
        true_action="pick:red",
        agree=not wrong,
        commit_time_s=0.01,
        committed_wrong=wrong,
        undo_cost_s=0.0,
        time_to_correct_motion_s=ttc,
        completion_s=ttc + 4.0,
        regret_s=regret,
    )


def _summary(label: str, ttc: float, err: float) -> PolicySummary:
    return PolicySummary(
        label=label,
        mean_time_to_correct_motion_s=ttc,
        erroneous_commitment_rate=err,
        mean_regret_s=0.0,
        n_episodes=10,
    )


class AggregateTest(unittest.TestCase):
    def test_hand_computed_means(self) -> None:
        records = (
            _record(ttc=1.0, wrong=False, regret=0.5),
            _record(ttc=3.0, wrong=True, regret=1.5),
        )
        s = aggregate(records, label="demo")
        self.assertEqual(s.label, "demo")
        self.assertEqual(s.n_episodes, 2)
        self.assertAlmostEqual(s.mean_time_to_correct_motion_s, 2.0)
        self.assertAlmostEqual(s.erroneous_commitment_rate, 0.5)
        self.assertAlmostEqual(s.mean_regret_s, 1.0)

    def test_zero_error_rate(self) -> None:
        s = aggregate((_record(1.0, False, 0.0),))
        self.assertEqual(s.erroneous_commitment_rate, 0.0)

    def test_empty_records_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate(())


class ParetoFrontTest(unittest.TestCase):
    """Synthetic points with a known answer."""

    def test_known_front(self) -> None:
        a = _summary("a", ttc=1.0, err=0.5)
        b = _summary("b", ttc=2.0, err=0.1)
        c = _summary("c", ttc=3.0, err=0.0)
        d = _summary("d", ttc=2.5, err=0.2)  # dominated by b
        front = pareto_front((a, b, c, d))
        self.assertEqual([s.label for s in front], ["a", "b", "c"])

    def test_single_point_is_its_own_front(self) -> None:
        a = _summary("a", ttc=1.0, err=0.5)
        self.assertEqual(pareto_front((a,)), (a,))

    def test_strictly_dominated_point_removed(self) -> None:
        a = _summary("a", ttc=1.0, err=0.1)
        b = _summary("b", ttc=2.0, err=0.2)  # worse in both
        self.assertEqual([s.label for s in pareto_front((a, b))], ["a"])

    def test_duplicate_points_both_survive(self) -> None:
        """Equal objectives dominate nothing — no arbitrary eviction."""
        a = _summary("a", ttc=1.0, err=0.1)
        b = _summary("b", ttc=1.0, err=0.1)
        front = pareto_front((a, b))
        self.assertEqual(len(front), 2)

    def test_tie_in_one_objective(self) -> None:
        # Same ttc, worse error => dominated.
        a = _summary("a", ttc=1.0, err=0.1)
        b = _summary("b", ttc=1.0, err=0.3)
        self.assertEqual([s.label for s in pareto_front((a, b))], ["a"])

    def test_front_sorted_by_latency(self) -> None:
        a = _summary("a", ttc=3.0, err=0.0)
        b = _summary("b", ttc=1.0, err=0.5)
        c = _summary("c", ttc=2.0, err=0.1)
        self.assertEqual([s.label for s in pareto_front((a, b, c))], ["b", "c", "a"])


if __name__ == "__main__":
    unittest.main()
