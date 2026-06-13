"""Unit tests for the per-action cost table and regret arithmetic."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from specmech.cognition.costs import (
    ActionCost,
    Reversibility,
    assumed_costs,
    episode_regret_s,
    from_json,
    oracle_completion_s,
    scale_undo,
)


class AssumedTableTest(unittest.TestCase):
    """The documented ASSUMED defaults encode the reversibility story."""

    def test_reversibility_classes(self) -> None:
        table = assumed_costs()
        self.assertEqual(table.mode, "assumed")
        for action in ("pick", "grab", "home", "drive"):
            self.assertIs(table.lookup(action).reversibility, Reversibility.REVERSIBLE)
        for action in ("place", "put"):
            self.assertIs(table.lookup(action).reversibility, Reversibility.SEMI_REVERSIBLE)
        self.assertIs(table.lookup("stack").reversibility, Reversibility.IRREVERSIBLE)

    def test_reversible_actions_have_full_prefix(self) -> None:
        """REVERSIBLE => the whole plan may run speculatively (prefix == duration)."""
        table = assumed_costs()
        for action in ("pick", "grab", "home", "drive", "wave", "point", "bow", "dance"):
            cost = table.lookup(action)
            self.assertEqual(cost.prefix_s, cost.duration_s, action)

    def test_irreversible_actions_hold_back_a_suffix(self) -> None:
        table = assumed_costs()
        for action in ("place", "put", "stack"):
            cost = table.lookup(action)
            self.assertGreater(cost.suffix_s, 0.0, action)

    def test_stack_undo_dominates_reversible_undo(self) -> None:
        """The whole study premise: toppling a tower costs more than driving back."""
        table = assumed_costs()
        self.assertGreater(table.lookup("stack").undo_s, table.lookup("drive").undo_s)
        self.assertGreater(table.lookup("stack").undo_s, table.lookup("pick").undo_s)

    def test_unknown_is_a_free_noop(self) -> None:
        cost = assumed_costs().lookup("unknown")
        self.assertEqual((cost.duration_s, cost.undo_s, cost.prefix_s), (0.0, 0.0, 0.0))

    def test_lookup_accepts_signatures_and_falls_back(self) -> None:
        table = assumed_costs()
        self.assertEqual(table.lookup("stack:red+green+blue").action, "stack")
        self.assertEqual(table.lookup("never-heard-of-it").action, "unknown")


class ActionCostValidationTest(unittest.TestCase):
    def test_prefix_longer_than_duration_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ActionCost("x", Reversibility.REVERSIBLE, duration_s=2.0, undo_s=0.0, prefix_s=3.0)

    def test_negative_costs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ActionCost("x", Reversibility.REVERSIBLE, duration_s=-1.0, undo_s=0.0, prefix_s=0.0)
        with self.assertRaises(ValueError):
            ActionCost("x", Reversibility.REVERSIBLE, duration_s=1.0, undo_s=-0.5, prefix_s=1.0)


class FromJsonTest(unittest.TestCase):
    """MEASURED mode: future Newton-measured tables load through one path."""

    def test_round_trip(self) -> None:
        payload = {
            "mode": "measured",
            "actions": {
                "pick": {
                    "reversibility": "reversible",
                    "duration_s": 3.7,
                    "undo_s": 1.9,
                    "prefix_s": 3.7,
                },
                "stack": {
                    "reversibility": "irreversible",
                    "duration_s": 11.2,
                    "undo_s": 14.5,
                    "prefix_s": 3.1,
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "measured.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            table = from_json(path)
        self.assertEqual(table.mode, "measured")
        self.assertAlmostEqual(table.lookup("pick").duration_s, 3.7)
        self.assertAlmostEqual(table.lookup("stack").undo_s, 14.5)
        # `unknown` fallback is synthesized so lookup stays a total function.
        self.assertEqual(table.lookup("gibberish").action, "unknown")

    def test_invalid_spec_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"actions": {"pick": {"duration_s": 1.0}}}),
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                from_json(path)

    def test_non_object_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
            with self.assertRaises(ValueError):
                from_json(path)


class ScaleUndoTest(unittest.TestCase):
    def test_scaling_doubles_undo_only(self) -> None:
        base = assumed_costs()
        doubled = scale_undo(base, 2.0)
        self.assertAlmostEqual(doubled.lookup("stack").undo_s, 18.0)
        self.assertAlmostEqual(doubled.lookup("stack").duration_s, 12.0)
        self.assertAlmostEqual(doubled.lookup("stack").prefix_s, 4.0)

    def test_original_table_is_not_mutated(self) -> None:
        base = assumed_costs()
        scale_undo(base, 2.0)
        self.assertAlmostEqual(base.lookup("stack").undo_s, 9.0)

    def test_negative_factor_rejected(self) -> None:
        with self.assertRaises(ValueError):
            scale_undo(assumed_costs(), -1.0)


class RegretArithmeticTest(unittest.TestCase):
    def test_oracle_completion(self) -> None:
        table = assumed_costs()
        # Oracle commits the correct action at preflight time (1 ms).
        self.assertAlmostEqual(oracle_completion_s("pick:red", table), 4.001)
        self.assertAlmostEqual(oracle_completion_s("stack", table), 12.001)

    def test_episode_regret(self) -> None:
        self.assertAlmostEqual(episode_regret_s(6.0, 4.001), 1.999)
        self.assertAlmostEqual(episode_regret_s(4.001, 4.001), 0.0)


if __name__ == "__main__":
    unittest.main()
