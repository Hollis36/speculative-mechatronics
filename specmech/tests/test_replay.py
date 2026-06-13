"""Unit tests for the replay engine.

The core anchor is a hand-computable scenario: deterministic latency
(sigma=0) and the ASSUMED cost table give closed-form expected records
that are verified to the third decimal.
"""

from __future__ import annotations

import dataclasses
import math
import unittest
from pathlib import Path

import numpy as np

from specmech.cognition.costs import assumed_costs
from specmech.cognition.latency import LognormalLatency
from specmech.cognition.policies import (
    ConfidenceGated,
    ImmediateFull,
    ReversiblePrefix,
    WaitK,
)
from specmech.cognition.replay import (
    Episode,
    action_signature,
    load_transcripts,
    preflight_parse,
    replay,
)

_DATA = Path(__file__).resolve().parents[2] / "data"
_TABLE = assumed_costs()

# Deterministic latency: sigma=0 collapses the lognormal to exactly 2.0 s,
# so every timeline below is hand-computable.
_L2 = LognormalLatency(mu=math.log(2.0), sigma=0.0)

# Episode 1: clean text, preflight and truth agree ("pick:red", pick=4.0 s).
_E_AGREE = Episode(text="pick red", true_signature="pick:red", source="test")
# Episode 2: "left blue" — both words are in-vocab so fuzzy_snap keeps them,
# but the keyword parser finds no action verb => preflight "unknown" while
# the truth says pick:blue. A genuine semantic disagreement.
_E_DISAGREE = Episode(text="left blue", true_signature="pick:blue", source="test")
# Episode 3: contrived action-class disagreement with expensive undo:
# preflight parses "stack red" as stack:red (irreversible, undo 9.0 s)
# while the labelled truth is place:red (5.0 s).
_E_STACK_WRONG = Episode(text="stack red", true_signature="place:red", source="test")


class SignatureAndPreflightTest(unittest.TestCase):
    def test_action_signature_formats(self) -> None:
        self.assertEqual(action_signature("home", None, None), "home")
        self.assertEqual(action_signature("pick", "red", None), "pick:red")
        self.assertEqual(action_signature("stack", None, ["red", "blue"]), "stack:red+blue")

    def test_preflight_on_clean_text(self) -> None:
        signature, confidence = preflight_parse("pick red")
        self.assertEqual(signature, "pick:red")
        self.assertAlmostEqual(confidence, 1.0, places=12)

    def test_preflight_recovers_known_mishears(self) -> None:
        signature, confidence = preflight_parse("peter ride")
        self.assertEqual(signature, "pick:red")
        self.assertLess(confidence, 1.0)  # heavy correction => lower trust

    def test_preflight_on_unparseable_text(self) -> None:
        signature, _ = preflight_parse("left blue")
        self.assertEqual(signature, "unknown")


class ImmediateFullScenarioTest(unittest.TestCase):
    """Hand-computed 2-episode scenario, verified end-to-end."""

    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.r1, self.r2 = replay((_E_AGREE, _E_DISAGREE), ImmediateFull(), _L2, _TABLE, rng)

    def test_agreeing_episode(self) -> None:
        # Commit at the first grid poll (0.01 s); pick runs 4.0 s.
        self.assertTrue(self.r1.agree)
        self.assertFalse(self.r1.committed_wrong)
        self.assertAlmostEqual(self.r1.commit_time_s, 0.01)
        self.assertAlmostEqual(self.r1.time_to_correct_motion_s, 0.01)
        self.assertAlmostEqual(self.r1.completion_s, 4.01)
        # Oracle finishes at 0.001 + 4.0 => regret is the 9 ms poll lag.
        self.assertAlmostEqual(self.r1.regret_s, 0.009)
        self.assertAlmostEqual(self.r1.undo_cost_s, 0.0)

    def test_disagreeing_episode(self) -> None:
        # Wrong full commit of "unknown" (a free no-op) at 0.01 s; truth
        # seen at 2.0 s; undo(unknown)=0; correct pick runs 4.0 s.
        self.assertFalse(self.r2.agree)
        self.assertTrue(self.r2.committed_wrong)
        self.assertAlmostEqual(self.r2.commit_time_s, 0.01)
        self.assertAlmostEqual(self.r2.time_to_correct_motion_s, 2.0)
        self.assertAlmostEqual(self.r2.completion_s, 6.0)
        self.assertAlmostEqual(self.r2.regret_s, 1.999)

    def test_wrong_commit_with_expensive_undo(self) -> None:
        rng = np.random.default_rng(0)
        (r,) = replay((_E_STACK_WRONG,), ImmediateFull(), _L2, _TABLE, rng)
        self.assertTrue(r.committed_wrong)
        self.assertEqual(r.preflight_action, "stack:red")
        # Truth seen at 2.0 s, full stack undo 9.0 s, then place (5.0 s).
        self.assertAlmostEqual(r.undo_cost_s, 9.0)
        self.assertAlmostEqual(r.time_to_correct_motion_s, 11.0)
        self.assertAlmostEqual(r.completion_s, 16.0)
        self.assertAlmostEqual(r.regret_s, 16.0 - 5.001)


class WaitKScenarioTest(unittest.TestCase):
    def test_wait_past_latency_commits_truth_on_arrival(self) -> None:
        # k=5 > L=2: the LLM verdict short-circuits the wait at t=2.0.
        rng = np.random.default_rng(0)
        r1, r2 = replay((_E_AGREE, _E_DISAGREE), WaitK(5.0), _L2, _TABLE, rng)
        for r in (r1, r2):
            self.assertFalse(r.committed_wrong)
            self.assertAlmostEqual(r.commit_time_s, 2.0)
            self.assertAlmostEqual(r.time_to_correct_motion_s, 2.0)
            self.assertAlmostEqual(r.completion_s, 6.0)
            self.assertAlmostEqual(r.regret_s, 1.999)

    def test_short_wait_still_speculates(self) -> None:
        # k=0.5 < L=2: commits the (wrong) preflight at 0.5 s.
        rng = np.random.default_rng(0)
        (r,) = replay((_E_DISAGREE,), WaitK(0.5), _L2, _TABLE, rng)
        self.assertTrue(r.committed_wrong)
        self.assertAlmostEqual(r.commit_time_s, 0.5)
        self.assertAlmostEqual(r.time_to_correct_motion_s, 2.0)


class ReversiblePrefixScenarioTest(unittest.TestCase):
    def test_fully_reversible_plan_completes_speculatively(self) -> None:
        # pick has prefix == duration: no suffix to hold, so the agreeing
        # episode completes at 0.01 + 4.0 even though L=2.0 (< completion).
        rng = np.random.default_rng(0)
        (r,) = replay((_E_AGREE,), ReversiblePrefix(), _L2, _TABLE, rng)
        self.assertFalse(r.committed_wrong)
        self.assertAlmostEqual(r.commit_time_s, 0.01)
        self.assertAlmostEqual(r.time_to_correct_motion_s, 0.01)
        self.assertAlmostEqual(r.completion_s, 4.01)

    def test_suffix_waits_for_confirmation(self) -> None:
        # place: prefix 3.0, suffix 2.0. With L=9.4 the prefix finishes at
        # 3.01 then holds; suffix starts at 9.4 => completion 11.4.
        episode = Episode(text="place red", true_signature="place:red", source="test")
        model = LognormalLatency(mu=math.log(9.4), sigma=0.0)
        rng = np.random.default_rng(0)
        (r,) = replay((episode,), ReversiblePrefix(), model, _TABLE, rng)
        self.assertFalse(r.committed_wrong)
        self.assertAlmostEqual(r.time_to_correct_motion_s, 0.01)
        self.assertAlmostEqual(r.completion_s, 11.4)
        self.assertAlmostEqual(r.regret_s, 11.4 - 5.001)

    def test_wrong_prefix_pays_symmetric_rewind_not_an_error(self) -> None:
        # stack prefix 4.0; truth seen at 2.0 => executed 1.99 s, rewind
        # 1.99 s, then the correct place (5.0 s). NOT an erroneous
        # commitment: nothing irreversible ran.
        rng = np.random.default_rng(0)
        (r,) = replay((_E_STACK_WRONG,), ReversiblePrefix(), _L2, _TABLE, rng)
        self.assertFalse(r.committed_wrong)
        self.assertAlmostEqual(r.undo_cost_s, 1.99)
        self.assertAlmostEqual(r.time_to_correct_motion_s, 3.99)
        self.assertAlmostEqual(r.completion_s, 8.99)
        self.assertAlmostEqual(r.regret_s, 8.99 - 5.001)


class ConfidenceGatedScenarioTest(unittest.TestCase):
    def test_clean_but_wrong_transcript_fools_the_gate(self) -> None:
        # "left blue" needs no fuzzy correction => confidence 1.0 >= tau,
        # so the gate commits the WRONG parse immediately. Documents that
        # the gate trusts the transcript, not the semantics.
        rng = np.random.default_rng(0)
        (r,) = replay((_E_DISAGREE,), ConfidenceGated(0.9), _L2, _TABLE, rng)
        self.assertTrue(r.committed_wrong)
        self.assertAlmostEqual(r.commit_time_s, 0.01)

    def test_noisy_transcript_waits_for_the_llm(self) -> None:
        episode = Episode(text="peter ride", true_signature="pick:red", source="test")
        rng = np.random.default_rng(0)
        (r,) = replay((episode,), ConfidenceGated(0.9), _L2, _TABLE, rng)
        self.assertFalse(r.committed_wrong)
        self.assertAlmostEqual(r.commit_time_s, 2.0)  # gated until arrival


class EarlyArrivalTest(unittest.TestCase):
    def test_llm_faster_than_first_poll_prevents_speculation(self) -> None:
        # L=5 ms < first poll at 10 ms: even ImmediateFull commits with the
        # truth in hand, so a disagreeing episode is not an error.
        model = LognormalLatency(mu=math.log(0.005), sigma=0.0)
        rng = np.random.default_rng(0)
        (r,) = replay((_E_DISAGREE,), ImmediateFull(), model, _TABLE, rng)
        self.assertFalse(r.committed_wrong)
        self.assertAlmostEqual(r.commit_time_s, 0.01)
        self.assertAlmostEqual(r.completion_s, 0.01 + 4.0)


class DeterminismTest(unittest.TestCase):
    def test_same_seed_identical_records(self) -> None:
        episodes = (_E_AGREE, _E_DISAGREE, _E_STACK_WRONG)
        model = LognormalLatency(mu=math.log(9.4), sigma=0.3)
        a = replay(episodes, WaitK(3.0), model, _TABLE, np.random.default_rng(123))
        b = replay(episodes, WaitK(3.0), model, _TABLE, np.random.default_rng(123))
        self.assertEqual(a, b)

    def test_records_are_frozen(self) -> None:
        rng = np.random.default_rng(0)
        (r,) = replay((_E_AGREE,), ImmediateFull(), _L2, _TABLE, rng)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            r.completion_s = 0.0  # type: ignore[misc]


class LoadTranscriptsTest(unittest.TestCase):
    """The committed dataset loads cleanly and the provenance line is skipped."""

    def test_loads_committed_dataset(self) -> None:
        episodes = load_transcripts(_DATA / "transcripts.jsonl")
        self.assertGreater(len(episodes), 100)
        sources = {e.source for e in episodes}
        self.assertEqual(
            sources,
            {"voice_fuzzy_tests", "vla_parser_tests",
             "demo_template_clean", "demo_template_noisy"},
        )
        # No provenance row leaked in as an episode.
        self.assertTrue(all(e.text for e in episodes))

    def test_dataset_has_real_disagreements_and_real_agreements(self) -> None:
        """The study is vacuous if preflight always (or never) matches truth."""
        episodes = load_transcripts(_DATA / "transcripts.jsonl")
        agreements = [preflight_parse(e.text)[0] == e.true_signature for e in episodes]
        rate = sum(agreements) / len(agreements)
        self.assertGreater(rate, 0.5)
        self.assertLess(rate, 1.0)


if __name__ == "__main__":
    unittest.main()
