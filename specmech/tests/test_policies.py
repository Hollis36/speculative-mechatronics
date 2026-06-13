"""Unit tests for commitment policies — every decision branch anchored."""

from __future__ import annotations

import unittest

from specmech.cognition.policies import (
    CommitmentPolicy,
    ConfidenceGated,
    Decision,
    ImmediateFull,
    ReversiblePrefix,
    WaitK,
)


class ProtocolTest(unittest.TestCase):
    """All implementations satisfy the structural CommitmentPolicy contract."""

    def test_implementations_are_policies(self) -> None:
        for policy in (ImmediateFull(), WaitK(2.0), ReversiblePrefix(), ConfidenceGated(0.9)):
            self.assertIsInstance(policy, CommitmentPolicy)


class ImmediateFullTest(unittest.TestCase):
    """Baseline: always commits fully, regardless of anything."""

    def test_commits_at_first_poll(self) -> None:
        p = ImmediateFull()
        self.assertIs(p.decide("pick:red", 0.0, 0.01, False), Decision.COMMIT_FULL)

    def test_commits_even_with_zero_confidence_and_no_llm(self) -> None:
        p = ImmediateFull()
        self.assertIs(p.decide("unknown", 0.0, 0.01, False), Decision.COMMIT_FULL)

    def test_commits_after_llm(self) -> None:
        p = ImmediateFull()
        self.assertIs(p.decide("pick:red", 1.0, 12.0, True), Decision.COMMIT_FULL)


class WaitKTest(unittest.TestCase):
    def test_waits_before_k(self) -> None:
        p = WaitK(k_s=2.0)
        self.assertIs(p.decide("pick:red", 1.0, 1.99, False), Decision.WAIT)

    def test_commits_at_k(self) -> None:
        p = WaitK(k_s=2.0)
        self.assertIs(p.decide("pick:red", 1.0, 2.0, False), Decision.COMMIT_FULL)

    def test_commits_after_k(self) -> None:
        p = WaitK(k_s=2.0)
        self.assertIs(p.decide("pick:red", 1.0, 5.0, False), Decision.COMMIT_FULL)

    def test_early_llm_arrival_short_circuits_the_wait(self) -> None:
        """Truth in hand before k: waiting longer would be pure waste."""
        p = WaitK(k_s=10.0)
        self.assertIs(p.decide("pick:red", 1.0, 0.5, True), Decision.COMMIT_FULL)

    def test_k_zero_behaves_like_immediate(self) -> None:
        p = WaitK(k_s=0.0)
        self.assertIs(p.decide("pick:red", 0.0, 0.01, False), Decision.COMMIT_FULL)

    def test_negative_k_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WaitK(k_s=-0.1)


class ReversiblePrefixTest(unittest.TestCase):
    def test_prefix_before_llm(self) -> None:
        p = ReversiblePrefix()
        self.assertIs(p.decide("stack:red+green", 1.0, 0.01, False), Decision.COMMIT_PREFIX)

    def test_full_once_llm_arrived(self) -> None:
        p = ReversiblePrefix()
        self.assertIs(p.decide("stack:red+green", 1.0, 9.5, True), Decision.COMMIT_FULL)


class ConfidenceGatedTest(unittest.TestCase):
    def test_high_confidence_commits_immediately(self) -> None:
        p = ConfidenceGated(tau=0.9)
        self.assertIs(p.decide("pick:red", 0.95, 0.01, False), Decision.COMMIT_FULL)

    def test_confidence_exactly_at_tau_commits(self) -> None:
        p = ConfidenceGated(tau=0.9)
        self.assertIs(p.decide("pick:red", 0.9, 0.01, False), Decision.COMMIT_FULL)

    def test_low_confidence_waits(self) -> None:
        p = ConfidenceGated(tau=0.9)
        self.assertIs(p.decide("pick:red", 0.6, 5.0, False), Decision.WAIT)

    def test_low_confidence_commits_once_llm_arrives(self) -> None:
        p = ConfidenceGated(tau=0.9)
        self.assertIs(p.decide("pick:red", 0.6, 9.5, True), Decision.COMMIT_FULL)

    def test_tau_bounds_validated(self) -> None:
        with self.assertRaises(ValueError):
            ConfidenceGated(tau=1.5)
        with self.assertRaises(ValueError):
            ConfidenceGated(tau=-0.1)


class ImmutabilityTest(unittest.TestCase):
    """Policies are frozen configurations — reuse across episodes is safe."""

    def test_policies_are_frozen(self) -> None:
        import dataclasses

        with self.assertRaises(dataclasses.FrozenInstanceError):
            WaitK(2.0).k_s = 3.0  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ConfidenceGated(0.9).tau = 0.5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
