"""Aggregate episode records into policy summaries and a Pareto front.

WHY two objectives: a commitment policy trades responsiveness (how soon the
correct motion starts) against safety (how often it irreversibly commits to
the wrong action). Neither subsumes the other, so the deliverable is the
Pareto front over (mean time-to-correct-motion, erroneous-commitment rate);
mean regret is carried along as a tie-break diagnostic in one time
currency.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from specmech.cognition.replay import EpisodeRecord

# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicySummary:
    """One policy configuration collapsed to the study's headline metrics."""

    label: str
    mean_time_to_correct_motion_s: float
    erroneous_commitment_rate: float
    mean_regret_s: float
    n_episodes: int


def aggregate(records: Sequence[EpisodeRecord], label: str = "") -> PolicySummary:
    """Collapse one policy's episode records into a PolicySummary."""
    if not records:
        raise ValueError("cannot aggregate zero episode records")
    n = len(records)
    return PolicySummary(
        label=label,
        mean_time_to_correct_motion_s=sum(r.time_to_correct_motion_s for r in records) / n,
        erroneous_commitment_rate=sum(1 for r in records if r.committed_wrong) / n,
        mean_regret_s=sum(r.regret_s for r in records) / n,
        n_episodes=n,
    )


# ---------------------------------------------------------------------------
# Pareto front over (latency, error rate)
# ---------------------------------------------------------------------------


def _dominates(a: PolicySummary, b: PolicySummary) -> bool:
    """a dominates b iff a is no worse in both objectives and better in one.

    Ties in both objectives dominate nothing — duplicated points all stay
    on the front rather than arbitrarily evicting each other.
    """
    no_worse = (
        a.mean_time_to_correct_motion_s <= b.mean_time_to_correct_motion_s
        and a.erroneous_commitment_rate <= b.erroneous_commitment_rate
    )
    better = (
        a.mean_time_to_correct_motion_s < b.mean_time_to_correct_motion_s
        or a.erroneous_commitment_rate < b.erroneous_commitment_rate
    )
    return no_worse and better


def pareto_front(summaries: Sequence[PolicySummary]) -> tuple[PolicySummary, ...]:
    """Non-dominated subset, sorted by mean time-to-correct-motion.

    O(n^2) is deliberate: the sweep has tens of policy points, and the
    brute-force predicate stays exactly readable against the definition.
    """
    front = [
        s for s in summaries if not any(_dominates(other, s) for other in summaries)
    ]
    return tuple(
        sorted(
            front,
            key=lambda s: (s.mean_time_to_correct_motion_s, s.erroneous_commitment_rate),
        )
    )
