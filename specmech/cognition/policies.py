"""Commitment policies: when to act on the cheap parse vs wait for the LLM.

A command arrives at t=0. A ~1 ms deterministic keyword preflight parse is
available almost immediately; the LLM "truth" verdict arrives seconds later
(lognormal latency, median ~9.4 s in demo telemetry). Acting early wins
responsiveness but risks executing the wrong action — and undoing a wrong
action costs real robot time (a toppled tower costs a lot more than an
aborted drive). Each policy here is one point on that speculation spectrum.

WHY a Protocol instead of an ABC: the replay engine only needs `decide()`;
keeping the contract structural lets experiments define ad-hoc policies
(e.g. lambdas wrapped in tiny dataclasses) without inheriting anything.

All policies are frozen dataclasses: a policy is a configuration, not a
stateful object — replay must be able to reuse one instance across episodes
without cross-episode leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, unique
from typing import Protocol, runtime_checkable

# ---------------------------------------------------------------------------
# Decision vocabulary
# ---------------------------------------------------------------------------


@unique
class Decision(Enum):
    """What the executor should do *right now* with the preflight plan."""

    WAIT = "wait"                    # keep idling; poll again later
    COMMIT_PREFIX = "commit_prefix"  # start the reversible prefix only
    COMMIT_FULL = "commit_full"      # commit the whole plan now


@runtime_checkable
class CommitmentPolicy(Protocol):
    """Structural interface polled by the replay engine on a 10 ms grid.

    Args:
        preflight:   action signature from the keyword preflight parse
                     (e.g. "pick:red"); most policies ignore it but it is
                     part of the contract so smarter policies can branch on
                     the action class.
        confidence:  preflight confidence proxy in [0, 1] (how little the
                     fuzzy normalizer had to correct the transcript).
        elapsed_s:   seconds since the command arrived (t=0).
        llm_arrived: True once the LLM verdict is available — from then on
                     the truth is known and waiting buys nothing.
    """

    def decide(
        self, preflight: str, confidence: float, elapsed_s: float, llm_arrived: bool
    ) -> Decision:
        ...


# ---------------------------------------------------------------------------
# Policy implementations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImmediateFull:
    """Baseline = current demo behaviour: act on the preflight parse at once.

    Fastest possible time-to-motion, but every preflight/LLM disagreement
    becomes an erroneous full commitment that must be undone.
    """

    def decide(
        self, preflight: str, confidence: float, elapsed_s: float, llm_arrived: bool
    ) -> Decision:
        return Decision.COMMIT_FULL


@dataclass(frozen=True)
class WaitK:
    """Wait a fixed k seconds, then commit fully to whatever is known.

    If the LLM verdict lands before k, commit immediately (truth in hand,
    waiting longer is pure waste). Otherwise commit the preflight parse at
    t=k — a timeout-style hedge between ImmediateFull (k=0) and
    wait-for-the-LLM (k=inf).
    """

    k_s: float

    def __post_init__(self) -> None:
        if self.k_s < 0.0:
            raise ValueError(f"WaitK requires k_s >= 0, got {self.k_s}")

    def decide(
        self, preflight: str, confidence: float, elapsed_s: float, llm_arrived: bool
    ) -> Decision:
        if llm_arrived or elapsed_s >= self.k_s:
            return Decision.COMMIT_FULL
        return Decision.WAIT


@dataclass(frozen=True)
class ReversiblePrefix:
    """Hedge on physics: start only the reversible prefix of the plan.

    The reversible prefix (approach, transport, drive) begins immediately;
    the irreversible suffix (release onto a tower, final placement) is held
    until the LLM confirms. A wrong guess costs only a cheap rewind of the
    prefix — never a destructive undo.
    """

    def decide(
        self, preflight: str, confidence: float, elapsed_s: float, llm_arrived: bool
    ) -> Decision:
        if llm_arrived:
            return Decision.COMMIT_FULL
        return Decision.COMMIT_PREFIX


@dataclass(frozen=True)
class ConfidenceGated:
    """Commit fully iff the preflight confidence clears a threshold tau.

    Clean transcripts (nothing for the fuzzy normalizer to fix) commit at
    preflight speed; heavily-corrected transcripts wait for the LLM. The
    gate is on *transcript* confidence, so it can still be fooled by a
    clean-looking transcript whose semantics the keyword parser gets wrong.
    """

    tau: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.tau <= 1.0:
            raise ValueError(f"ConfidenceGated requires tau in [0, 1], got {self.tau}")

    def decide(
        self, preflight: str, confidence: float, elapsed_s: float, llm_arrived: bool
    ) -> Decision:
        if llm_arrived or confidence >= self.tau:
            return Decision.COMMIT_FULL
        return Decision.WAIT
