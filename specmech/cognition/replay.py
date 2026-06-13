"""Analytic replay of labelled transcripts through a commitment policy.

The timeline per episode (no physics — everything is closed-form seconds):

  t = 0          command (possibly noisy ASR transcript) arrives
  t = 0.001 s    deterministic keyword preflight parse is ready
  t = k * 10 ms  policy is polled on a 10 ms grid until it commits
  t = L          the LLM "truth" verdict arrives (L ~ lognormal)

Ground truth proxy (documented honestly): the LLM verdict is simulated as
the core keyword parser run on the CLEAN text of each transcript — i.e. we
assume a perfect semantic verifier and study only the *timing/commitment*
problem. The preflight is the same parser run on the NOISY text after
`fuzzy_snap` (all replay inputs are treated as voice transcripts).

Accounting rules (kept deliberately simple and hand-checkable):
  * Wrong COMMIT_FULL: the wrong action runs (or finishes) until the truth
    is seen at the first grid poll >= L; then the FULL undo cost of the
    wrong action class is paid, then the correct action runs. This is the
    only case counted as an *erroneous commitment*.
  * COMMIT_PREFIX: only the reversible prefix executes; on disagreement the
    rewind costs exactly the prefix time already executed (symmetric
    rewind, e.g. driving back takes as long as driving out) — cheap abort,
    NOT counted as an erroneous commitment because nothing irreversible
    ran. The waste still shows up in regret.
  * Regret baseline: an oracle that commits the correct action at preflight
    time (0.001 s).
"""

from __future__ import annotations

import difflib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from specmech.cognition.costs import CostTable, episode_regret_s, oracle_completion_s
from specmech.cognition.latency import LognormalLatency
from specmech.cognition.policies import CommitmentPolicy, Decision
from specmech.core.textnorm import fuzzy_snap

# Private import is deliberate: the deterministic keyword parser is the
# preflight stage of this study, and core.vla only exposes it behind
# parse_command(), which would shell out to the live Claude CLI. Replays
# must never touch the network/CLI.
from specmech.core.vla import _keyword_fallback

PREFLIGHT_S = 0.001   # keyword parse ready ~1 ms after the command
POLL_DT_S = 0.01      # policy polling grid
_EPS = 1e-9           # absorbs float noise on the grid comparisons
# A policy that still WAITs this long after the truth arrived is broken —
# fail loudly instead of looping forever.
_MAX_WAIT_AFTER_ARRIVAL_S = 60.0


# ---------------------------------------------------------------------------
# Episodes and records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Episode:
    """One labelled transcript: noisy text + the truth signature."""

    text: str
    true_signature: str
    source: str = ""


@dataclass(frozen=True)
class EpisodeRecord:
    """Outcome of one episode under one policy (all times in seconds)."""

    text: str
    preflight_action: str
    true_action: str
    agree: bool
    commit_time_s: float
    committed_wrong: bool
    undo_cost_s: float
    time_to_correct_motion_s: float
    completion_s: float
    regret_s: float


def action_signature(action: str, color: str | None, colors: Sequence[str] | None) -> str:
    """Canonical "action:color1+color2" signature for the agreement test.

    Colors matter (pick:red != pick:green is a real disagreement); spatial
    targets are deliberately EXCLUDED — this study scores coarse semantic
    agreement, and target coordinates would make float formatting part of
    the truth predicate.
    """
    chosen = list(colors) if colors else ([color] if color else [])
    if chosen:
        return f"{action}:{'+'.join(chosen)}"
    return action


# ---------------------------------------------------------------------------
# Preflight stage
# ---------------------------------------------------------------------------


def preflight_parse(text: str) -> tuple[str, float]:
    """Run the ~1 ms preflight on a (possibly noisy) transcript.

    Returns (action signature, confidence). Confidence is a documented
    proxy: the string similarity between the cleaned raw transcript and its
    fuzzy_snap normalization — 1.0 means the normalizer changed nothing,
    lower means heavy correction (so the parse rests on shakier ground).
    It measures *transcript* trust, not semantic trust.
    """
    snapped = fuzzy_snap(text)
    parsed = _keyword_fallback(snapped)
    signature = action_signature(
        str(parsed.get("action", "unknown")),
        parsed.get("color"),
        parsed.get("colors"),
    )
    cleaned = " ".join(re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE).lower().split())
    confidence = difflib.SequenceMatcher(None, cleaned, snapped).ratio()
    return signature, confidence


# ---------------------------------------------------------------------------
# Replay engine
# ---------------------------------------------------------------------------


def _grid_ceil(t: float) -> float:
    """First 10 ms grid point at or after t (where the truth becomes visible)."""
    return round(math.ceil(t / POLL_DT_S - _EPS) * POLL_DT_S, 6)


def _resolve_full(
    episode: Episode,
    pre_sig: str,
    agree: bool,
    t_commit: float,
    llm_arrived: bool,
    latency_s: float,
    costs: CostTable,
) -> EpisodeRecord:
    """COMMIT_FULL accounting — see module docstring for the rules."""
    true_cost = costs.lookup(episode.true_signature)
    if llm_arrived or agree:
        # Truth in hand, or a lucky (correct) speculation: motion that
        # started at t_commit IS the correct motion.
        wrong, undo = False, 0.0
        ttc = t_commit
        completion = t_commit + true_cost.duration_s
    else:
        # Wrong speculative full commitment: the wrong action runs (or
        # finishes and idles) until the truth is seen, then we pay the full
        # undo of the wrong action class, then run the correct action.
        t_seen = _grid_ceil(latency_s)
        wrong, undo = True, costs.lookup(pre_sig).undo_s
        ttc = t_seen + undo
        completion = ttc + true_cost.duration_s
    oracle = oracle_completion_s(episode.true_signature, costs, PREFLIGHT_S)
    return EpisodeRecord(
        text=episode.text,
        preflight_action=pre_sig,
        true_action=episode.true_signature,
        agree=agree,
        commit_time_s=t_commit,
        committed_wrong=wrong,
        undo_cost_s=undo,
        time_to_correct_motion_s=ttc,
        completion_s=completion,
        regret_s=episode_regret_s(completion, oracle),
    )


def _resolve_prefix(
    episode: Episode,
    pre_sig: str,
    agree: bool,
    t_commit: float,
    latency_s: float,
    costs: CostTable,
) -> EpisodeRecord:
    """COMMIT_PREFIX accounting: prefix runs now, suffix waits for the LLM.

    After the prefix commitment the outcome is fully determined by the
    truth arrival, so the policy is not polled again (the irreversible
    suffix is held until confirmation by construction).
    """
    pre_cost = costs.lookup(pre_sig)
    true_cost = costs.lookup(episode.true_signature)
    t_seen = _grid_ceil(latency_s)
    if agree:
        # Prefix was part of the correct plan; the suffix starts once both
        # the prefix is done AND the truth confirms. Fully reversible plans
        # (suffix == 0) complete speculatively without waiting at all.
        wrong, undo = False, 0.0
        ttc = t_commit
        if pre_cost.suffix_s > 0.0:
            completion = max(t_seen, t_commit + pre_cost.prefix_s) + pre_cost.suffix_s
        else:
            completion = t_commit + pre_cost.duration_s
    else:
        # Cheap abort: rewind exactly the prefix time already executed,
        # then run the correct action. No irreversible motion happened, so
        # this is NOT an erroneous commitment (the waste lands in regret).
        executed = min(pre_cost.prefix_s, max(0.0, t_seen - t_commit))
        wrong, undo = False, executed
        ttc = t_seen + undo
        completion = ttc + true_cost.duration_s
    oracle = oracle_completion_s(episode.true_signature, costs, PREFLIGHT_S)
    return EpisodeRecord(
        text=episode.text,
        preflight_action=pre_sig,
        true_action=episode.true_signature,
        agree=agree,
        commit_time_s=t_commit,
        committed_wrong=wrong,
        undo_cost_s=undo,
        time_to_correct_motion_s=ttc,
        completion_s=completion,
        regret_s=episode_regret_s(completion, oracle),
    )


def _replay_one(
    episode: Episode,
    policy: CommitmentPolicy,
    latency_s: float,
    costs: CostTable,
) -> EpisodeRecord:
    """Poll the policy on the 10 ms grid until it commits, then settle."""
    pre_sig, confidence = preflight_parse(episode.text)
    agree = pre_sig == episode.true_signature
    i = 0
    while True:
        i += 1
        t = round(i * POLL_DT_S, 6)
        llm_arrived = t >= latency_s - _EPS
        decision = policy.decide(pre_sig, confidence, t, llm_arrived)
        if decision is Decision.COMMIT_FULL:
            # Once the truth has arrived a full commit is of the TRUE plan;
            # before that it is a speculative commit of the preflight plan.
            return _resolve_full(episode, pre_sig, agree, t, llm_arrived, latency_s, costs)
        if decision is Decision.COMMIT_PREFIX:
            if llm_arrived:
                # Truth already known — a prefix hold would be pointless,
                # so treat it as a full commit of the true plan.
                return _resolve_full(episode, pre_sig, agree, t, True, latency_s, costs)
            return _resolve_prefix(episode, pre_sig, agree, t, latency_s, costs)
        if t > latency_s + _MAX_WAIT_AFTER_ARRIVAL_S:
            raise RuntimeError(
                f"policy {policy!r} never committed (still WAIT {t - latency_s:.1f}s "
                f"after the LLM verdict) — broken policy"
            )


def replay(
    episodes: Sequence[Episode],
    policy: CommitmentPolicy,
    latency_model: LognormalLatency,
    costs: CostTable,
    rng: np.random.Generator,
) -> tuple[EpisodeRecord, ...]:
    """Replay every episode under one policy; one latency draw per episode.

    Determinism contract: same (episodes, policy, model, costs, seed) ->
    identical records. Latencies are drawn in episode order, so two
    policies replayed with same-seeded fresh generators face the SAME
    latency draws — that is what makes cross-policy comparisons fair.
    """
    return tuple(
        _replay_one(ep, policy, latency_model.sample(rng), costs) for ep in episodes
    )


# ---------------------------------------------------------------------------
# Transcript loading
# ---------------------------------------------------------------------------


def load_transcripts(path: str | Path) -> tuple[Episode, ...]:
    """Load data/transcripts.jsonl rows into Episodes.

    Rows look like {"text", "expected_action", "expected_colors", "source"};
    the leading provenance line (a {"_provenance": ...} object without a
    "text" key) is skipped. The truth signature is rebuilt with the same
    `action_signature` rule the preflight uses, so agreement is symmetric.
    """
    episodes: list[Episode] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{lineno}: expected a JSON object per line")
        if "text" not in row:
            continue  # provenance / sidecar metadata line
        try:
            text = str(row["text"])
            action = str(row["expected_action"])
            colors = row.get("expected_colors") or []
            source = str(row.get("source", ""))
        except KeyError as exc:
            raise ValueError(f"{path}:{lineno}: missing required key {exc}") from exc
        if not isinstance(colors, list):
            raise ValueError(f"{path}:{lineno}: expected_colors must be a list")
        signature = action_signature(action, None, [str(c) for c in colors])
        episodes.append(Episode(text=text, true_signature=signature, source=source))
    if not episodes:
        raise ValueError(f"{path}: no transcript rows found")
    return tuple(episodes)
