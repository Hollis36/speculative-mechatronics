"""Layer 1 — cognition: irreversibility-aware commit-depth control.

A 1 ms keyword preflight races a ~9 s LLM verdict; commitment policies
decide how much of the motion plan to start before the truth arrives, and
the replay engine prices wrong guesses with per-action undo costs.
"""

from specmech.cognition.costs import (
    ActionCost,
    CostTable,
    Reversibility,
    assumed_costs,
    episode_regret_s,
    from_json,
    oracle_completion_s,
    scale_undo,
)
from specmech.cognition.latency import LognormalLatency, load_samples, synthetic_samples
from specmech.cognition.pareto import PolicySummary, aggregate, pareto_front
from specmech.cognition.policies import (
    CommitmentPolicy,
    ConfidenceGated,
    Decision,
    ImmediateFull,
    ReversiblePrefix,
    WaitK,
)
from specmech.cognition.replay import (
    Episode,
    EpisodeRecord,
    action_signature,
    load_transcripts,
    preflight_parse,
    replay,
)

__all__ = [
    "ActionCost",
    "CommitmentPolicy",
    "ConfidenceGated",
    "CostTable",
    "Decision",
    "Episode",
    "EpisodeRecord",
    "ImmediateFull",
    "LognormalLatency",
    "PolicySummary",
    "ReversiblePrefix",
    "Reversibility",
    "WaitK",
    "action_signature",
    "aggregate",
    "assumed_costs",
    "episode_regret_s",
    "from_json",
    "load_samples",
    "load_transcripts",
    "oracle_completion_s",
    "pareto_front",
    "preflight_parse",
    "replay",
    "scale_undo",
    "synthetic_samples",
]
