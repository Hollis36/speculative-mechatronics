"""Per-action-class cost table: durations, undo costs, reversible prefixes.

WHY this exists: speculation is only worth pricing if wrong commitments
have *physical* prices. Undoing a wrong drive is just driving back; undoing
a wrong stack risks toppling the tower. The replay engine charges these
costs in seconds, so every policy comparison is in one currency (time).

Two modes:
  * ASSUMED  — the documented defaults below, derived from the demo task
    executor's nominal motion timings. Good enough for policy *ordering*.
  * MEASURED — loaded via `from_json()` from a file produced by a Newton
    measurement script (planned follow-up): actually execute and undo each
    action class in the rigid-body sim and record wall-clock sim time.
    Measured costs are the infrastructure advantage of this repo; the code
    path is identical so swapping the table re-runs the whole study.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum, unique
from pathlib import Path
from types import MappingProxyType

# ---------------------------------------------------------------------------
# Reversibility classes
# ---------------------------------------------------------------------------


@unique
class Reversibility(Enum):
    """How painful it is to take an action back.

    REVERSIBLE       pick / grab / home / drive — motion can simply be
                     rewound; nothing in the world changed permanently.
    SEMI_REVERSIBLE  place / put — the block was released; re-grasping
                     works but costs a full approach-grasp-lift cycle.
    IRREVERSIBLE     stack — undoing a stacked tower means dismantling it
                     block by block, and a careless undo may topple it.
    """

    REVERSIBLE = "reversible"
    SEMI_REVERSIBLE = "semi_reversible"
    IRREVERSIBLE = "irreversible"


@dataclass(frozen=True)
class ActionCost:
    """Time prices for one action class (all in seconds).

    duration_s  nominal end-to-end execution time of the full action.
    undo_s      time to restore the world after the FULL action ran wrongly.
    prefix_s    duration of the reversible prefix of the motion plan —
                the part ReversiblePrefix may start before LLM confirmation.
                For fully reversible actions prefix_s == duration_s.
    """

    action: str
    reversibility: Reversibility
    duration_s: float
    undo_s: float
    prefix_s: float

    def __post_init__(self) -> None:
        if self.duration_s < 0.0 or self.undo_s < 0.0:
            raise ValueError(f"{self.action}: durations and undo costs must be >= 0")
        if not 0.0 <= self.prefix_s <= self.duration_s:
            raise ValueError(
                f"{self.action}: prefix_s={self.prefix_s} must lie in [0, duration_s={self.duration_s}]"
            )

    @property
    def suffix_s(self) -> float:
        """Irreversible remainder that must wait for semantic confirmation."""
        return self.duration_s - self.prefix_s


@dataclass(frozen=True)
class CostTable:
    """Immutable lookup of ActionCost by action name.

    `lookup` accepts either a bare action ("stack") or a replay action
    signature ("stack:red+green+blue") — signatures carry colors for the
    agreement predicate, but costs are per action *class*. Unknown actions
    fall back to the zero-cost "unknown" entry (a no-op commitment).
    """

    mode: str  # "assumed" | "measured"
    actions: Mapping[str, ActionCost]

    def lookup(self, action_or_signature: str) -> ActionCost:
        base = action_or_signature.split(":", 1)[0]
        if base in self.actions:
            return self.actions[base]
        return self.actions["unknown"]


# ---------------------------------------------------------------------------
# ASSUMED defaults
# ---------------------------------------------------------------------------
# Durations follow the demo TaskExecutor's nominal motion timings (arm
# approach ~1.5 s, transport ~1.5 s, settle ~1 s; a 3-block stack chains
# three pick-and-place cycles). Undo costs reflect the reversibility class:
# rewinding motion (= prefix time), one re-grasp cycle, or a careful
# block-by-block dismantle. These are ASSUMED values — see module docstring.

_ASSUMED: tuple[ActionCost, ...] = (
    # action          reversibility                    dur    undo  prefix
    ActionCost("pick", Reversibility.REVERSIBLE, 4.0, 2.0, 4.0),
    ActionCost("grab", Reversibility.REVERSIBLE, 4.0, 2.0, 4.0),  # alias of pick
    ActionCost("home", Reversibility.REVERSIBLE, 3.0, 2.0, 3.0),
    ActionCost("drive", Reversibility.REVERSIBLE, 4.0, 4.0, 4.0),  # undo = drive back
    ActionCost("place", Reversibility.SEMI_REVERSIBLE, 5.0, 3.0, 3.0),  # release is the semi part
    ActionCost("put", Reversibility.SEMI_REVERSIBLE, 5.0, 3.0, 3.0),  # alias of place
    # Undoing a stacked tower may topple it — dismantling is priced at a
    # careful per-block reverse sequence, hence undo ~ 0.75 x build time.
    ActionCost("stack", Reversibility.IRREVERSIBLE, 12.0, 9.0, 4.0),
    # Gestures are decorative: aborting one costs nothing beyond the time
    # already spent, so undo = 0 and the whole motion is the prefix.
    ActionCost("wave", Reversibility.REVERSIBLE, 2.0, 0.0, 2.0),
    ActionCost("point", Reversibility.REVERSIBLE, 2.0, 0.0, 2.0),
    ActionCost("bow", Reversibility.REVERSIBLE, 2.0, 0.0, 2.0),
    ActionCost("dance", Reversibility.REVERSIBLE, 4.0, 0.0, 4.0),
    # "unknown" = the executor does nothing; committing it is a free no-op.
    ActionCost("unknown", Reversibility.REVERSIBLE, 0.0, 0.0, 0.0),
)


def assumed_costs() -> CostTable:
    """The documented ASSUMED default table (see module docstring)."""
    return CostTable(
        mode="assumed",
        actions=MappingProxyType({c.action: c for c in _ASSUMED}),
    )


def from_json(path: str | Path) -> CostTable:
    """Load a MEASURED cost table written by a Newton measurement script.

    Expected schema:
      {"mode": "measured",
       "actions": {"pick": {"reversibility": "reversible", "duration_s": ...,
                            "undo_s": ..., "prefix_s": ...}, ...}}

    An "unknown" entry is added automatically if missing so `lookup` keeps
    its total-function guarantee.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("actions"), dict):
        raise ValueError(f"{path}: expected an object with an 'actions' mapping")
    actions: dict[str, ActionCost] = {}
    for name, spec in raw["actions"].items():
        if not isinstance(spec, dict):
            raise ValueError(f"{path}: action {name!r} must map to an object")
        try:
            actions[name] = ActionCost(
                action=name,
                reversibility=Reversibility(spec["reversibility"]),
                duration_s=float(spec["duration_s"]),
                undo_s=float(spec["undo_s"]),
                prefix_s=float(spec["prefix_s"]),
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}: invalid cost spec for action {name!r}: {exc}") from exc
    if "unknown" not in actions:
        actions["unknown"] = ActionCost("unknown", Reversibility.REVERSIBLE, 0.0, 0.0, 0.0)
    return CostTable(mode=str(raw.get("mode", "measured")), actions=MappingProxyType(actions))


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------


def scale_undo(table: CostTable, factor: float) -> CostTable:
    """Return a NEW table with every undo cost scaled by `factor`.

    Used by exp01's sensitivity sweep ("how does k* move when undo costs
    double?"). The input table is never mutated — immutability lets two
    sweeps share the base table safely.
    """
    if factor < 0.0:
        raise ValueError(f"undo scale factor must be >= 0, got {factor}")
    scaled = {
        name: replace(cost, undo_s=cost.undo_s * factor)
        for name, cost in table.actions.items()
    }
    return CostTable(mode=table.mode, actions=MappingProxyType(scaled))


def oracle_completion_s(
    true_action: str, table: CostTable, preflight_s: float = 0.001
) -> float:
    """Completion time of an oracle that commits the CORRECT action at
    preflight time — the regret baseline every policy is measured against."""
    return preflight_s + table.lookup(true_action).duration_s


def episode_regret_s(completion_s: float, oracle_s: float) -> float:
    """Episode regret = how much later than the oracle the policy finished."""
    return completion_s - oracle_s
