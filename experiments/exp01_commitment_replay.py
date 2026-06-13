"""exp01 — commitment-policy replay study (cognition layer headline).

Sweeps ImmediateFull, WaitK over a k grid, ReversiblePrefix, and
ConfidenceGated over a tau grid on the consolidated transcript set, with
LLM latency drawn from the documented synthetic lognormal model. Every
policy faces the SAME latency draws (fresh same-seeded generator per
policy), so the comparison isolates the policy itself.

Outputs:
  results/exp01/episodes.csv   per-episode records for every policy
  results/exp01/summary.csv    one row per policy configuration
  results/exp01/pareto.png     latency-vs-erroneous-commitment Pareto plot
  docs/figures/exp01_pareto.png   committed copy of the same figure

plus a printed design-rule summary: the smallest WaitK k with error < 5%
(empirical + predicted from the latency CDF), and how the regret-optimal
k* moves when undo costs double.

Fully deterministic (seed below); finishes in a few seconds.
"""

from __future__ import annotations

import csv
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless + deterministic
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from specmech.cognition.costs import CostTable, assumed_costs, scale_undo  # noqa: E402
from specmech.cognition.latency import LognormalLatency, load_samples  # noqa: E402
from specmech.cognition.pareto import PolicySummary, aggregate, pareto_front  # noqa: E402
from specmech.cognition.policies import (  # noqa: E402
    CommitmentPolicy,
    ConfidenceGated,
    ImmediateFull,
    ReversiblePrefix,
    WaitK,
)
from specmech.cognition.replay import (  # noqa: E402
    Episode,
    EpisodeRecord,
    load_transcripts,
    preflight_parse,
    replay,
)

SEED = 20260612
ERROR_BUDGET = 0.05  # design-rule target: < 5% erroneous commitments
K_GRID = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0)
TAU_GRID = (0.6, 0.7, 0.8, 0.9, 0.95, 0.99)

RESULTS_DIR = REPO_ROOT / "results" / "exp01"
FIGURES_DIR = REPO_ROOT / "docs" / "figures"


def _policy_sweep() -> tuple[tuple[str, CommitmentPolicy], ...]:
    """(label, policy) pairs; labels double as CSV keys and plot annotations."""
    sweep: list[tuple[str, CommitmentPolicy]] = [("immediate_full", ImmediateFull())]
    sweep.extend((f"wait_k={k:g}", WaitK(k)) for k in K_GRID)
    sweep.append(("reversible_prefix", ReversiblePrefix()))
    sweep.extend((f"conf_tau={tau:g}", ConfidenceGated(tau)) for tau in TAU_GRID)
    return tuple(sweep)


def _run_sweep(
    episodes: tuple[Episode, ...],
    sweep: tuple[tuple[str, CommitmentPolicy], ...],
    model: LognormalLatency,
    costs: CostTable,
) -> dict[str, tuple[EpisodeRecord, ...]]:
    """Replay every policy with a FRESH same-seeded rng => identical latency
    draws across policies (the fairness contract of the study)."""
    return {
        label: replay(episodes, policy, model, costs, np.random.default_rng(SEED))
        for label, policy in sweep
    }


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------


def _write_episodes_csv(path: Path, runs: dict[str, tuple[EpisodeRecord, ...]]) -> None:
    columns = ["policy"] + [f.name for f in fields(EpisodeRecord)]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for label, records in runs.items():
            for record in records:
                writer.writerow({"policy": label, **asdict(record)})


def _write_summary_csv(path: Path, summaries: tuple[PolicySummary, ...]) -> None:
    columns = [f.name for f in fields(PolicySummary)]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(asdict(summary))


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

_FAMILY_STYLE = {
    "immediate_full": ("#d62728", "s", "ImmediateFull"),
    "wait": ("#1f77b4", "o", "WaitK"),
    "reversible_prefix": ("#2ca02c", "D", "ReversiblePrefix"),
    "conf": ("#ff7f0e", "^", "ConfidenceGated"),
}


def _family(label: str) -> str:
    for key in ("immediate_full", "reversible_prefix", "wait", "conf"):
        if label.startswith(key):
            return key
    return "wait"


def _plot_pareto(
    summaries: tuple[PolicySummary, ...],
    front: tuple[PolicySummary, ...],
    paths: tuple[Path, ...],
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    seen_families: set[str] = set()
    for s in summaries:
        color, marker, name = _FAMILY_STYLE[_family(s.label)]
        ax.scatter(
            s.mean_time_to_correct_motion_s,
            100.0 * s.erroneous_commitment_rate,
            c=color, marker=marker, s=55, zorder=3,
            label=name if _family(s.label) not in seen_families else None,
        )
        seen_families.add(_family(s.label))
        ax.annotate(
            s.label.split("=")[-1] if "=" in s.label else "",
            (s.mean_time_to_correct_motion_s, 100.0 * s.erroneous_commitment_rate),
            textcoords="offset points", xytext=(5, 4), fontsize=7, color="#555555",
        )
    ax.plot(
        [s.mean_time_to_correct_motion_s for s in front],
        [100.0 * s.erroneous_commitment_rate for s in front],
        "k--", linewidth=1.0, zorder=2, label="Pareto front",
    )
    ax.scatter(
        [s.mean_time_to_correct_motion_s for s in front],
        [100.0 * s.erroneous_commitment_rate for s in front],
        facecolors="none", edgecolors="black", s=140, zorder=4,
    )
    ax.axhline(100.0 * ERROR_BUDGET, color="#999999", linewidth=0.8, linestyle=":")
    ax.text(ax.get_xlim()[1], 100.0 * ERROR_BUDGET, " 5% budget",
            fontsize=8, color="#777777", va="bottom", ha="right")
    ax.set_xlabel("mean time to correct motion [s]")
    ax.set_ylabel("erroneous commitment rate [%]")
    ax.set_title("exp01 — commitment-depth policies under delayed semantic verification")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    for path in paths:
        fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Design rule
# ---------------------------------------------------------------------------


def _smallest_k_under_budget(summaries: dict[float, PolicySummary]) -> float | None:
    qualifying = [k for k, s in summaries.items() if s.erroneous_commitment_rate < ERROR_BUDGET]
    return min(qualifying) if qualifying else None


def _regret_optimal_k(summaries: dict[float, PolicySummary]) -> float:
    return min(summaries, key=lambda k: summaries[k].mean_regret_s)


def _predicted_k(model: LognormalLatency, disagree_rate: float) -> float:
    """Closed-form design rule: WaitK error = d * P(L > k), so the smallest
    k meeting the budget is the (1 - budget/d) latency quantile."""
    if disagree_rate <= ERROR_BUDGET:
        return 0.0
    return model.quantile(1.0 - ERROR_BUDGET / disagree_rate)


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    episodes = load_transcripts(REPO_ROOT / "data" / "transcripts.jsonl")
    samples = load_samples(REPO_ROOT / "data" / "latency_synthetic.json")
    model = LognormalLatency.fit(samples)
    base_costs = assumed_costs()
    doubled_costs = scale_undo(base_costs, 2.0)

    agreement = [preflight_parse(e.text)[0] == e.true_signature for e in episodes]
    agree_rate = sum(agreement) / len(agreement)
    disagree_rate = 1.0 - agree_rate

    sweep = _policy_sweep()
    runs = _run_sweep(episodes, sweep, model, base_costs)
    summaries = tuple(aggregate(records, label) for label, records in runs.items())
    front = pareto_front(summaries)

    # Sensitivity sweep: same WaitK grid, undo costs doubled (k* shift).
    waitk_sweep = tuple((label, p) for label, p in sweep if isinstance(p, WaitK))
    waitk_base = {p.k_s: aggregate(runs[label], label) for label, p in waitk_sweep}
    runs_doubled = _run_sweep(episodes, waitk_sweep, model, doubled_costs)
    waitk_doubled = {
        p.k_s: aggregate(runs_doubled[label], label) for label, p in waitk_sweep
    }

    _write_episodes_csv(RESULTS_DIR / "episodes.csv", runs)
    _write_summary_csv(RESULTS_DIR / "summary.csv", summaries)
    _plot_pareto(summaries, front,
                 (RESULTS_DIR / "pareto.png", FIGURES_DIR / "exp01_pareto.png"))

    k_min = _smallest_k_under_budget(waitk_base)
    k_pred = _predicted_k(model, disagree_rate)
    k_star_base = _regret_optimal_k(waitk_base)
    k_star_doubled = _regret_optimal_k(waitk_doubled)

    # ------------------------------------------------------------- report
    print(f"exp01 — {len(episodes)} episodes x {len(sweep)} policies "
          f"(seed {SEED}, latency median {model.median_s:.2f}s sigma {model.sigma:.3f})")
    print(f"preflight vs truth agreement: {agree_rate:.1%} "
          f"(disagreement {disagree_rate:.1%})")
    print("\nPareto front (mean time-to-correct-motion [s], error rate):")
    for s in front:
        print(f"  {s.label:>18}: ttc={s.mean_time_to_correct_motion_s:6.3f}s "
              f"err={s.erroneous_commitment_rate:6.1%} regret={s.mean_regret_s:6.3f}s")
    print("\nDesign rule (WaitK, error budget < 5%):")
    if k_min is None:
        print(f"  no k in the grid meets the budget (disagreement {disagree_rate:.1%})")
    else:
        print(f"  smallest k on grid with err < 5%: k = {k_min:g}s "
              f"(empirical err {waitk_base[k_min].erroneous_commitment_rate:.1%})")
    print(f"  predicted k* = F^-1(1 - 0.05/d) = {k_pred:.1f}s "
          f"(latency CDF there: {model.cdf(k_pred):.1%})")
    print("\nRegret-optimal k* sensitivity to undo costs:")
    print(f"  base undo costs:    k* = {k_star_base:g}s "
          f"(mean regret {waitk_base[k_star_base].mean_regret_s:.3f}s)")
    print(f"  undo costs doubled: k* = {k_star_doubled:g}s "
          f"(mean regret {waitk_doubled[k_star_doubled].mean_regret_s:.3f}s)")
    if k_star_doubled > k_star_base:
        print("  => costlier undo pushes the optimal commit point LATER, as predicted.")
    elif k_star_doubled == k_star_base:
        print("  => k* unchanged on this grid (undo costs not the binding term here).")
    else:
        print("  => k* moved earlier — inspect summary.csv before trusting this run.")

    print(f"\nwrote {RESULTS_DIR / 'episodes.csv'}")
    print(f"wrote {RESULTS_DIR / 'summary.csv'}")
    print(f"wrote {RESULTS_DIR / 'pareto.png'} and {FIGURES_DIR / 'exp01_pareto.png'}")
    print(f"wall time: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
