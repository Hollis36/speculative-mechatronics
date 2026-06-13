"""Experiment 02 — CDPR feed-scanning under wind, with/without the Stewart stage.

Four runs on the same feed-scanning arc (radius 0.5 m circle at z = 1.0,
one revolution in 20 s, smooth ramp-in):

    {calm, windy(2 N RMS gusts)} x {Stewart off, Stewart on}

The Stewart stage is purely kinematic, so "with/without" is a reporting
choice on the SAME two dynamics runs — which is exactly the point: the
coarse cable stage is untouched, the fine stage just absorbs its residual.

Outputs (results/exp02/ + docs/figures/):
    summary.csv            error budget of all four runs
    tensions_windy.png     six tension traces, windy run, t_min/t_max lines
    tracking_error.png     coarse vs post-Stewart error over time
    error_budget.png       bar chart, also copied to docs/figures/

Deterministic: a single fixed seed per wind condition; finishes in seconds.
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402

from specmech.cdpr.geometry import CdprGeometry  # noqa: E402
from specmech.cdpr.simulate import (  # noqa: E402
    SimResult,
    WindModel,
    make_feed_scan_trajectory,
    simulate,
)
from specmech.cdpr.stewart import StewartStage, error_budget  # noqa: E402
from specmech.cdpr.tension import allocate  # noqa: E402

SEED = 42
DURATION = 24.0          # one 20 s revolution + the 4 s ramp window
DT = 0.01
T_MIN, T_MAX = 5.0, 200.0
WINDY_RMS = 2.0
STROKE = 0.05

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "exp02"
FIGURES_DIR = ROOT / "docs" / "figures"


@dataclass(frozen=True)
class RunReport:
    """One row of the experiment summary."""

    name: str
    wind_rms: float
    stewart: bool
    coarse_rms: float
    final_rms: float
    saturation_fraction: float
    feasible_fraction: float


def run_condition(wind_rms: float) -> SimResult:
    """Simulate one wind condition with the shared seed and trajectory."""
    return simulate(
        CdprGeometry(),
        make_feed_scan_trajectory(),
        duration=DURATION,
        rng=np.random.default_rng(SEED),
        wind=WindModel(rms=wind_rms),
        dt=DT,
        t_min=T_MIN,
        t_max=T_MAX,
    )


def build_reports(results: dict[str, SimResult], stage: StewartStage) -> list[RunReport]:
    """Expand the two dynamics runs into the four {wind} x {stewart} rows."""
    reports: list[RunReport] = []
    for name, result in results.items():
        wind_rms = WINDY_RMS if name == "windy" else 0.0
        budget = error_budget(result, stage)
        feasible = float(np.mean(result.feasible))
        reports.append(
            RunReport(name, wind_rms, False, budget.coarse_rms, budget.coarse_rms, 0.0, feasible)
        )
        reports.append(
            RunReport(
                name,
                wind_rms,
                True,
                budget.coarse_rms,
                budget.fine_rms,
                budget.saturation_fraction,
                feasible,
            )
        )
    return reports


# ------------------------------------------------------------------ outputs


def write_summary(reports: list[RunReport], path: Path) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "run",
                "wind_rms_n",
                "stewart",
                "coarse_rms_m",
                "final_rms_m",
                "saturation_fraction",
                "feasible_fraction",
            ]
        )
        for r in reports:
            writer.writerow(
                [
                    r.name,
                    f"{r.wind_rms:.3f}",
                    "on" if r.stewart else "off",
                    f"{r.coarse_rms:.6f}",
                    f"{r.final_rms:.6f}",
                    f"{r.saturation_fraction:.4f}",
                    f"{r.feasible_fraction:.4f}",
                ]
            )


def plot_tensions(result: SimResult, path: Path) -> None:
    """Six tension traces for the windy run — all visibly inside [t_min, t_max]."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i in range(result.tensions.shape[1]):
        ax.plot(result.times, result.tensions[:, i], lw=0.9, label=f"cable {i + 1}")
    ax.axhline(T_MIN, color="crimson", ls="--", lw=1.2, label=f"t_min = {T_MIN:g} N")
    ax.axhline(T_MAX, color="crimson", ls=":", lw=1.2, label=f"t_max = {T_MAX:g} N")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("cable tension (N)")
    ax.set_title("Windy run: allocated cable tensions (all positive, in bounds)")
    ax.set_ylim(0.0, T_MAX * 1.08)
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tracking_error(results: dict[str, SimResult], stage: StewartStage, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, result in results.items():
        errors = result.positions - result.targets
        coarse = np.linalg.norm(errors, axis=1)
        _, remaining = stage.correct(errors)
        fine = np.linalg.norm(remaining, axis=1)
        ax.plot(result.times, 1e3 * coarse, lw=1.0, label=f"{name}: coarse")
        ax.plot(result.times, 1e3 * fine, lw=1.0, ls="--", label=f"{name}: post-Stewart")
    ax.axhline(1e3 * stage.stroke, color="gray", ls=":", lw=1.0, label="Stewart stroke")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("tracking error (mm)")
    ax.set_title("Feed-scan tracking error: coarse cable stage vs post-Stewart")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_budget(reports: list[RunReport], paths: list[Path]) -> None:
    """Grouped bars: coarse vs post-Stewart RMS for calm and windy."""
    conditions = ("calm", "windy")
    coarse = [next(r.coarse_rms for r in reports if r.name == c and not r.stewart)
              for c in conditions]
    fine = [next(r.final_rms for r in reports if r.name == c and r.stewart) for c in conditions]
    x = np.arange(len(conditions))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars_c = ax.bar(x - width / 2, [1e3 * v for v in coarse], width, label="coarse (cables only)")
    bars_f = ax.bar(x + width / 2, [1e3 * v for v in fine], width, label="post-Stewart")
    ax.bar_label(bars_c, fmt="%.2f", fontsize=8)
    ax.bar_label(bars_f, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, conditions)
    ax.set_ylabel("RMS tracking error (mm)")
    ax.set_title("Two-stage error budget (coarse cable drive vs Stewart fine stage)")
    ax.legend()
    fig.tight_layout()
    for path in paths:
        fig.savefig(path, dpi=150)
    plt.close(fig)


def print_budget_table(reports: list[RunReport]) -> None:
    header = (
        f"{'run':<7}{'wind RMS (N)':>14}{'stewart':>9}{'coarse RMS (mm)':>17}"
        f"{'final RMS (mm)':>16}{'saturation %':>14}{'feasible %':>12}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.name:<7}{r.wind_rms:>14.1f}{('on' if r.stewart else 'off'):>9}"
            f"{1e3 * r.coarse_rms:>17.3f}{1e3 * r.final_rms:>16.3f}"
            f"{100 * r.saturation_fraction:>14.1f}{100 * r.feasible_fraction:>12.1f}"
        )


def hover_tension() -> float:
    """Headline number: per-cable tension holding the 5 kg cabin at center."""
    geo = CdprGeometry()
    sol = allocate(geo.structure_matrix(np.array([0.0, 0.0, 1.0])), np.array([0.0, 0.0, 5.0 * 9.81]))
    return float(sol.tensions[0])


def main() -> None:
    start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    stage = StewartStage(stroke=STROKE)

    results = {"calm": run_condition(0.0), "windy": run_condition(WINDY_RMS)}
    reports = build_reports(results, stage)

    write_summary(reports, RESULTS_DIR / "summary.csv")
    plot_tensions(results["windy"], RESULTS_DIR / "tensions_windy.png")
    plot_tracking_error(results, stage, RESULTS_DIR / "tracking_error.png")
    plot_error_budget(
        reports, [RESULTS_DIR / "error_budget.png", FIGURES_DIR / "exp02_error_budget.png"]
    )

    print("exp02 — CDPR feed-scan tracking (seed", SEED, ")")
    print(f"static hover tension at center: {hover_tension():.3f} N per cable\n")
    print_budget_table(reports)
    print(f"\nwrote {RESULTS_DIR}/summary.csv and 3 figures")
    print(f"wall time: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
