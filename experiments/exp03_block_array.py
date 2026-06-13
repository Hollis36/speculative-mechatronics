#!/usr/bin/env python3
"""exp03 — stacked blocks as a phased array: placement error -> gain loss -> re-grasp.

Layer-3 study (specmech.emcoupling). The arm builds an N-element linear
array out of blocks; its millimetre placement errors degrade array gain;
the compensation loop re-grasps the worst block until the gain is back
within spec. Three panels, one figure:

  (a) |AF(theta)| pattern overlay: ideal vs perturbed vs compensated, N=8;
  (b) mean broadside gain loss vs sigma_z (Monte Carlo, error bars) with
      the quadratic small-error law and the exact Gaussian-ensemble
      (discrete Ruze) law overlaid;
  (c) compensation convergence (loss vs iteration) for N=2 — the
      two-block classroom story — and N=8.

WHY f = 10 GHz (lam = 30 mm, d = lam/2 = 15 mm)
------------------------------------------------
The classroom blocks are cm-scale and the arm's measurable placement
errors are 1-10 mm. A real array at this element pitch would be X-band.
The physics that matters is *dimensionless*: gain loss depends only on
k*sigma_z = 2*pi*sigma_z/lam, so choosing the frequency fixes which
error magnitudes are interesting. At 10 GHz a 1 mm error is lam/30
(k*sigma = 0.21 -> ~0.17 dB, just noticeable) and 5 mm is lam/6
(k*sigma = 1.05 -> ~3.8 dB, severe): the demo's measurable 1-10 mm
errors sweep exactly the 0.1-3+ dB regime that precision phased-array
manufacturing fights over with um-mm tolerances at higher frequencies.
The blocks are therefore a *scaled analogue* — we match the
error-to-wavelength ratio, not the absolute dimensions.

Fully deterministic (fixed seeds), runs in well under 60 s, writes
results/exp03/ (CSVs + figure) and docs/figures/exp03_compensation.png.
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from specmech.emcoupling import array_factor as afm
from specmech.emcoupling import compensation as comp

matplotlib.use("Agg")

# --- RF geometry (see module docstring for the scaling argument) -----------
WAVELENGTH_M = 0.030  # f ~ 10 GHz; rounded from c/f = 29.98 mm for clean numbers
SPACING_M = WAVELENGTH_M / 2

# --- seeds: fixed, chosen for legible demo traces (not cherry-picked
# physics — panel (b) uses 600 trials per point and is seed-insensitive).
SEED_PATTERN_N8 = 6  # N=8: 1.42 dB initial loss, 5 accepted re-grasps
SEED_TRACE_N2 = 1  # N=2: 4.02 dB initial loss, fixed in 2 re-grasps
SEED_SWEEP = 20260612

# --- campaign parameters ----------------------------------------------------
N_DEMO = 8
SIGMA_PLACE_M = 3e-3  # blind pick-and-place error, ~typical for the arm
SIGMA_REGRASP_M = 0.8e-3  # visually servoed re-grasp residual
THRESHOLD_DB = 0.3
SWEEP_SIGMAS_MM = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
SWEEP_TRIALS = 600

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results" / "exp03"
FIGURES_DIR = ROOT / "docs" / "figures"


# ---------------------------------------------------------------------------
# Panel (a): pattern overlay
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatternData:
    theta_deg: np.ndarray
    ideal_db: np.ndarray
    perturbed_db: np.ndarray
    compensated_db: np.ndarray
    outcome: comp.CompensationOutcome


def _pattern_db(errors: object, n: int, theta: np.ndarray) -> np.ndarray:
    mag = np.abs(afm.array_factor(theta, errors, n, SPACING_M, WAVELENGTH_M))
    return 20.0 * np.log10(np.maximum(mag, 1e-6))  # -120 dB floor, plot clips at -40


def run_pattern_overlay() -> PatternData:
    config = comp.CompensationConfig(
        n=N_DEMO,
        d=SPACING_M,
        lam=WAVELENGTH_M,
        sigma_place=SIGMA_PLACE_M,
        sigma_regrasp=SIGMA_REGRASP_M,
        threshold_db=THRESHOLD_DB,
        max_iterations=20,
    )
    outcome = comp.run_compensation(config, np.random.default_rng(SEED_PATTERN_N8))
    theta = np.linspace(-math.pi / 2, math.pi / 2, 1441)
    return PatternData(
        theta_deg=np.degrees(theta),
        ideal_db=_pattern_db(afm.zero_errors(N_DEMO), N_DEMO, theta),
        perturbed_db=_pattern_db(np.asarray(outcome.initial_errors), N_DEMO, theta),
        compensated_db=_pattern_db(np.asarray(outcome.final_errors), N_DEMO, theta),
        outcome=outcome,
    )


# ---------------------------------------------------------------------------
# Panel (b): Monte Carlo gain loss vs sigma_z
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SweepRow:
    sigma_z_mm: float
    trials: int
    mean_loss_db: float  # mean of per-trial dB losses (what the error bars show)
    std_loss_db: float
    power_mean_loss_db: float  # -10*log10(mean power); converges to the Ruze law
    quadratic_law_db: float
    ruze_law_db: float


def run_sigma_sweep() -> tuple[SweepRow, ...]:
    """Per-trial losses via the public gain_loss_db (both axes drawn — dx is
    provably irrelevant at broadside, keeping it is the honest model).

    Note the deliberate distinction between the two MC summaries: the mean
    of per-trial dB losses sits *above* the dB of the mean power at large
    sigma (Jensen's inequality, -log is convex); only the power mean is
    what the ensemble Ruze law predicts. Both are recorded.
    """
    rng = np.random.default_rng(SEED_SWEEP)
    rows: list[SweepRow] = []
    for sigma_mm in SWEEP_SIGMAS_MM:
        sigma = sigma_mm * 1e-3
        losses = np.empty(SWEEP_TRIALS)
        for t in range(SWEEP_TRIALS):
            errors = rng.normal(0.0, sigma, size=(N_DEMO, 2))
            losses[t] = afm.gain_loss_db(errors, N_DEMO, SPACING_M, WAVELENGTH_M)
        mean_power = float(np.mean(10.0 ** (-losses / 10.0)))
        rows.append(
            SweepRow(
                sigma_z_mm=sigma_mm,
                trials=SWEEP_TRIALS,
                mean_loss_db=float(losses.mean()),
                std_loss_db=float(losses.std()),
                power_mean_loss_db=-10.0 * math.log10(mean_power),
                quadratic_law_db=afm.quadratic_loss_db(sigma, N_DEMO, WAVELENGTH_M),
                ruze_law_db=afm.ruze_loss_db(sigma, N_DEMO, WAVELENGTH_M),
            )
        )
    return tuple(rows)


# ---------------------------------------------------------------------------
# Panel (c): convergence traces
# ---------------------------------------------------------------------------


def run_two_block_trace() -> comp.CompensationOutcome:
    """The two-block classroom story: one badly placed block halves the
    coherent sum; one careful re-grasp restores it."""
    config = comp.CompensationConfig(
        n=2,
        d=SPACING_M,
        lam=WAVELENGTH_M,
        sigma_place=4e-3,
        sigma_regrasp=1e-3,
        threshold_db=0.2,
        max_iterations=15,
    )
    return comp.run_compensation(config, np.random.default_rng(SEED_TRACE_N2))


def loss_path(outcome: comp.CompensationOutcome) -> tuple[float, ...]:
    """Loss vs iteration, with iteration 0 = the initial blind placement."""
    return (outcome.initial_loss_db, *(s.loss_after_db for s in outcome.trace))


# ---------------------------------------------------------------------------
# Output: CSVs and the combined figure
# ---------------------------------------------------------------------------


def write_pattern_csv(path: Path, data: PatternData) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["theta_deg", "ideal_db", "perturbed_db", "compensated_db"])
        for row in zip(
            data.theta_deg, data.ideal_db, data.perturbed_db, data.compensated_db, strict=True
        ):
            writer.writerow([f"{v:.6f}" for v in row])


def write_sweep_csv(path: Path, rows: tuple[SweepRow, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["sigma_z_mm", "trials", "mean_loss_db", "std_loss_db",
             "power_mean_loss_db", "quadratic_law_db", "ruze_law_db"]
        )
        for r in rows:
            writer.writerow(
                [r.sigma_z_mm, r.trials, f"{r.mean_loss_db:.6f}", f"{r.std_loss_db:.6f}",
                 f"{r.power_mean_loss_db:.6f}", f"{r.quadratic_law_db:.6f}",
                 f"{r.ruze_law_db:.6f}"]
            )


def write_trace_csv(path: Path, outcomes: dict[int, comp.CompensationOutcome]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["n_elements", "iteration", "worst_element",
             "loss_before_db", "loss_after_db", "accepted"]
        )
        for n, outcome in outcomes.items():
            writer.writerow([n, 0, "", "", f"{outcome.initial_loss_db:.6f}", ""])
            for s in outcome.trace:
                writer.writerow(
                    [n, s.iteration, s.worst_element,
                     f"{s.loss_before_db:.6f}", f"{s.loss_after_db:.6f}", int(s.accepted)]
                )


def make_figure(
    pattern: PatternData,
    sweep: tuple[SweepRow, ...],
    traces: dict[int, comp.CompensationOutcome],
    paths: tuple[Path, ...],
) -> None:
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(15.0, 4.4), layout="constrained")
    out = pattern.outcome

    # (a) pattern overlay
    ax_a.plot(pattern.theta_deg, pattern.ideal_db, color="0.45", lw=1.2, label="ideal")
    ax_a.plot(pattern.theta_deg, pattern.perturbed_db, color="#d62728", lw=1.4,
              label=f"perturbed ({out.initial_loss_db:.2f} dB loss)")
    ax_a.plot(pattern.theta_deg, pattern.compensated_db, color="#2ca02c", lw=1.4,
              label=f"compensated ({out.final_loss_db:.2f} dB loss)")
    ax_a.set(xlim=(-90, 90), ylim=(-40, 2), xlabel="theta from broadside (deg)",
             ylabel="|AF| (dB)", title=f"(a) N={N_DEMO} pattern, sigma_place=3 mm")
    ax_a.legend(loc="lower center", fontsize=8)
    ax_a.grid(alpha=0.3)

    # (b) gain loss vs sigma_z
    sig = np.array([r.sigma_z_mm for r in sweep])
    ax_b.errorbar(sig, [r.mean_loss_db for r in sweep], yerr=[r.std_loss_db for r in sweep],
                  fmt="o", ms=4, capsize=3, color="#1f77b4",
                  label=f"MC mean +/- std ({SWEEP_TRIALS} trials)")
    fine = np.linspace(0.0, sig.max(), 200)
    quad = [afm.quadratic_loss_db(s * 1e-3, N_DEMO, WAVELENGTH_M) for s in fine]
    ruze = [afm.ruze_loss_db(s * 1e-3, N_DEMO, WAVELENGTH_M) for s in fine]
    ax_b.plot(fine, quad, "--", color="#ff7f0e", label="quadratic small-error law")
    ax_b.plot(fine, ruze, ":", color="0.3", label="exact Gaussian ensemble (Ruze)")
    ax_b.set(xlabel="sigma_z (mm)", ylabel="broadside gain loss (dB)",
             title=f"(b) loss vs placement error, N={N_DEMO}, f=10 GHz")
    ax_b.legend(fontsize=8)
    ax_b.grid(alpha=0.3)

    # (c) convergence traces
    for (n, outcome), color in zip(traces.items(), ("#9467bd", "#2ca02c"), strict=True):
        path = loss_path(outcome)
        ax_c.plot(range(len(path)), path, marker="o", ms=4, color=color,
                  label=f"N={n} (threshold {outcome.config.threshold_db} dB)")
        ax_c.axhline(outcome.config.threshold_db, color=color, ls="--", lw=0.8, alpha=0.6)
    ax_c.set(xlabel="re-grasp iteration (0 = initial placement)",
             ylabel="broadside gain loss (dB)", title="(c) compensation convergence")
    ax_c.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax_c.legend(fontsize=8)
    ax_c.grid(alpha=0.3)

    for path in paths:
        fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    pattern = run_pattern_overlay()
    sweep = run_sigma_sweep()
    traces = {2: run_two_block_trace(), N_DEMO: pattern.outcome}

    write_pattern_csv(RESULTS_DIR / "pattern_overlay.csv", pattern)
    write_sweep_csv(RESULTS_DIR / "gain_loss_vs_sigma.csv", sweep)
    write_trace_csv(RESULTS_DIR / "compensation_traces.csv", traces)
    make_figure(pattern, sweep, traces,
                (FIGURES_DIR / "exp03_compensation.png",
                 RESULTS_DIR / "exp03_compensation.png"))

    by_sigma = {r.sigma_z_mm: r for r in sweep}
    elapsed = time.perf_counter() - t0
    print(f"exp03: block array as phased array — N={N_DEMO}, f=10 GHz "
          f"(lam={WAVELENGTH_M*1e3:.0f} mm, d={SPACING_M*1e3:.0f} mm)")
    for mm in (1.0, 5.0):
        r = by_sigma[mm]
        print(f"  sigma_z = {mm:.0f} mm -> mean loss {r.mean_loss_db:.2f} +/- "
              f"{r.std_loss_db:.2f} dB  (quadratic law {r.quadratic_law_db:.2f} dB, "
              f"exact ensemble {r.ruze_law_db:.2f} dB)")
    for n, outcome in traces.items():
        print(f"  compensation N={n}: {outcome.initial_loss_db:.2f} dB -> "
              f"{outcome.final_loss_db:.2f} dB in {len(outcome.trace)} re-grasp(s) "
              f"(threshold {outcome.config.threshold_db} dB, converged={outcome.converged})")
    print(f"  wrote {RESULTS_DIR.relative_to(ROOT)}/ (3 CSVs + figure) and "
          f"{(FIGURES_DIR / 'exp03_compensation.png').relative_to(ROOT)}")
    print(f"  wall time: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
