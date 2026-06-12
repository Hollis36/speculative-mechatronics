# Speculative Mechatronics — Design Spec

Date: 2026-06-12
Status: approved (user-amended scope: complete project, lab identity)

## 1. Identity and narrative

Public repository `Hollis36/speculative-mechatronics`, English README.
Research fork of `newton-vla-demo` (which stays frozen as the teaching
demo). Developed at the **State Key Laboratory of Electromechanical
Integrated Manufacturing of High-performance Electronic Equipment, School
of Electro-Mechanical Engineering, Xidian University** — and built to
showcase the lab's signature thesis: *mechanical structure determines
electromagnetic performance, and the two fields must be designed as one
coupled system* (Duan's electromechanical coupling programme).

Unifying control idea, instantiated three times: **cheap-and-fast in the
foreground, expensive-and-precise in the background**.

| Layer | Fast/coarse stage | Slow/fine stage | Coupling quantity |
|-------|-------------------|-----------------|-------------------|
| 1 cognition | 1 ms keyword preflight | ~9 s LLM reviewer | commitment depth |
| 2 structure | 6-cable coarse drive | Stewart fine stage | residual pose error |
| 3 EM coupling | arm placement (mm error) | re-grasp compensation | array gain loss |

## 2. Positioning (per novelty check, 2026-06-12)

GPT-5.4 cross-verified novelty: 5/10, PROCEED WITH CAUTION.

- Do NOT claim "first speculative execution for robots" (crowded:
  Speculative Actions 2510.04371, Cost-Aware SpecExec 2606.07846,
  Revisable by Design 2604.23283, RTC 2506.07339 and successors).
- Sell layer 1 as **physical-irreversibility-aware commit-depth control
  under delayed semantic verification**; the headline deliverable is the
  *design rule*: optimal commit depth/threshold as a function of latency
  CDF, disagreement rate, and undo/regret costs.
- Cost matrices are **measured in simulation** (Newton rigid-body undo
  times), not hand-assumed — this is the infrastructure advantage.
- Layers 2–3 make no novelty claims: they are honest engineering +
  pedagogy anchored to established literature (CDPR tension allocation;
  Duan school EM coupling, e.g. Wang et al. 2016 position-error phased
  arrays; Duan & Zhang 2023 IEEE Press monograph).
- Venue expectation: workshop / systems-education first.

## 3. Architecture

Single package, subpackage per research layer (approach A):

```
specmech/
  core/        ported from demo_live: config, physics, control, ik,
               tasks, pipeline, telemetry, vla, textnorm (pure-text
               fuzzy_snap extracted from voice.py)
  cognition/   policies, latency, costs, replay, pareto
  cdpr/        geometry, tension (QP), simulate (dynamics + wind),
               stewart (fine stage)
  emcoupling/  array_factor, compensation (closed loop)
  tests/       ported core tests + one test module per new file
experiments/   exp01_commitment_replay, exp02_cdpr_tracking,
               exp03_block_array — runnable, write results/ + figures
data/          transcripts.jsonl (consolidated noisy-ASR eval set with
               provenance), latency samples (synthetic, documented)
docs/          ROADMAP.md, figures/ (curated committed figures)
```

Conventions: Python 3.12, uv, unittest, ruff, Makefile mirroring
newton-vla-demo; newton-free CI subset; sibling Newton clone for the
core physics tests. Immutable-style code (no mutation of inputs),
dataclasses, type hints, files ≤ ~400 lines.

## 4. Layer 1 — cognition (complete)

- `policies.py`: `CommitmentPolicy` protocol — decide(preflight result,
  confidence, elapsed, llm_arrived) → {COMMIT_FULL, COMMIT_PREFIX, WAIT}.
  Implementations: ImmediateFull (baseline = demo behaviour), WaitK(k),
  ReversiblePrefix (hedging via per-action reversibility classes),
  ConfidenceGated(tau).
- `latency.py`: lognormal latency model; fit-from-samples + documented
  synthetic default (median 9.4 s from demo telemetry); deterministic
  sampling via seeded Generator.
- `costs.py`: per-action cost matrix (undo seconds, regret); two modes:
  ASSUMED (documented defaults) and MEASURED (loadable from a JSON file
  produced by a Newton measurement script).
- `replay.py`: replays labelled noisy transcripts through preflight
  (core.vla keyword parser after core.textnorm.fuzzy_snap) vs. ground
  truth as the LLM answer arriving at sampled latency; the policy decides
  commitment over time; outputs per-episode records.
- `pareto.py`: aggregate to (mean time-to-correct-motion, erroneous
  commitment rate, total regret); extract Pareto-efficient policy
  configurations.
- `exp01`: sweep policies × parameters on the eval set; CSV + Pareto
  figure + a printed design rule fitted from the sweep.

## 5. Layer 2 — cdpr (complete)

- 3-DOF point-mass feed cabin driven by 6 cables from FAST-style tower
  anchors (redundancy 3); gravity keeps the cable set tensionable.
- `geometry.py`: anchor layout, cable unit vectors, structure matrix A.
- `tension.py`: positive-tension allocation QP — min ||t − t_ref||² s.t.
  A t = w, t_min ≤ t ≤ t_max (cables pull only); scipy-based solver with
  feasibility diagnostics.
- `simulate.py`: semi-implicit integration of cabin dynamics under
  allocated tensions + gusty wind disturbance (Ornstein–Uhlenbeck);
  PD trajectory tracking of a feed-scanning arc.
- `stewart.py`: bounded fine-correction stage (±stroke) on top of the
  coarse cable stage; reports the two-level error budget (coarse residual
  vs. post-Stewart residual) — the structural echo of layer 1.
- `exp02`: tracking run with/without wind, with/without Stewart stage;
  tension time-series (all positive), error-budget figure.

## 6. Layer 3 — emcoupling (complete)

- `array_factor.py`: N-element linear array; position errors → phase
  errors → array factor; peak gain loss (dB) and beam pointing shift.
  Analytic anchors in tests (zero error → 0 dB; λ/2 broadside nulls;
  small-error quadratic regime).
- `compensation.py`: closed loop — place blocks with placement error σ,
  evaluate gain loss, re-grasp the worst element if loss > threshold,
  shrinking error per re-grasp; trace until within spec. Miniature of
  "manufacturing precision → EM performance → online compensation".
- `exp03`: pattern overlay (ideal vs. perturbed vs. compensated), gain
  loss vs. placement σ curve, compensation convergence trace.

## 7. Data

- `data/transcripts.jsonl`: consolidated from test_voice_fuzzy cases,
  test_vla_parser ground truths, and the 49 canonical demo templates
  (+deterministic noisy variants via the documented phonetic confusion
  table, reversed). Each row: {text, expected_action, expected_colors,
  source}. Honest provenance; no inflated counts.
- `data/latency_synthetic.json`: documented synthetic lognormal samples
  (seeded), marked as synthetic until real telemetry accumulates.

## 8. Engineering

MIT license; CITATION.cff with lab affiliation; CI = ruff + newton-free
subset; README badges CI/license/python only. README sections: identity,
unifying thesis table, three layers with figures, quick start, repo map,
positioning & related work, lab lineage paragraph, citation.

## 9. Out of scope (roadmap)

Full 6-DOF rigid-cabin CDPR with 8 cables; wind-field models beyond OU;
live integration back into the classroom demo UI; voice/mic capture;
GitHub Pages site; real-telemetry latency collection campaign.
