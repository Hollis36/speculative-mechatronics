<div align="center">

# Speculative Mechatronics

**One control idea, instantiated three times on a MacBook-scale testbed:
cheap-and-fast in the foreground, expensive-and-precise in the background.**

Commitment policies for physical actions under LLM latency · FAST-style
six-cable feed cabin with positive-tension QP · electromechanical coupling
from placement error to array gain.

[![CI](https://github.com/Hollis36/speculative-mechatronics/actions/workflows/tests.yml/badge.svg)](https://github.com/Hollis36/speculative-mechatronics/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

*State Key Laboratory of Electromechanical Integrated Manufacturing of
High-performance Electronic Equipment,
School of Electro-Mechanical Engineering, Xidian University,
Xi'an, Shaanxi 710071, China*

</div>

---

## The thesis

A foundation model needs seconds to parse a sentence; a 60 fps control loop
has 16 ms. A cable-driven coarse stage covers tens of metres; the precision
budget lives in a Stewart platform with centimetres of stroke. A robot arm
places antenna elements with millimetre errors; the electromagnetic
performance is recovered by re-grasping, not by chasing micron tolerances.
All three are the same design: **a cheap, fast, coarse stage acts
immediately in the foreground while an expensive, slow, precise stage
refines in the background — and the engineering content is deciding how
much to commit before the slow stage reports back.**

| Layer | Fast / coarse stage | Slow / fine stage | Coupling quantity |
|---|---|---|---|
| 1 — cognition | 1 ms keyword preflight | ~9 s LLM verdict | commitment depth |
| 2 — structure | 6-cable parallel drive | Stewart fine stage | residual pose error |
| 3 — EM coupling | arm placement (mm errors) | re-grasp compensation | array gain loss |

This is the lab's electromechanical-coupling programme in miniature: layer 2
is the structural side (the FAST feed-support architecture), layer 3 couples
the structural displacement field to electromagnetic performance, and
layer 1 asks the same coarse-to-fine question about cognition itself.

## Layer 1 — irreversibility-aware commitment under LLM latency

`specmech/cognition` — a hybrid VLA pipeline (deterministic keyword
preflight + slow LLM reviewer, inherited from
[newton-vla-demo](https://github.com/Hollis36/newton-vla-demo)) currently
commits the arm to the preflight parse immediately and unconditionally.
This layer turns that choice into the object of study: **how much physical
action should you commit before the semantic verifier returns?**

- Policies: `ImmediateFull` (the demo baseline), `WaitK`,
  `ReversiblePrefix` (execute only motion that can be cheaply rewound;
  hold the irreversible suffix), `ConfidenceGated`.
- Costs: per-action reversibility classes (pick is reversible, place is
  semi, stacking is not), undo seconds and task regret — designed to be
  re-measured in the Newton rigid-body sim rather than assumed.
- Evaluation: analytic replay of **168 labelled noisy-ASR transcripts**
  (provenance documented in `data/transcripts.jsonl`) against a lognormal
  LLM-latency model (median 9.4 s, synthetic until a telemetry campaign
  replaces it — flagged as such in `data/latency_synthetic.json`).

Headline numbers (`make exp01`, 168 episodes × 17 policy configurations,
seeded): preflight agrees with the clean-text truth on **95.2 %** of
episodes; `ReversiblePrefix` reaches first-correct-motion in **0.58 s with
zero erroneous commitments** (its waste shows up honestly as 3.0 s mean
regret); the regret-optimal `WaitK` sits at **k\* = 0.5 s** on this cost
table, and doubling all undo costs does not move k\* — with a 95 %-accurate
preflight, undo cost is not the binding term. The experiment prints the
full design rule and writes the latency-vs-error Pareto frontier:

<p align="center"><img src="docs/figures/exp01_pareto.png" width="72%"></p>

**Positioning (honest):** speculative execution for *digital* LLM agents is
a crowded field ([Speculative Actions](https://arxiv.org/abs/2510.04371),
[Cost-Aware Speculative Execution](https://arxiv.org/abs/2606.07846),
[Revisable by Design](https://arxiv.org/abs/2604.23283)), and asynchronous
VLA execution handles latency at the trajectory level
([Real-Time Chunking](https://arxiv.org/abs/2506.07339)). The niche here is
the **physical-irreversibility-aware commit-depth decision at semantic
action boundaries**, with costs that are measurable in simulation. No
"first-ever" claims; see [docs/ROADMAP.md](docs/ROADMAP.md) for the
related-work map.

## Layer 2 — six-cable feed cabin with positive-tension allocation

`specmech/cdpr` — a FAST-telescope-inspired cable-driven parallel robot:
six towers on a 3 m circle drive a 5 kg cabin through a feed-scanning arc.
Cables can only pull, so every control step solves a quadratic program

> min ‖t − t_ref‖² s.t. A(p) t = w_req, 5 N ≤ t ≤ 200 N

with graceful infeasibility reporting (the solver returns best-effort
tensions and a residual instead of raising). Wind gusts are an
Ornstein–Uhlenbeck process; on top of the coarse cable stage sits a
±5 cm-stroke Stewart fine stage — the structural echo of layer 1's
fast/slow split.

Headline numbers (`make exp02`, seeded): static hover allocates
**18.280 N per cable**, matching the closed-form mg/(6·u_z) to 1e-12;
under 2 N-RMS gusts the coarse stage tracks with 21.2 mm RMS error and the
Stewart stage takes it to **0.30 mm (a 70× reduction)** while saturating
only 1.4 % of the time; tension allocation stays feasible on 100 % of
steps in all runs.

<p align="center"><img src="docs/figures/exp02_error_budget.png" width="72%"></p>

## Layer 3 — placement error → array gain → re-grasp compensation

`specmech/emcoupling` — the stacked blocks of the classroom demo become the
elements of a phased array (N elements, 10 GHz, λ/2 spacing as a scaled
stand-in for the cm-scale blocks). Placement errors along boresight turn
into phase errors `k·δz`; the module derives and tests the discrete
Ruze-like small-error law and closes the loop: measure the worst element,
re-grasp it with better precision, verify before committing the new pose.

Headline numbers (`make exp03`, seeded): σ_z = 1 mm costs **0.17 dB** of
broadside gain; σ_z = 5 mm costs 4.5 dB; the compensation loop recovers a
4.0 dB two-element loss to 0.0 dB in **two re-grasps** and a 1.4 dB
eight-element loss to 0.2 dB in five. Manufacturing precision →
electromagnetic performance → online compensation, on a desk.

<p align="center"><img src="docs/figures/exp03_compensation.png" width="72%"></p>

## Quick start

```bash
# Newton is pre-release and not on PyPI — clone it as a sibling.
git clone https://github.com/Hollis36/speculative-mechatronics.git
git clone https://github.com/newton-physics/newton.git
cd speculative-mechatronics
uv sync --extra dev

make test-ci    # 224 newton-free tests (what CI runs)
make test       # full 303-test suite against the sibling Newton clone
make exp01      # commitment-policy Pareto study      (~1 s)
make exp02      # feed-cabin tracking + error budget  (~1 s)
make exp03      # array gain compensation loop        (~1 s)
```

All experiments are seeded and deterministic; re-running reproduces the
committed figures byte-for-byte sans timestamps.

## Repository map

```
specmech/core/        infrastructure ported from newton-vla-demo: Newton
                      physics world, IK, task executor, keyword VLA parser,
                      telemetry, pure-text ASR normalization (textnorm)
specmech/cognition/   policies, latency model, cost table, replay, Pareto
specmech/cdpr/        geometry, tension QP, OU-wind dynamics, Stewart stage
specmech/emcoupling/  array factor + closed-loop re-grasp compensation
experiments/          exp01–exp03 + the transcript-dataset builder
data/                 168-row labelled transcript set + latency samples
                      (both with explicit provenance metadata)
docs/                 ROADMAP, design spec, committed figures
```

## Lineage

This repository is a research fork of
[newton-vla-demo](https://github.com/Hollis36/newton-vla-demo), the
3-minute classroom demo of embodied AI on a MacBook. The demo stays frozen
as a teaching artefact; the infrastructure it validated (60 fps Newton
XPBD loop, hybrid preflight+LLM pipeline, telemetry, 49-template command
vocabulary) was ported here as `specmech.core` and turned into research
instruments. Related-work anchors for layer 3 are the lab's programme:
position-error phased-array evaluation
([Wang et al., 2016](https://journals.sagepub.com/doi/abs/10.3233/JAE-150170))
and the electromechanical-coupling monograph (Duan & Zhang, *IEEE Press*,
2023).

## License

MIT — see [LICENSE](LICENSE). Cite via [CITATION.cff](CITATION.cff).
