# Roadmap

Three research cycles, in priority order. v0 (this repository as first
published) ships working instruments for all three layers; the cycles below
deepen them to publishable results. Venue expectation per the 2026-06-12
novelty check: workshop / systems-education first.

## Cycle 1 — cognition: from instrument to design rule (~2 weeks)

The falsifiable question: *given the LLM latency distribution and the
preflight↔LLM disagreement cost matrix (undo time, task regret), where is
the optimal commitment threshold?*

- **Measured cost matrix.** Replace the ASSUMED per-action undo costs with
  wall-clock measurements from the Newton rigid-body sim (`specmech.core`
  already runs the arm + real blocks): script each action class, force a
  mid-action abort, measure the rewind. `CostTable.from_json` is the entry
  point — the measurement campaign writes that JSON.
- **One formal result.** Closed-form optimal wait threshold under the
  lognormal latency model for the two-action cost matrix (the
  `k* = F^{-1}(1 − ε/d)` rule printed by exp01, derived properly with the
  regret objective and conditions under which undo costs become binding).
- **Confidence estimator.** The current proxy (fuzzy_snap edit distance)
  measures transcript trust, not semantic trust. Calibrate against the
  dataset; study ConfidenceGated on the calibrated curve.
- **Beyond replay.** Drive commitments through the Newton sim so erroneous
  commitments topple real (simulated) towers — measured, not modelled,
  consequences.
- **Real latency telemetry.** Run a collection campaign on the live demo
  (`claude --print` under classroom network conditions) and retire
  `data/latency_synthetic.json`.

Positioning constraints (from the novelty check — do not violate):
no "first speculative execution for robots" claims; the contribution is
**physical-irreversibility-aware commit-depth control under delayed
semantic verification**, and the headline deliverable is the design rule.
Cite and differentiate: Speculative Actions (arXiv 2510.04371), Cost-Aware
Speculative Execution (2606.07846), Revisable by Design (2604.23283),
Real-Time Chunking (2506.07339), Incremental NLU for online motion
planning (2508.06095); classics: wait-k simultaneous MT (Ma et al. 2019),
metareasoning/optimal stopping (Russell & Wefald), reversibility-aware RL
(Grinsztajn et al. 2021).

## Cycle 2 — structure: from point mass to FAST-faithful (~4–6 weeks)

- 6-DOF rigid cabin with 8 cables (wrench-closure analysis; the current
  3-DOF/6-cable model documents this as its limit).
- Catenary cable model (sag matters at FAST scale) and cable elasticity.
- Spatially-correlated wind field instead of per-axis OU.
- MPC trajectory tracking to compare against the PD baseline.
- Workspace analysis: tension-feasible workspace volume vs. t_min/t_max.
- Anchors: Pott, *Cable-Driven Parallel Robots* (Springer); Gosselin's
  tension-distribution line; the FAST feed-support system papers (Duan's
  group). Engineering + pedagogy positioning — no novelty claims.

## Cycle 3 — EM coupling: close the loop on the real demo (~1 week)

- Planar (x, z) placement errors with beam scanning, not just boresight.
- Mutual coupling between elements (the current model is array-factor
  only; say so wherever the numbers are quoted).
- Integrate with the live classroom demo: the arm measures its own
  placement error (it already knows grasp/release poses), the overlay
  shows the live pattern, and a re-grasp is triggered by the gain
  threshold — the toppling-tower experiment's electromagnetic sibling.
- Anchors: Wang et al. 2016 (position-error phased arrays, SAGE
  10.3233/JAE-150170); Duan & Zhang 2023 (IEEE Press monograph);
  classic array tolerance theory (Ruze).

## Engineering debt

- GitHub Pages site (the demo repo's playbook applies).
- Coverage reporting in CI.
- A `measure_costs.py` experiment is the gating item for Cycle 1.
