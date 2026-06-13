"""Lognormal model of the delayed LLM verdict latency.

WHY lognormal: LLM round-trips are strictly positive, right-skewed, and
multiplicative in their slowdowns (queueing x tokenization x generation),
which is the textbook lognormal regime. Demo telemetry for `claude --print`
shows a ~9.4 s median with a 2-20 s spread — the synthetic default below
reproduces that shape until a real telemetry campaign replaces it.

Everything is deterministic given a seeded numpy Generator: the replay
study must be exactly reproducible, so no module-level randomness exists.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Defaults for the documented synthetic sample set (data/latency_synthetic.json).
# median 9.4 s comes from demo telemetry of `claude --print --model sonnet`
# on the short VLA prompts; sigma=0.30 puts ~99.7% of the mass in
# [median/e^0.9, median*e^0.9] ~ [3.8 s, 23 s] — the observed 2-20 s band.
SYNTHETIC_MEDIAN_S = 9.4
SYNTHETIC_SIGMA = 0.30


@dataclass(frozen=True)
class LognormalLatency:
    """ln(L) ~ Normal(mu, sigma).  sigma=0 degenerates to a point mass at
    exp(mu) — handy for hand-computable replay tests."""

    mu: float
    sigma: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.mu):
            raise ValueError(f"mu must be finite, got {self.mu}")
        if not (math.isfinite(self.sigma) and self.sigma >= 0.0):
            raise ValueError(f"sigma must be finite and >= 0, got {self.sigma}")

    # ------------------------------------------------------------- fitting
    @classmethod
    def fit(cls, samples: Sequence[float]) -> LognormalLatency:
        """MLE fit: mu/sigma are the mean/std (ddof=0) of the log-samples.

        WHY ddof=0: the lognormal MLE uses the biased (population) variance
        estimator; tests anchor on exact parameter recovery from synthetic
        logs, so the estimator choice is part of the contract.
        """
        if len(samples) == 0:
            raise ValueError("cannot fit a latency model to zero samples")
        if any(s <= 0.0 for s in samples):
            raise ValueError("latency samples must be strictly positive seconds")
        logs = np.log(np.asarray(samples, dtype=np.float64))
        return cls(mu=float(np.mean(logs)), sigma=float(np.std(logs)))

    # ------------------------------------------------------------ queries
    @property
    def median_s(self) -> float:
        return math.exp(self.mu)

    def sample(self, rng: np.random.Generator) -> float:
        """Draw one latency in seconds. All randomness flows through `rng`."""
        return float(rng.lognormal(mean=self.mu, sigma=self.sigma))

    def cdf(self, x: float) -> float:
        """P(L <= x). Degenerate sigma=0 becomes a unit step at the median."""
        if x <= 0.0:
            return 0.0
        if self.sigma == 0.0:
            return 1.0 if x >= self.median_s else 0.0
        z = (math.log(x) - self.mu) / (self.sigma * math.sqrt(2.0))
        return 0.5 * (1.0 + math.erf(z))

    def quantile(self, p: float) -> float:
        """Inverse CDF — used by exp01 to turn an error budget into a wait k.

        WHY here and not scipy: the closed form is two lines and keeps the
        design-rule arithmetic free of solver tolerances.
        """
        if not 0.0 < p < 1.0:
            raise ValueError(f"quantile requires p in (0, 1), got {p}")
        if self.sigma == 0.0:
            return self.median_s
        # Inverse error function via numpy-free rational helper is overkill;
        # statistics.NormalDist matches scipy to ~1e-12 on this range.
        from statistics import NormalDist

        return math.exp(self.mu + self.sigma * NormalDist().inv_cdf(p))


# ---------------------------------------------------------------------------
# Sample I/O and the documented synthetic default
# ---------------------------------------------------------------------------


def synthetic_samples(
    rng: np.random.Generator,
    n: int = 200,
    median_s: float = SYNTHETIC_MEDIAN_S,
    sigma: float = SYNTHETIC_SIGMA,
) -> tuple[float, ...]:
    """Deterministic synthetic latency draws (seconds), rounded to 0.1 ms.

    Rounding keeps the committed JSON diff-stable without affecting any
    statistic at the precision the study reports.
    """
    if n <= 0:
        raise ValueError(f"need at least one sample, got n={n}")
    model = LognormalLatency(mu=math.log(median_s), sigma=sigma)
    draws = rng.lognormal(mean=model.mu, sigma=model.sigma, size=n)
    return tuple(round(float(d), 4) for d in draws)


def load_samples(path: str | Path) -> tuple[float, ...]:
    """Read latency samples (seconds) from a JSON file with a `samples_s` key.

    The file format carries provenance ("synthetic": true, comment, seed) so
    nobody mistakes the synthetic default for measured telemetry; only the
    samples themselves are returned here.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "samples_s" not in raw:
        raise ValueError(f"{path}: expected a JSON object with a 'samples_s' key")
    samples = raw["samples_s"]
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{path}: 'samples_s' must be a non-empty list")
    out = tuple(float(s) for s in samples)
    if any(s <= 0.0 for s in out):
        raise ValueError(f"{path}: latency samples must be strictly positive")
    return out
