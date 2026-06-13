"""Unit tests for the lognormal latency model and the synthetic sample file."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np

from specmech.cognition.latency import (
    LognormalLatency,
    load_samples,
    synthetic_samples,
)

_DATA = Path(__file__).resolve().parents[2] / "data"


class FitTest(unittest.TestCase):
    """MLE fit must recover known parameters from synthetic log-samples."""

    def test_fit_recovers_parameters(self) -> None:
        rng = np.random.default_rng(7)
        samples = rng.lognormal(mean=2.0, sigma=0.5, size=20_000)
        model = LognormalLatency.fit(tuple(float(s) for s in samples))
        self.assertAlmostEqual(model.mu, 2.0, delta=0.02)
        self.assertAlmostEqual(model.sigma, 0.5, delta=0.02)

    def test_fit_is_exact_on_constructed_logs(self) -> None:
        """Two samples with known logs: mu = mean, sigma = population std."""
        samples = (math.e, math.e**3)  # logs are 1 and 3
        model = LognormalLatency.fit(samples)
        self.assertAlmostEqual(model.mu, 2.0, places=12)
        self.assertAlmostEqual(model.sigma, 1.0, places=12)

    def test_fit_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            LognormalLatency.fit(())

    def test_fit_rejects_non_positive(self) -> None:
        with self.assertRaises(ValueError):
            LognormalLatency.fit((1.0, 0.0, 2.0))


class CdfTest(unittest.TestCase):
    def test_cdf_at_median_is_half(self) -> None:
        model = LognormalLatency(mu=math.log(9.4), sigma=0.3)
        self.assertAlmostEqual(model.cdf(9.4), 0.5, places=12)

    def test_cdf_zero_below_support(self) -> None:
        model = LognormalLatency(mu=2.0, sigma=0.5)
        self.assertEqual(model.cdf(0.0), 0.0)
        self.assertEqual(model.cdf(-3.0), 0.0)

    def test_cdf_monotone(self) -> None:
        model = LognormalLatency(mu=math.log(9.4), sigma=0.3)
        xs = [0.5, 2.0, 5.0, 9.4, 15.0, 30.0]
        cdfs = [model.cdf(x) for x in xs]
        self.assertEqual(cdfs, sorted(cdfs))

    def test_degenerate_sigma_is_step_function(self) -> None:
        model = LognormalLatency(mu=math.log(2.0), sigma=0.0)
        self.assertEqual(model.cdf(1.99), 0.0)
        self.assertEqual(model.cdf(2.0), 1.0)

    def test_quantile_inverts_cdf(self) -> None:
        model = LognormalLatency(mu=math.log(9.4), sigma=0.3)
        for p in (0.05, 0.5, 0.95):
            self.assertAlmostEqual(model.cdf(model.quantile(p)), p, places=9)


class SampleTest(unittest.TestCase):
    def test_sampling_is_deterministic_under_seed(self) -> None:
        model = LognormalLatency(mu=math.log(9.4), sigma=0.3)
        a = [model.sample(np.random.default_rng(42)) for _ in range(1)]
        b = [model.sample(np.random.default_rng(42)) for _ in range(1)]
        self.assertEqual(a, b)

    def test_degenerate_sigma_samples_the_median(self) -> None:
        """sigma=0 gives a point mass — the hook replay tests rely on."""
        model = LognormalLatency(mu=math.log(2.0), sigma=0.0)
        value = model.sample(np.random.default_rng(0))
        self.assertAlmostEqual(value, 2.0, places=12)

    def test_synthetic_samples_deterministic_and_positive(self) -> None:
        a = synthetic_samples(np.random.default_rng(20260612), n=50)
        b = synthetic_samples(np.random.default_rng(20260612), n=50)
        self.assertEqual(a, b)
        self.assertTrue(all(s > 0.0 for s in a))

    def test_synthetic_samples_rejects_bad_n(self) -> None:
        with self.assertRaises(ValueError):
            synthetic_samples(np.random.default_rng(0), n=0)


class CommittedFileTest(unittest.TestCase):
    """The committed data/latency_synthetic.json must stay honest."""

    def test_file_is_marked_synthetic_with_provenance(self) -> None:
        raw = json.loads((_DATA / "latency_synthetic.json").read_text(encoding="utf-8"))
        self.assertTrue(raw["synthetic"])
        self.assertIn("comment", raw)
        self.assertEqual(raw["n"], len(raw["samples_s"]))

    def test_file_samples_match_the_documented_shape(self) -> None:
        samples = load_samples(_DATA / "latency_synthetic.json")
        self.assertEqual(len(samples), 200)
        self.assertTrue(all(1.5 <= s <= 30.0 for s in samples))
        median = sorted(samples)[len(samples) // 2]
        self.assertGreater(median, 7.5)
        self.assertLess(median, 11.5)

    def test_fit_on_file_recovers_documented_parameters(self) -> None:
        samples = load_samples(_DATA / "latency_synthetic.json")
        model = LognormalLatency.fit(samples)
        self.assertAlmostEqual(model.median_s, 9.4, delta=1.0)
        self.assertAlmostEqual(model.sigma, 0.3, delta=0.06)


class LoadSamplesValidationTest(unittest.TestCase):
    def test_missing_key_rejected(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"nope": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_samples(path)

    def test_non_positive_samples_rejected(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps({"samples_s": [3.0, -1.0]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_samples(path)


if __name__ == "__main__":
    unittest.main()
