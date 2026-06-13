"""Unit tests for `specmech.emcoupling.array_factor`.

Every assertion here is an *analytic anchor* — a value derivable by hand
(or an exact ensemble formula), so a regression in the phase convention,
the normalization, or the dB bookkeeping cannot hide behind a tolerance.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from specmech.emcoupling import array_factor as afm

# Shared geometry: f ~ 10 GHz -> lam = 30 mm, half-wave spacing.
LAM = 0.030
D = LAM / 2


class ZeroErrorTest(unittest.TestCase):
    def test_broadside_af_is_exactly_one(self) -> None:
        af0 = afm.array_factor(0.0, afm.zero_errors(8), 8, D, LAM)
        self.assertAlmostEqual(complex(af0).real, 1.0, places=12)
        self.assertAlmostEqual(complex(af0).imag, 0.0, places=12)

    def test_zero_gain_loss(self) -> None:
        self.assertEqual(afm.gain_loss_db(afm.zero_errors(8), 8, D, LAM), 0.0)

    def test_zero_pointing_shift(self) -> None:
        # Odd grid contains theta = 0 exactly, so the ideal peak is exact.
        self.assertEqual(afm.pointing_shift(afm.zero_errors(8), 8, D, LAM), 0.0)


class PureTransverseErrorTest(unittest.TestCase):
    def test_dx_errors_cost_nothing_at_broadside(self) -> None:
        """sin(0) = 0 kills the dx term exactly: broadside only sees dz."""
        rng = np.random.default_rng(42)
        errors = np.column_stack([rng.normal(0.0, 2e-3, 8), np.zeros(8)])
        self.assertAlmostEqual(afm.gain_loss_db(errors, 8, D, LAM), 0.0, places=12)


class TwoElementAnchorsTest(unittest.TestCase):
    def test_quarter_wave_dz_loss(self) -> None:
        """One element of two pushed lam/4 along boresight, by hand:

        AF(0) = (1 + e^{j*k*lam/4})/2 = (1 + e^{j*pi/2})/2 = (1 + j)/2,
        so |AF(0)| = sqrt(2)/2 and the *power* loss is

            -20*log10(sqrt(2)/2) = 10*log10(2) = 3.0103 dB.

        (Common slip: treating the amplitude ratio as a power ratio gives
        half this, 1.505 dB — gain is power, hence the factor 20.)
        """
        errors = np.array([[0.0, 0.0], [0.0, LAM / 4]])
        expected = 10.0 * math.log10(2.0)  # 3.010299957 dB
        self.assertAlmostEqual(afm.gain_loss_db(errors, 2, D, LAM), expected, delta=1e-3)

    def test_ideal_half_wave_pair_nulls_at_endfire(self) -> None:
        """d = lam/2 at theta = pi/2: AF = (1 + e^{j*pi})/2 = 0 exactly."""
        af = afm.array_factor(math.pi / 2, afm.zero_errors(2), 2, D, LAM)
        self.assertLess(abs(complex(af)), 1e-12)


class NormalizationAndShapeTest(unittest.TestCase):
    def test_magnitude_never_exceeds_one(self) -> None:
        rng = np.random.default_rng(3)
        errors = rng.normal(0.0, 3e-3, (8, 2))
        theta = np.linspace(-math.pi / 2, math.pi / 2, 721)
        mag = np.abs(afm.array_factor(theta, errors, 8, D, LAM))
        self.assertLessEqual(float(mag.max()), 1.0 + 1e-12)

    def test_output_shape_matches_input(self) -> None:
        errors = afm.zero_errors(4)
        theta = np.linspace(-0.5, 0.5, 11)
        self.assertEqual(afm.array_factor(theta, errors, 4, D, LAM).shape, (11,))
        self.assertEqual(afm.array_factor(0.1, errors, 4, D, LAM).shape, ())


class PointingShiftTest(unittest.TestCase):
    def test_linear_dz_gradient_steers_the_beam(self) -> None:
        """dz_i = c * x_i tilts the aperture: elements are cophased where
        sin(theta) + c*cos(theta) = 0, i.e. theta* = -arctan(c)."""
        c = 0.05
        x = np.arange(8) * D
        errors = np.column_stack([np.zeros(8), c * x])
        shift = afm.pointing_shift(errors, 8, D, LAM)
        grid_step = math.pi / 9000  # default num_points=9001 over +/- pi/2
        self.assertAlmostEqual(shift, -math.atan(c), delta=grid_step)


class MonteCarloRuzeTest(unittest.TestCase):
    """Seeded MC vs the discrete-Ruze ensemble law (exact for Gaussian dz)."""

    N = 8
    TRIALS = 3000

    def _mc_losses_db(self, sigma_z: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        losses = np.empty(self.TRIALS)
        for t in range(self.TRIALS):
            errors = np.column_stack(
                [np.zeros(self.N), rng.normal(0.0, sigma_z, self.N)]
            )
            losses[t] = afm.gain_loss_db(errors, self.N, D, LAM)
        return losses

    def test_power_mean_matches_exact_ensemble_law(self) -> None:
        for sigma_z, seed in ((LAM / 100, 11), (LAM / 30, 12)):
            with self.subTest(sigma_z=sigma_z):
                losses = self._mc_losses_db(sigma_z, seed)
                mean_power = float(np.mean(10.0 ** (-losses / 10.0)))
                mc_loss = -10.0 * math.log10(mean_power)
                law = afm.ruze_loss_db(sigma_z, self.N, LAM)
                self.assertAlmostEqual(mc_loss, law, delta=0.05 * law)

    def test_mean_db_matches_quadratic_law_at_small_sigma(self) -> None:
        sigma_z = LAM / 100
        losses = self._mc_losses_db(sigma_z, 13)
        law = afm.quadratic_loss_db(sigma_z, self.N, LAM)
        self.assertAlmostEqual(float(losses.mean()), law, delta=0.05 * law)

    def test_quadratic_law_agrees_with_exact_law_when_small(self) -> None:
        for sigma_z in (LAM / 200, LAM / 100, LAM / 50):
            with self.subTest(sigma_z=sigma_z):
                quad = afm.quadratic_loss_db(sigma_z, self.N, LAM)
                exact = afm.ruze_loss_db(sigma_z, self.N, LAM)
                self.assertAlmostEqual(quad, exact, delta=0.02 * exact)


class ValidationTest(unittest.TestCase):
    def test_rejects_wrong_error_shape(self) -> None:
        with self.assertRaises(ValueError):
            afm.array_factor(0.0, np.zeros((3, 2)), 4, D, LAM)
        with self.assertRaises(ValueError):
            afm.gain_loss_db(np.zeros((2, 4)), 4, D, LAM)

    def test_rejects_bad_geometry(self) -> None:
        with self.assertRaises(ValueError):
            afm.array_factor(0.0, afm.zero_errors(4), 4, -D, LAM)
        with self.assertRaises(ValueError):
            afm.array_factor(0.0, afm.zero_errors(4), 4, D, 0.0)
        with self.assertRaises(ValueError):
            afm.zero_errors(0)

    def test_rejects_non_finite_errors(self) -> None:
        bad = np.array([[0.0, np.nan]])
        with self.assertRaises(ValueError):
            afm.array_factor(0.0, bad, 1, D, LAM)

    def test_pointing_shift_rejects_even_grid(self) -> None:
        with self.assertRaises(ValueError):
            afm.pointing_shift(afm.zero_errors(4), 4, D, LAM, num_points=9000)

    def test_laws_reject_negative_sigma(self) -> None:
        with self.assertRaises(ValueError):
            afm.ruze_loss_db(-1e-3, 8, LAM)
        with self.assertRaises(ValueError):
            afm.quadratic_loss_db(-1e-3, 8, LAM)


if __name__ == "__main__":
    unittest.main()
