"""Unit tests for the CDPR anchor layout and structure matrix.

Anchored to geometry facts a reviewer can check by hand: a regular hexagon
of circumradius R has side length exactly R; unit vectors have norm 1; the
cable length at the workspace center is sqrt(R^2 + (height - z)^2).
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from specmech.cdpr.geometry import CdprGeometry

CENTER = np.array([0.0, 0.0, 1.0])


class AnchorLayoutTest(unittest.TestCase):
    """The default six anchors form a regular hexagon at the tower height."""

    def setUp(self) -> None:
        self.geo = CdprGeometry()
        self.anchors = self.geo.anchors()

    def test_six_anchors(self) -> None:
        self.assertEqual(self.anchors.shape, (6, 3))

    def test_all_at_tower_height(self) -> None:
        np.testing.assert_allclose(self.anchors[:, 2], 2.5)

    def test_all_on_circle(self) -> None:
        radii = np.linalg.norm(self.anchors[:, :2], axis=1)
        np.testing.assert_allclose(radii, 3.0, atol=1e-12)

    def test_regular_hexagon_side_equals_radius(self) -> None:
        """A regular hexagon's side length equals its circumradius."""
        for i in range(6):
            side = np.linalg.norm(self.anchors[(i + 1) % 6] - self.anchors[i])
            self.assertAlmostEqual(side, 3.0, places=10, msg=f"side {i}")

    def test_even_angular_spacing(self) -> None:
        angles = np.arctan2(self.anchors[:, 1], self.anchors[:, 0])
        diffs = np.diff(angles) % (2.0 * math.pi)  # mod 2π handles atan2 wrap
        np.testing.assert_allclose(diffs, math.pi / 3, atol=1e-12)

    def test_anchors_returns_fresh_array(self) -> None:
        """Mutating a returned copy must not corrupt the geometry."""
        first = self.geo.anchors()
        first[0, 0] = 999.0
        self.assertAlmostEqual(self.geo.anchors()[0, 0], 3.0)


class StructureMatrixTest(unittest.TestCase):
    """A maps tensions to net cabin force: unit columns toward anchors."""

    def setUp(self) -> None:
        self.geo = CdprGeometry()

    def test_shape(self) -> None:
        self.assertEqual(self.geo.structure_matrix(CENTER).shape, (3, 6))

    def test_columns_are_unit_vectors(self) -> None:
        for p in (CENTER, np.array([0.4, -0.3, 0.8]), np.array([1.0, 1.0, 1.5])):
            with self.subTest(p=p):
                norms = np.linalg.norm(self.geo.structure_matrix(p), axis=0)
                np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    def test_columns_point_toward_anchors(self) -> None:
        """Column i times cable length i must reproduce (anchor_i - p) exactly."""
        p = np.array([0.2, 0.1, 0.9])
        a = self.geo.structure_matrix(p)
        lengths = self.geo.cable_lengths(p)
        reconstructed = a * lengths[None, :]
        np.testing.assert_allclose(reconstructed.T, self.geo.anchors() - p, atol=1e-12)

    def test_position_at_anchor_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.geo.structure_matrix(self.geo.anchors()[0])

    def test_bad_shape_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.geo.structure_matrix(np.array([0.0, 0.0]))


class CableLengthTest(unittest.TestCase):
    """Cable lengths are plain Euclidean distances to the anchors."""

    def setUp(self) -> None:
        self.geo = CdprGeometry()

    def test_center_lengths_analytic(self) -> None:
        """At (0,0,1) every cable spans sqrt(R^2 + (h - z)^2) = sqrt(11.25)."""
        expected = math.sqrt(3.0**2 + 1.5**2)
        np.testing.assert_allclose(self.geo.cable_lengths(CENTER), expected, atol=1e-12)

    def test_off_center_matches_norms(self) -> None:
        p = np.array([0.5, -0.2, 1.2])
        expected = np.linalg.norm(self.geo.anchors() - p, axis=1)
        np.testing.assert_allclose(self.geo.cable_lengths(p), expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
