"""Tests for the helpers of the crossing-spacing analysis (spline basis, break point, spacing, deviance, Wald)."""

import unittest

import numpy as np

from scripts.crowd.crossing_spacing import (binomial_deviance, equal_slopes_wald, hinge_basis, natural_spline_basis,
                                            spacing_m, spline_knots, x_of_spacing)


class SpacingTest(unittest.TestCase):
    def test_spacing_round_trip(self):
        self.assertAlmostEqual(float(spacing_m(0.0)), 1000.0)
        self.assertAlmostEqual(float(spacing_m(np.log(4))), 250.0)
        np.testing.assert_allclose(spacing_m(x_of_spacing([1000, 500, 125])), [1000, 500, 125])

    def test_spline_is_linear_beyond_boundary_and_spans_linear(self):
        x = np.linspace(0, 10, 101)
        knots = spline_knots(x, 3)
        self.assertEqual(len(knots), 4)
        basis = natural_spline_basis(x, knots)
        self.assertEqual(basis.shape, (101, 3))
        far = np.array([12.0, 14.0, 16.0])  # beyond the upper boundary knot: second differences vanish
        b = natural_spline_basis(far, knots)
        np.testing.assert_allclose(b[2] - 2 * b[1] + b[0], 0, atol=1e-9)
        below = np.array([-6.0, -4.0, -2.0])
        b = natural_spline_basis(below, knots)
        np.testing.assert_allclose(b[2] - 2 * b[1] + b[0], 0, atol=1e-9)
        np.testing.assert_allclose(basis[:, 0], x)

    def test_hinge(self):
        h = hinge_basis([0.0, 1.0, 3.0], 1.0)
        np.testing.assert_allclose(h, [[0, 0], [1, 0], [3, 2]])

    def test_deviance(self):
        self.assertAlmostEqual(binomial_deviance([0.5, 0.2], [0.5, 0.2], [10, 3]), 0.0)
        # one share of 0 against 0.5 with weight 2: 2 * 2 * log(2)
        self.assertAlmostEqual(binomial_deviance([0.0], [0.5], [2]), 4 * np.log(2))
        self.assertAlmostEqual(binomial_deviance([1.0], [0.5], [1]), 2 * np.log(2))

    def test_equal_slopes_wald(self):
        stat, df, p = equal_slopes_wald(np.array([1.0, 1.0, 1.0]), np.eye(3))
        self.assertEqual((stat, df), (0.0, 2))
        self.assertAlmostEqual(p, 1.0)
        stat, df, p = equal_slopes_wald(np.array([0.0, 2.0]), np.eye(2))
        self.assertAlmostEqual(stat, 2.0)  # difference 2, variance 2
        self.assertEqual(df, 1)


if __name__ == "__main__":
    unittest.main()
