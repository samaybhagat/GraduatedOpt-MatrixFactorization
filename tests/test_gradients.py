"""Independent checks of the objective, gradient and symmetric reduction."""

import unittest

import numpy as np

from experiments.recovery_delay import scalar_step
from src.centering import factor_distance, minimum_loss, optimal_values
from src.gradient_descent import gradients, loss, step
from src.recovery import ETA, LAMBDA, M1, MU, checkpoints, second_stage


class FactorTests(unittest.TestCase):
    def test_gradient_by_finite_differences(self):
        rng = np.random.default_rng(3387)
        h = 1e-5
        for _ in range(10):
            A, B, M = rng.normal(size=(3, 2, 2))
            grad = gradients(A, B, M, MU)
            for k, i, j in np.ndindex(2, 2, 2):
                change = np.zeros((2, 2, 2))
                change[k, i, j] = h
                dA, dB = change
                plus = loss(A + dA, B + dB, M, MU)
                minus = loss(A - dA, B - dB, M, MU)
                self.assertAlmostEqual(grad[k][i, j], (plus - minus) / (2*h), places=7)

    def test_factor_distance_under_a_common_rotation(self):
        Q = np.array([[0.6, -0.8], [0.8, 0.6]])
        sigma = np.diag(M1)
        pairs = []
        for nu in (LAMBDA, MU):
            D = np.diag(np.sqrt(optimal_values(sigma, nu)))
            A, B = D @ Q.T, Q @ D
            pairs.append(np.stack([A, B]))
            self.assertAlmostEqual(loss(A, B, M1, nu), minimum_loss(sigma, nu))
        distance = np.linalg.norm(pairs[0] - pairs[1])
        self.assertAlmostEqual(distance, factor_distance(sigma, LAMBDA, MU))

    def test_exact_zero_and_lower_bound(self):
        A = B = np.diag([1.0, 0.0])
        for _ in range(200):
            A, B = step(A, B, M1, MU, ETA)
            self.assertEqual((A @ B)[1, 1], 0)
            self.assertGreaterEqual(loss(A, B, M1, MU) - minimum_loss(np.diag(M1), MU),
                                    0.16 - 1e-14)

    def test_time_zero_and_missed_thresholds(self):
        starts = np.stack([np.diag(np.sqrt([1.75, 0.4])), np.diag([1.0, 0.0])])
        T, S = second_stage(starts, starts, M1, cap=10)
        np.testing.assert_array_equal(T, [0, np.inf])
        np.testing.assert_array_equal(S, [0, np.inf])

    def test_scalar_and_matrix_trajectories(self):
        w = 0.1
        for _, A, B in checkpoints(M1, 100):
            np.testing.assert_allclose([A[1, 1], B[1, 1]], w, rtol=1e-13)
            w = scalar_step(w, LAMBDA)
        w = A[1, 1]
        for _ in range(165):
            A, B = step(A, B, M1, MU, ETA)
            w = scalar_step(w, MU)
            np.testing.assert_allclose([A[1, 1], B[1, 1]], w, rtol=1e-13)
