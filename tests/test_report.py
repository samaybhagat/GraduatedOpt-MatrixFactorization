"""Regression checks against the numerical claims in the submitted paper."""

import unittest

import numpy as np

from experiments import centering_comparison, initialization, perturbations, recovery_delay
from src.recovery import ETA, LAMBDA, M1, MU, RHO


def scalar_counts(n, large):
    """Check the matrix implementation using Eq. 8 and a completed square."""
    v, w = np.sqrt(large - LAMBDA), 0.1
    for _ in range(n):
        w = recovery_delay.scalar_step(w, LAMBDA)

    T = S = None
    for t in range(1001):
        gap = (v**2 - (large - MU))**2 + (w**2 - 0.4)**2
        if T is None and w >= RHO * np.sqrt(M1[1, 1] - MU):
            T = t
        if S is None and gap <= 0.01:
            S = t
        if T is not None and S is not None:
            return T, S
        v *= 1 + 2 * ETA * (large - MU - v**2)
        w = recovery_delay.scalar_step(w, MU)
    raise AssertionError(f"Scalar run did not finish at N={n}, sigma1={large}")


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry, cls.steps = centering_comparison.run()
        cls.summary, cls.trials, cls.targeted = perturbations.run()

    def test_figure_1(self):
        rows = recovery_delay.paths()
        self.assertTrue(all(r["exact"] == 0 for r in rows))
        for key, expected in [("direct", 33), ("after_100", 127)]:
            self.assertEqual(next(r["t"] for r in rows if r[key] >= 0.324), expected)
        x = np.sqrt(rows[0]["after_100"])
        self.assertAlmostEqual(x, 6.94e-5, delta=5e-8)
        self.assertAlmostEqual(np.sqrt(rows[1]["after_100"]) - x, 5.6e-6, delta=5e-8)

    def test_table_1(self):
        for row, expected, distance, passes in zip(
            self.geometry, [[1, 0, 1.75, 0.4], [0.2, 0, 0.95, 0.4]],
            [1.004, 1.165], [True, False]
        ):
            keys = ["first_11", "first_22", "second_11", "second_22"]
            np.testing.assert_allclose([row[k] for k in keys], expected)
            self.assertAlmostEqual(row["distance"], distance, places=3)
            self.assertAlmostEqual(row["cutoff"], 1.118, places=3)
            self.assertEqual(row["passes"], passes)

    def test_figure_2_and_recovery_rate(self):
        first = [r for r in self.steps if r["target"] == "M1"]
        second = [r for r in self.steps if r["target"] == "M2"]
        self.assertEqual(len(first), 201)
        self.assertEqual(len(second), 201)
        self.assertAlmostEqual(recovery_delay.predicted_slope(), 0.943, places=3)
        self.assertTrue(all(r["total"] > 30 for r in first[1:]))
        expected = {0: (33, 30, 30), 100: (127, 125, 225), 200: (221, 219, 419)}
        for n in expected:
            row = first[n]
            self.assertEqual((row["T"], row["S"], row["total"]), expected[n])

        # Cross-check every matrix run with the two scalar recurrences.
        for n, (a, b) in enumerate(zip(first, second)):
            self.assertEqual(a["N"], n)
            self.assertEqual(b["N"], n)
            for key in ("T", "S", "total"):
                self.assertEqual(a[key], b[key])
            if n:
                self.assertGreaterEqual(a["T"], first[n-1]["T"])
            for row, large in [(a, 2.0), (b, 1.2)]:
                T, S = scalar_counts(n, large)
                self.assertEqual((row["T"], row["S"]), (T, S))
                self.assertEqual(row["total"], n + S)

    def test_first_stage_stopping(self):
        rows = recovery_delay.stopping_accuracy()
        self.assertEqual([(r["N"], r["T"]) for r in rows], [(14, 46), (61, 90)])
        for row in rows:
            self.assertLess(row["first_gap"], row["tolerance"])

    def test_table_2_and_paired_trials(self):
        expected = {
            25: (54, 79, 56.1, 9.1, 81.1, 450, 76, 474),
            200: (219, 419, 73.0, 13.8, 273.0, 1000, 0, 0),
        }
        self.assertEqual([r["N"] for r in self.summary], [25, 200])
        for row in self.summary:
            n = row["N"]
            runs = [r for r in self.trials if r["N"] == n]
            self.assertEqual([r["seed"] for r in runs], list(range(1000, 2000)))
            self.assertTrue(all(0 <= r["S"] <= 1000 for r in runs))
            observed = (row["S"], row["total"], round(row["noisy_S_mean"], 1),
                        round(row["noisy_S_sd"], 1), round(row["noisy_total_mean"], 1),
                        row["faster"], row["tied"], row["slower"])
            self.assertEqual(observed, expected[n])

    def test_noisy_full_matrix_gap(self):
        # Independent check of selected trials. Since both target components
        # are active at mu, the gap has the following sum-of-squares form.
        for row in self.trials:
            if row["seed"] not in (1000, 1517, 1999):
                continue
            w = 0.1
            for _ in range(row["N"]):
                w = recovery_delay.scalar_step(w, LAMBDA)
            draw = np.random.default_rng(row["seed"]).standard_normal((2, 2, 2))
            A, B = np.diag([1.0, w]) + 0.01 * draw
            for t in range(1001):
                gap = (np.sum((A @ B - np.diag([1.75, 0.4]))**2)
                       + MU * np.sum((A - B.T)**2))
                if gap <= 0.01:
                    break
                error = A @ B - M1
                A, B = (A - 2*ETA*(error @ B.T + MU*A),
                        B - 2*ETA*(A.T @ error + MU*B))
            self.assertLessEqual(gap, 0.01)
            self.assertEqual(t, row["S"])

    def test_targeted_change(self):
        row, = self.targeted
        self.assertEqual((row["N"], row["T"], row["changed_T"]), (200, 221, 122))
        self.assertAlmostEqual(row["x_N"], 4.9e-8, delta=5e-10)

    def test_alternative_initialization(self):
        rows = initialization.run()
        observed = [(r["N"], r["T"], r["S"], r["total"]) for r in rows]
        self.assertEqual(observed, [(1, 10, 19, 20), (4, 16, 17, 21)])
