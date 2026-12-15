"""Figure 1, Theorem 1 and the first-stage accuracy comparison."""

import numpy as np

from src.recovery import ETA, LAMBDA, M1, MU, checkpoints, counts, initial_factors

SIGMA = M1[1, 1]


def scalar_step(w, nu):
    """Independent balanced recurrence (Eq. 8) for the smaller component."""
    return w * (1 + 2 * ETA * (SIGMA - nu - w**2))


def predicted_slope():
    """Second-stage recovery steps per additional first-stage step (Eq. 9)."""
    r = 1 - 2 * ETA * (LAMBDA - SIGMA)
    p = 1 + 2 * ETA * (SIGMA - MU)
    return -np.log(r) / np.log(p)


def paths():
    """Product entries for the direct, finite and exact first-stage solutions."""
    initial, _ = initial_factors(M1)
    direct = initial[1, 1]
    finite = direct
    for _ in range(100):
        finite = scalar_step(finite, LAMBDA)
    w = np.array([direct, finite, 0.0])
    rows = []
    for t in range(166):
        rows.append(dict(t=t, direct=w[0]**2, after_100=w[1]**2, exact=w[2]**2))
        w = scalar_step(w, MU)
    return rows


def stopping_accuracy():
    """Stop on first crossing of each tolerance, then measure the second stage."""
    rows = []
    for tolerance in (1e-3, 1e-6):
        for n, A, B in checkpoints(M1, 200):
            x = A[1, 1]
            # Section 4.3. The other component already minimizes its loss.
            gap = x**4 + 2 * (LAMBDA - SIGMA) * x**2
            if gap < tolerance:
                T, S = counts(A[None], B[None], M1)
                rows.append(dict(
                    tolerance=tolerance, N=n, x_N=x, first_gap=gap,
                    T=T[0], S=S[0], total=n + S[0],
                ))
                break
        else:
            raise RuntimeError(f"First-stage tolerance {tolerance} was not reached")
    return rows
