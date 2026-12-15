"""Table 1 and Figure 2. Change only the larger target singular value."""

import numpy as np

from src.centering import factor_distance, optimal_values
from src.recovery import LAMBDA, M1, M2, MU, checkpoints, counts


def run():
    geometry, steps = [], []
    cutoff = np.sqrt(5 * LAMBDA) / 2
    for label, M in [("M1", M1), ("M2", M2)]:
        sigma = np.diag(M)
        first = optimal_values(sigma, LAMBDA)
        second = optimal_values(sigma, MU)
        distance = factor_distance(sigma, LAMBDA, MU)
        geometry.append(dict(
            target=label, sigma1=sigma[0], sigma2=sigma[1],
            first_11=first[0], first_22=first[1],
            second_11=second[0], second_22=second[1],
            distance=distance, cutoff=cutoff, passes=distance <= cutoff,
        ))

        # Each saved iterate starts its own run at the lower penalty.
        ns, a, b = zip(*checkpoints(M, 200))
        T, S = counts(np.stack(a), np.stack(b), M)
        for n in ns:
            steps.append(dict(
                target=label, N=n, x_N=a[n][1, 1], T=T[n], S=S[n], total=n + S[n]
            ))
    return geometry, steps
