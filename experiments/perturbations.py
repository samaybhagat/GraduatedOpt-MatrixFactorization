"""Section 5.3. Compare a targeted change with one draw of Gaussian noise."""

import numpy as np

from src.recovery import M1, checkpoints, counts

SEEDS = range(1000, 2000)
NOISE_SD = 0.01
FLOOR = 1e-4


def run():
    # Draw once per seed, then reuse the same pair of noise matrices at both N.
    noise = NOISE_SD * np.stack([
        np.random.default_rng(seed).standard_normal((2, 2, 2)) for seed in SEEDS
    ])
    summary, trials, targeted = [], [], []
    for n, A, B in checkpoints(M1, 200):
        if n not in (25, 200):
            continue
        T, S = counts(A[None], B[None], M1)
        baseline = S[0]
        _, noisy = counts(A + noise[:, 0], B + noise[:, 1], M1)
        summary.append(dict(
            N=n, x_N=A[1, 1], S=baseline, total=n + baseline,
            noise_sd=NOISE_SD, runs=len(noisy), noisy_S_mean=noisy.mean(),
            noisy_S_sd=noisy.std(ddof=1), noisy_total_mean=n + noisy.mean(),
            faster=np.sum(noisy < baseline), tied=np.sum(noisy == baseline),
            slower=np.sum(noisy > baseline),
        ))
        for seed, s in zip(SEEDS, noisy):
            trials.append(dict(N=n, seed=seed, S=s, total=n + s))

        if n == 200:
            # Controlled intervention, separate from the random trials.
            C, D = A.copy(), B.copy()
            C[1, 1] = D[1, 1] = FLOOR
            changed_T, changed_S = counts(C[None], D[None], M1)
            targeted.append(dict(
                N=n, x_N=A[1, 1], replacement=FLOOR, T=T[0],
                changed_T=changed_T[0], S=baseline, changed_S=changed_S[0],
            ))
    return summary, trials, targeted
