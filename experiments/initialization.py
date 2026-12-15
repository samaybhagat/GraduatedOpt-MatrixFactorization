"""Section 5.4. Allow the larger component to learn during the first stage."""

import numpy as np

from src.recovery import M1, checkpoints, counts


def run():
    initial = np.diag([0.01, 0.5])
    rows = []
    for n, A, B in checkpoints(M1, 4, initial=(initial, initial.copy())):
        if n in (1, 4):
            T, S = counts(A[None], B[None], M1)
            rows.append(dict(
                N=n, large_entry=A[0, 0], small_entry=A[1, 1],
                T=T[0], S=S[0], total=n + S[0],
            ))
    return rows
