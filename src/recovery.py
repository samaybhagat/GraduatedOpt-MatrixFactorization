import numpy as np

from .centering import minimum_loss
from .gradient_descent import loss, step

M1 = np.diag([2.0, 0.65])
M2 = np.diag([1.2, 0.65])
LAMBDA = 1.0
MU = LAMBDA / 4  
ETA = 0.1
RHO = 0.9
TOL = 0.01
CAP = 1000


def initial_factors(M):
    A = np.diag([np.sqrt(M[0, 0] - LAMBDA), 0.1])
    return A, A.copy()


def checkpoints(M, last, initial=None):
    A, B = initial_factors(M) if initial is None else initial
    yield 0, A, B
    for n in range(1, last + 1):
        A, B = step(A, B, M, LAMBDA, ETA)
        yield n, A, B


def second_stage(A, B, M, cap=CAP):
    threshold = RHO**2 * (M[1, 1] - MU)
    optimum = minimum_loss(np.diag(M), MU)
    T = np.full(len(A), np.inf)
    S = np.full(len(A), np.inf)
    for t in range(cap + 1):
        product = A @ B
        gap = loss(A, B, M, MU) - optimum
        if not np.all(np.isfinite(gap)):
            raise FloatingPointError(f"Non-finite objective at step {t}")
        T[(product[:, 1, 1] >= threshold) & np.isinf(T)] = t
        S[(gap <= TOL) & np.isinf(S)] = t
        if np.isfinite(T).all() and np.isfinite(S).all():
            break
        if t < cap:
            A, B = step(A, B, M, MU, ETA)
    return T, S


def counts(A, B, M):
    T, S = second_stage(A, B, M)
    if not (np.isfinite(T).all() and np.isfinite(S).all()):
        raise RuntimeError(f"A threshold was not reached within {CAP} steps")
    return T.astype(int), S.astype(int)
