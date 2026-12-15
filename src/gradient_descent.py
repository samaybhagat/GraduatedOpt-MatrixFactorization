import numpy as np


def squared_norm(X):
    return np.sum(X * X, axis=(-2, -1))


def loss(A, B, M, nu):
    return squared_norm(A @ B - M) + nu * (squared_norm(A) + squared_norm(B))


def gradients(A, B, M, nu):
    residual = A @ B - M
    grad_A = 2 * (residual @ B.swapaxes(-1, -2) + nu * A)
    grad_B = 2 * (A.swapaxes(-1, -2) @ residual + nu * B)
    return grad_A, grad_B


def step(A, B, M, nu, eta):
    grad_A, grad_B = gradients(A, B, M, nu)
    return A - eta * grad_A, B - eta * grad_B
