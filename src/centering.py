import numpy as np


def optimal_values(sigma, nu):
    return np.maximum(np.asarray(sigma) - nu, 0.0)


def minimum_loss(sigma, nu):
    values = optimal_values(sigma, nu)
    return np.sum((values - sigma) ** 2 + 2 * nu * values)


def factor_distance(sigma, lam, mu):
    first = np.sqrt(optimal_values(sigma, lam))
    second = np.sqrt(optimal_values(sigma, mu))
    return np.sqrt(2) * np.linalg.norm(second - first)
