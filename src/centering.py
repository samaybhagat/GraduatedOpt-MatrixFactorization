"""Optimal products and distances for targets with known singular values."""

import numpy as np


def optimal_values(sigma, nu):
    """Singular values of the optimal product (Eq. 5)."""
    return np.maximum(np.asarray(sigma) - nu, 0.0)


def minimum_loss(sigma, nu):
    """Value of Eq. 1 at balanced factors of the optimal product."""
    values = optimal_values(sigma, nu)
    return np.sum((values - sigma) ** 2 + 2 * nu * values)


def factor_distance(sigma, lam, mu):
    """Nearest distance between factor pairs at positive penalties (Prop. 1)."""
    first = np.sqrt(optimal_values(sigma, lam))
    second = np.sqrt(optimal_values(sigma, mu))
    return np.sqrt(2) * np.linalg.norm(second - first)
