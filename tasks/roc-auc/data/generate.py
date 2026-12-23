"""Seeded inputs: the same size always gives identical data."""
import numpy as np

SEED = 7


def make_args(n: int, **params) -> tuple:
    rng = np.random.default_rng(SEED + n)
    y = rng.integers(0, 2, size=n)
    return y, rng.normal(size=n) + 0.8 * y
