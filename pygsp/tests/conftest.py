"""Fixtures shared by the test modules of the pygsp package."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def rng():
    """Random number generator."""
    return np.random.default_rng(42)
