"""Test suite for the reduction module of the pygsp package."""

import numpy as np
import pytest

from pygsp import graphs, reduction


@pytest.mark.parametrize("method", ["exact", "chebyshev"])
def test_interpolate_without_multiresolution(method):
    G = graphs.Path(5)
    keep_inds = np.array([0, 2, 4])
    samples = np.array([1.0, 3.0, 2.0])
    reg_eps = 0.1

    result = reduction.interpolate(
        G, samples, keep_inds, reg_eps=reg_eps, method=method
    ).ravel()

    np.testing.assert_allclose(result[keep_inds], samples)
    # The regularized Laplacian vanishes at the unsampled vertices.
    residual = G.L @ result + reg_eps * result
    np.testing.assert_allclose(residual[[1, 3]], 0, atol=1e-12)
