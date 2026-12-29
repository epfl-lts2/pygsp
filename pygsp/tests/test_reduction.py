"""Test suite for the reduction module of the pygsp package."""

import numpy as np
import pytest

from pygsp import graphs, reduction


@pytest.fixture
def rng():
    return np.random.default_rng(42)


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


@pytest.mark.parametrize("shape", [(), (1,), (3,)])
def test_interpolate_shape(rng, shape):
    G = graphs.Path(5)
    keep_inds = np.array([0, 2, 4])
    samples = rng.normal(size=(3, *shape))
    result = reduction.interpolate(G, samples, keep_inds, method="exact")
    assert result.shape == (5, *shape)
    np.testing.assert_allclose(result[keep_inds], samples, atol=1e-10)


@pytest.mark.parametrize("shape", [(), (1,), (3,)])
def test_pyramid(rng, shape):
    G = graphs.Sensor(64, seed=1)
    Gs = reduction.graph_multiresolution(G, levels=2, sparsify=False)
    signals = rng.normal(size=(G.N, *shape))

    ca, pe = reduction.pyramid_analysis(Gs, signals)
    assert [c.shape for c in ca] == [(g.N, *shape) for g in Gs]
    assert [p.shape for p in pe] == [(g.N, *shape) for g in Gs[:-1]]

    # Every signal has its own coefficients.
    for i in np.ndindex(shape):
        ca_single, pe_single = reduction.pyramid_analysis(Gs, signals[(..., *i)])
        for several, single in zip(ca + pe, ca_single + pe_single):
            np.testing.assert_allclose(several[(..., *i)], single, atol=1e-10)

    # The coefficients contain the whole signal.
    reconstruction, _ = reduction.pyramid_synthesis(Gs, ca[-1], pe)
    np.testing.assert_allclose(reconstruction, signals, atol=1e-10)
