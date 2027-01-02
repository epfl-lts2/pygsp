"""
Test suite for the utils module of the pygsp package.

"""

import numpy as np
import pytest
from scipy import sparse

from pygsp import graphs, utils


def test_symmetrize():
    """Test matrix symmetrization methods."""
    W = sparse.random(100, 100, random_state=42)
    for method in ["average", "maximum", "fill", "tril", "triu"]:
        # Test that the regular and sparse versions give the same result.
        W1 = utils.symmetrize(W, method=method)
        W2 = utils.symmetrize(W.toarray(), method=method)
        np.testing.assert_equal(W1.toarray(), W2)

    # Test that invalid method raises ValueError
    with pytest.raises(ValueError):
        utils.symmetrize(W, "sum")


def test_resistance_distance():
    """Test resistance distances against known values."""
    # Complete graph: 2 / N between any pair of nodes.
    G = graphs.FullConnected(5)
    R = utils.resistance_distance(G).toarray()
    np.testing.assert_allclose(R, 2 / 5 * (1 - np.eye(5)), atol=1e-12)

    # Path graph: number of edges between the nodes.
    R = utils.resistance_distance(graphs.Path(6)).toarray()
    i = np.arange(6)
    np.testing.assert_allclose(R, abs(i[:, np.newaxis] - i), atol=1e-12)

    # Foster's theorem: sum of w_ij * R_ij over the edges is N - 1.
    for G in [
        graphs.Grid2d(4, 4),
        graphs.ErdosRenyi(40, 0.3, seed=2),
        graphs.Sensor(30, seed=1),
        graphs.Sensor(64, seed=3),
    ]:
        R = utils.resistance_distance(G.L)
        assert G.W.multiply(R).sum() / 2 == pytest.approx(G.N - 1)


def test_latlon_xyz():
    """Test conversions between latitude / longitude and 3D coordinates."""
    rng = np.random.default_rng(42)
    lat = rng.uniform(-np.pi / 2, np.pi / 2, 100)
    lon = rng.uniform(0, 2 * np.pi, 100)
    xyz = np.stack(utils.latlon2xyz(lat, lon))
    np.testing.assert_allclose(np.linalg.norm(xyz, axis=0), 1)
    # The radius doesn't matter.
    for radius in [1, 3]:
        lat2, lon2 = utils.xyz2latlon(*(radius * xyz))
        np.testing.assert_allclose(lat2, lat)
        np.testing.assert_allclose(lon2, lon)

    # Scalars, and longitudes that are rounded to 2 * pi.
    assert utils.xyz2latlon(0, 0, 1) == (np.pi / 2, 0)
    assert utils.xyz2latlon(1, -1e-20, 0) == (0, 0)
