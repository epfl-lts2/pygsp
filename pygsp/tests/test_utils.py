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
