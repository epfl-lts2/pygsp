"""
Test suite for the graph reductions behind the multiresolution.

"""

import numpy as np
import pytest

from pygsp import graphs, reduction


@pytest.fixture
def graph():
    return graphs.Sensor(100, k=20, distributed=True, seed=1)


def test_graph_sparsify(graph):
    sparser = reduction.graph_sparsify(graph, epsilon=0.4, seed=1)
    assert sparser.N == graph.N
    assert 0 < sparser.n_edges < graph.n_edges
    assert sparser.is_connected()
    # No new edges.
    assert not (sparser.A > graph.A).nnz
    np.testing.assert_array_equal(sparser.coords, graph.coords)


def test_graph_sparsify_laplacian(graph):
    expected = reduction.graph_sparsify(graph, epsilon=0.4, seed=1).L
    L = reduction.graph_sparsify(graph.L, epsilon=0.4, seed=1)
    np.testing.assert_allclose(L.toarray(), expected.toarray(), atol=1e-10)


def test_graph_sparsify_preserves_energy(graph):
    # The mean of many sparsified Laplacians is the original one.
    L = sum(
        reduction.graph_sparsify(graph, epsilon=0.4, seed=seed).L for seed in range(20)
    )
    x = np.random.default_rng(1).normal(size=graph.N)
    np.testing.assert_allclose(x @ (L @ x) / 20, graph.dirichlet_energy(x), rtol=0.1)


def test_graph_multiresolution(graph):
    Gs = reduction.graph_multiresolution(graph, levels=3)
    assert [G.N for G in Gs] == sorted((G.N for G in Gs), reverse=True)
    assert len(Gs) == 4
    for G in Gs:
        np.testing.assert_array_equal(G.coords, graph.coords[G.mr["orig_idx"]])


@pytest.mark.parametrize("coords", [None, "line1D", "ring2D"])
def test_kron_reduction_coordinates(coords):
    graph = graphs.Graph(graphs.Ring(10).W)
    if coords is not None:
        graph.set_coordinates(coords)
    ind = np.arange(0, 10, 2)
    reduced = reduction.kron_reduction(graph, ind)
    # Two edges of weight 1 in series.
    np.testing.assert_allclose(reduced.W.toarray(), graphs.Ring(5).W.toarray() / 2)
    if coords is None:
        assert not hasattr(reduced, "coords")
    else:
        np.testing.assert_array_equal(reduced.coords, graph.coords[ind])
