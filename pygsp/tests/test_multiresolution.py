"""
Test suite for the graph reductions behind the multiresolution.

"""

import numpy as np
import pytest
from scipy import sparse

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


@pytest.mark.parametrize("ind", [[0], [2], [1, 3]])
def test_kron_reduction_few_nodes(ind):
    graph = graphs.Graph(np.triu(np.arange(1.0, 26).reshape(5, 5), 1) * 0.1)
    graph = graphs.Graph(graph.W + graph.W.T)
    others = np.setdiff1d(np.arange(5), ind)

    def schur_complement(L):
        L = L.toarray()
        coupling = L[np.ix_(ind, others)]
        solution = np.linalg.solve(L[np.ix_(others, others)], coupling.T)
        return L[np.ix_(ind, ind)] - coupling @ solution

    reduced = reduction.kron_reduction(graph, ind)
    expected = schur_complement(graph.L)
    np.testing.assert_allclose(reduced.L.toarray(), expected, atol=1e-12)

    L = graph.L + 0.1 * sparse.eye(5)
    reduced = reduction.kron_reduction(L.tocsr(), ind)
    np.testing.assert_allclose(reduced.toarray(), schur_complement(L), atol=1e-12)


@pytest.mark.parametrize(
    "graph, n_vertices",
    [
        (graphs.Star(10), [10, 1]),
        (graphs.FullConnected(2), [2, 1]),
        (graphs.Path(4), [4, 2, 1]),
    ],
)
@pytest.mark.parametrize("compute_full_eigen", [False, True])
def test_graph_multiresolution_to_one_node(graph, n_vertices, compute_full_eigen):
    levels = len(n_vertices) - 1
    options = dict(sparsify=False, compute_full_eigen=compute_full_eigen)
    Gs = reduction.graph_multiresolution(graph, levels, **options)
    assert [G.N for G in Gs] == n_vertices

    signal = np.random.default_rng(1).normal(size=graph.N)
    ca, pe = reduction.pyramid_analysis(Gs, signal)
    reconstruction, _ = reduction.pyramid_synthesis(Gs, ca[-1], pe)
    np.testing.assert_allclose(reconstruction, signal, atol=1e-10)

    with pytest.raises(ValueError, match=f"at most {levels} level"):
        reduction.graph_multiresolution(graph, levels + 1, **options)
