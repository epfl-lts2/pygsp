"""Test suite for the nearest neighbor module of the pygsp package."""

import logging
from unittest.mock import Mock, patch

import numpy as np
import pytest
from scipy import sparse

from pygsp._nearest_neighbor import (
    distances_from_edge_mask,
    estimate_radius,
    nearest_neighbor,
    sparse_distance_matrix,
)


@pytest.fixture(scope="module")
def data():
    """Random point cloud for nearest-neighbor testing."""
    return np.random.default_rng(42).uniform(size=(100, 3))


@pytest.fixture(scope="module")
def large_data():
    """Larger random point cloud for sparse distance matrix tests."""
    return np.random.default_rng(42).uniform(size=(200, 3))


class TestNearestNeighbor:
    """Test nearest_neighbor across backends against scipy-pdist reference."""

    METRICS = ['euclidean', 'manhattan', 'max_dist', 'minkowski']
    KINDS = ['knn', 'radius']
    BACKENDS = ['scipy-kdtree', 'scipy-ckdtree', 'flann', 'nmslib']

    @pytest.mark.parametrize('metric', METRICS)
    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize('backend', BACKENDS)
    def test_backend_vs_reference(self, data, metric, kind, backend):
        # Unsupported combinations raise ValueError
        if backend == 'flann' and metric == 'max_dist':
            with pytest.raises(ValueError):
                nearest_neighbor(data, metric=metric, kind=kind, backend=backend)
            return

        if backend == 'nmslib' and metric == 'minkowski':
            with pytest.raises(ValueError):
                nearest_neighbor(data, metric=metric, kind=kind, backend=backend)
            return

        if backend == 'nmslib' and kind == 'radius':
            with pytest.raises(ValueError):
                nearest_neighbor(data, metric=metric, kind=kind, backend=backend)
            return

        # Compare each backend against scipy-pdist reference
        params = dict(features=data, metric=metric, kind=kind, radius=0.25, k=8)

        try:
            if backend == 'flann':
                other_nn, other_d = nearest_neighbor(
                    random_seed=44, target_precision=1, **params, backend=backend
                )
            else:
                other_nn, other_d = nearest_neighbor(**params, backend=backend)
        except ImportError:
            pytest.skip(f'{backend} not installed')

        ref_nn, ref_d = nearest_neighbor(backend='scipy-pdist', **params)

        if backend == 'flann':
            # FLANN is approximate; allow small differences in neighbor sets
            for a, b in zip(ref_nn, other_nn):
                assert len(set(a) - set(b)) <= 2
            for a, b in zip(ref_d, other_d):
                np.testing.assert_allclose(
                    np.mean(a).astype(np.float32), np.mean(b), atol=2e-2
                )
        else:
            # Exact backends should match closely
            for a, b, c, d in zip(ref_nn, other_nn, ref_d, other_d):
                diff = set(a) - set(b)
                assert len(diff) <= 1
                if not diff:
                    np.testing.assert_allclose(np.sort(c), np.sort(d), rtol=1e-5)

    def test_invalid_backend_raises(self, data):
        with pytest.raises(ValueError, match='Invalid backend'):
            nearest_neighbor(data, backend='nonexistent-backend')

    def test_invalid_kind_raises(self, data):
        with pytest.raises(ValueError, match='"kind" must be "knn" or "radius"'):
            nearest_neighbor(data, kind='invalid')

    @pytest.mark.parametrize(
        'backend', ['scipy-kdtree', 'scipy-ckdtree']
    )
    def test_invalid_metric_raises_kdtree(self, backend):
        """kdtree/ckdtree reject metrics with no order (order=None)."""
        data = np.random.default_rng(0).uniform(size=(20, 3))
        # Custom metric not in _orders dict → order is None
        with pytest.raises(ValueError, match='invalid metric for scipy-kdtree'):
            nearest_neighbor(
                data, backend=backend, metric='custom_unknown', order=None
            )

    def test_pdist_rejects_extra_params(self, data):
        """scipy-pdist backend raises when unexpected kwargs are passed."""
        with pytest.raises(ValueError, match='unexpected parameters'):
            nearest_neighbor(data, backend='scipy-pdist', extra_arg=True)

    @pytest.mark.parametrize('backend', ['scipy-kdtree', 'scipy-ckdtree'])
    def test_kdtree_eps_param(self, data, backend):
        """eps parameter is accepted and passed through."""
        nn, dists = nearest_neighbor(data, backend=backend, eps=0.1)
        assert nn.shape == (100, 11)  # k=10 + self

    def test_default_params(self, data):
        """Default parameters produce expected shapes."""
        nn, dists = nearest_neighbor(data)
        assert nn.shape == (100, 11)
        assert dists.shape == (100, 11)
        # first neighbor is self with distance ~0
        np.testing.assert_array_equal(nn[:, 0], np.arange(100))
        np.testing.assert_allclose(dists[:, 0], 0, atol=1e-12)

    @pytest.mark.parametrize('metric', ['euclidean', 'manhattan', 'max_dist'])
    def test_pdist_metric_variants(self, data, metric):
        """scipy-pdist works with all built-in metric aliases."""
        nn, dists = nearest_neighbor(data, backend='scipy-pdist', metric=metric)
        assert nn.shape == (100, 11)

    def test_minkowski_custom_order(self, data):
        """Minkowski distance accepts custom order."""
        for order in [1, 2, 5, np.inf]:
            nn, dists = nearest_neighbor(
                data, metric='minkowski', order=order
            )
            assert nn.shape == (100, 11)


class TestSparseDistanceMatrix:
    """Test sparse_distance_matrix construction and properties."""

    def test_symmetric_matrix(self, large_data):
        neighbors, distances = nearest_neighbor(large_data)
        W = sparse_distance_matrix(neighbors, distances, symmetrize=True)

        np.testing.assert_allclose(W.todense(), W.T.todense())
        assert (W.todense() >= 0).all()
        assert (np.diag(W.todense()) == 0).all()

    def test_asymmetric_matrix(self, large_data):
        neighbors, distances = nearest_neighbor(large_data)
        W = sparse_distance_matrix(neighbors, distances, symmetrize=False)

        assert np.sum(np.abs(W.todense() - W.T.todense())) > 0.1
        assert (W.todense() >= 0).all()
        assert (np.diag(W.todense()) == 0).all()
        np.testing.assert_allclose(np.sum(W.todense()), np.sum(distances))

    def test_kernel_transform(self, large_data):
        neighbors, distances = nearest_neighbor(large_data)
        W = sparse_distance_matrix(neighbors, 1 / (1 + distances), symmetrize=True)

        np.testing.assert_allclose(W.todense(), W.T.todense())
        assert (W.todense() >= 0).all()
        assert (np.diag(W.todense()) == 0).all()

    def test_shape_matches_data(self, large_data):
        neighbors, distances = nearest_neighbor(large_data)
        W = sparse_distance_matrix(neighbors, distances)
        assert W.shape == (200, 200)


class TestDistanceToSelf:
    """The point itself is not a neighbor, wherever the search returns it."""

    @pytest.mark.parametrize('copies', [1, 2, 10])
    @pytest.mark.parametrize('kind', ['knn', 'radius'])
    @pytest.mark.parametrize(
        'backend', ['scipy-pdist', 'scipy-kdtree', 'scipy-ckdtree']
    )
    def test_against_all_distances(self, backend, kind, copies):
        points = np.random.default_rng(0).uniform(size=(20, 2))
        points = np.repeat(points, copies, axis=0)
        expected = np.linalg.norm(points[:, None] - points[None], axis=-1)

        neighbors, distances = nearest_neighbor(
            points, kind=kind, k=5, radius=0.25, backend=backend
        )
        W = sparse_distance_matrix(neighbors, distances, symmetrize=False).tocoo()

        assert not np.any(W.row == W.col)
        np.testing.assert_allclose(W.data, expected[W.row, W.col], atol=1e-12)
        found = np.zeros(expected.shape, dtype=bool)
        found[W.row, W.col] = True
        np.fill_diagonal(expected, np.inf)
        if kind == 'radius':
            np.testing.assert_array_equal(found, expected < 0.25)
        else:
            np.testing.assert_array_equal(found.sum(axis=1), 5)
            farthest = np.where(found, expected, 0).max(axis=1)
            np.testing.assert_allclose(farthest, np.sort(expected)[:, 4], atol=1e-12)

    def test_any_order(self):
        neighbors = [np.array([1, 0, 2]), np.array([0, 1]), np.array([0, 2])]
        distances = [np.array([3., 0., 4.]), np.array([3., 0.]), np.array([4., 0.])]
        W = sparse_distance_matrix(neighbors, distances)
        np.testing.assert_array_equal(W.toarray(), [[0, 3, 4], [3, 0, 0], [4, 0, 0]])


class TestSafeMode:
    """Test safe-mode validation in sparse_distance_matrix."""

    def test_safe_mode_requires_kind(self, large_data):
        neighbors, distances = nearest_neighbor(large_data)
        with pytest.raises(ValueError, match='kind'):
            sparse_distance_matrix(
                neighbors, distances, safe=True, kind=None
            )

    def test_safe_mode_knn_validates_neighbors(self, data):
        """safe+kind='knn' asserts each row has exactly k neighbors."""
        neighbors, distances = nearest_neighbor(data, k=5)
        W = sparse_distance_matrix(
            neighbors, distances, safe=True, kind='knn', k=5
        )
        assert W.shape == (100, 100)

    def test_safe_mode_radius_warns_on_disconnected(self, data, caplog):
        """safe+kind='radius' warns when points have no neighbors."""
        # Build fake neighbors/distances where some rows are empty (self only)
        n = 10
        neighbors = [np.array([i]) for i in range(n)]
        distances = [np.array([0.0]) for _ in range(n)]

        with caplog.at_level(logging.WARNING):
            W = sparse_distance_matrix(
                neighbors, distances, safe=True, kind='radius'
            )
        assert 'have no neighboors' in caplog.text


class TestDistancesFromEdgeMask:
    """Test distances_from_edge_mask for masked distance computation."""

    def test_vector_form(self):
        X = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
        # Upper triangular only: edges (0,1), (0,2), (1,3), (2,3)
        mask = sparse.csr_matrix(
            np.array([
                [0, 1, 1, 0],
                [0, 0, 0, 1],
                [0, 0, 0, 1],
                [0, 0, 0, 0],
            ], dtype=int)
        )
        result = distances_from_edge_mask(X, mask, form='vector')
        # All unit-length edges: (0,1)=1, (0,2)=1, (1,3)=1, (2,3)=1
        np.testing.assert_allclose(
            np.sort(result), [1.0, 1.0, 1.0, 1.0]
        )

    def test_matrix_form(self):
        X = np.array([[0, 0], [3, 4], [6, 0]], dtype=float)
        mask = sparse.csr_matrix(
            np.array([
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 0],
            ], dtype=int)
        )
        result = distances_from_edge_mask(X, mask, form='matrix')
        assert sparse.issparse(result)
        dense = result.todense()
        # (0,1)=5, (0,2)=6, (1,0)=5, (2,0)=6
        np.testing.assert_allclose(dense[0, 1], 5.0)
        np.testing.assert_allclose(dense[0, 2], 6.0)
        np.testing.assert_allclose(dense[1, 0], 5.0)
        np.testing.assert_allclose(dense[2, 0], 6.0)

    def test_invalid_form_logs_error(self, caplog):
        X = np.random.default_rng(0).uniform(size=(10, 3))
        mask = sparse.csr_matrix(np.zeros((10, 10), dtype=int))
        with caplog.at_level(logging.ERROR):
            distances_from_edge_mask(X, mask, form='invalid')
        assert 'form can either be "vector" or "matrix"' in caplog.text

    def test_uses_norm(self):
        """Verify distances_from_edge_mask returns correct L2 distances."""
        X = np.array([[0, 0], [3, 4]], dtype=float)
        mask = sparse.csr_matrix(
            np.array([[0, 1], [1, 0]], dtype=int)
        )
        result = distances_from_edge_mask(X, mask, form='vector')
        # Distance between (0,0) and (3,4) is 5
        np.testing.assert_allclose(np.sort(result), [5.0, 5.0])


class TestRadiusSearchOptimization:
    """Test query_ball_point radius search for kdtree/ckdtree backends."""

    @pytest.mark.parametrize('backend', ['scipy-kdtree', 'scipy-ckdtree'])
    def test_radius_empty_result(self, backend):
        """Very small radius returns no neighbors (self only)."""
        data = np.random.default_rng(0).uniform(size=(20, 3))
        nn, dists = nearest_neighbor(data, kind='radius', radius=1e-10,
                                     backend=backend)
        for i, (n, d) in enumerate(zip(nn, dists)):
            # Only self is within tiny radius
            assert len(n) == 1
            assert n[0] == i

    @pytest.mark.parametrize('backend', ['scipy-kdtree', 'scipy-ckdtree'])
    def test_radius_all_points(self, backend):
        """Very large radius includes all points."""
        data = np.random.default_rng(0).uniform(size=(20, 3))
        nn, dists = nearest_neighbor(data, kind='radius', radius=10.0,
                                     backend=backend)
        for n in nn:
            assert len(n) == 20  # all points within radius

    @pytest.mark.parametrize('backend', ['scipy-kdtree', 'scipy-ckdtree'])
    @pytest.mark.parametrize('metric', ['euclidean', 'manhattan', 'max_dist'])
    def test_radius_distances_correct(self, backend, metric):
        """Distances returned by radius search match actual distances per metric."""
        from scipy.spatial.distance import minkowski

        p = {
            'euclidean': 2,
            'manhattan': 1,
            'max_dist': np.inf,
        }[metric]
        data = np.random.default_rng(0).uniform(size=(50, 3))
        radius = 0.3 if metric == 'euclidean' else 0.4
        nn, dists = nearest_neighbor(data, kind='radius', radius=radius,
                                     metric=metric, backend=backend)
        for i, (n, d) in enumerate(zip(nn, dists)):
            for j, dist in zip(n, d):
                actual = minkowski(data[i], data[j], p=p)
                np.testing.assert_allclose(dist, actual, atol=1e-6)

    @pytest.mark.parametrize('backend', ['scipy-kdtree', 'scipy-ckdtree'])
    def test_radius_consistency_across_metrics(self, backend):
        """Radius search results are consistent across metric types."""
        from scipy.spatial.distance import minkowski

        data = np.random.default_rng(0).uniform(size=(30, 3))
        for metric, p in [('euclidean', 2), ('manhattan', 1), ('max_dist', np.inf)]:
            radius = 0.25
            nn, dists = nearest_neighbor(data, kind='radius', radius=radius,
                                         metric=metric, backend=backend)
            # All points should have at least self
            assert all(len(n) >= 1 for n in nn)
            # Distances should be non-negative and match actual values under that metric
            for i, (n, d) in enumerate(zip(nn, dists)):
                assert all(dd >= 0 for dd in d)
                for j, dist in zip(n, d):
                    actual = minkowski(data[i], data[j], p=p)
                    np.testing.assert_allclose(dist, actual, atol=1e-6)

    @pytest.mark.parametrize('backend', ['scipy-kdtree', 'scipy-ckdtree'])
    def test_radius_integration_sparse_distance_matrix(self, backend):
        """End-to-end: nearest_neighbor(radius) -> sparse_distance_matrix produces correct graph."""
        data = np.random.default_rng(0).uniform(size=(30, 3))
        radius = 0.3
        nn, dists = nearest_neighbor(data, kind='radius', radius=radius,
                                     backend=backend)
        W = sparse_distance_matrix(nn, dists, symmetrize=False)

        # No self-loops
        assert W.shape == (30, 30)
        assert W.diagonal().sum() == 0.0

        # All edges are within radius and match actual distances
        expected = np.linalg.norm(data[:, None] - data[None], axis=-1)
        W_coo = W.tocoo()
        for d_val, r, c in zip(W_coo.data, W_coo.row, W_coo.col):
            assert d_val <= radius + 1e-12, f"Edge ({r},{c}) distance {d_val} > radius {radius}"
            np.testing.assert_allclose(d_val, expected[r, c], atol=1e-12)

        # All pairs within radius have an edge in the matrix
        found = np.zeros((30, 30), dtype=bool)
        found[W_coo.row, W_coo.col] = True
        for i in range(30):
            for j in range(30):
                if i == j:
                    continue
                if expected[i, j] < radius:
                    assert found[i, j], f"Missing edge ({i},{j}) with distance {expected[i, j]}"

    @pytest.mark.parametrize('backend', ['scipy-kdtree', 'scipy-ckdtree'])
    def test_radius_excludes_boundary(self, backend):
        """Points at exactly the radius are excluded, as with scipy-pdist."""
        grid = np.argwhere(np.ones((5, 5))).astype(float)
        for radius in [1, 2]:
            nn, _ = nearest_neighbor(grid, kind='radius', radius=radius,
                                     backend=backend)
            expected, _ = nearest_neighbor(grid, kind='radius', radius=radius,
                                           backend='scipy-pdist')
            for n, e in zip(nn, expected):
                np.testing.assert_array_equal(np.sort(n), e)

    @pytest.mark.parametrize('backend', ['scipy-kdtree', 'scipy-ckdtree'])
    def test_radius_periodic(self, backend):
        """Distances wrap around periodic dimensions only."""
        data = np.array([[0.01, 0.01], [0.99, 0.01], [0.01, 0.99]])
        nn, dists = nearest_neighbor(data, kind='radius', radius=0.1,
                                     backend=backend, boxsize=[1, 0])
        W = sparse_distance_matrix(nn, dists, symmetrize=False).toarray()
        expected = np.zeros((3, 3))
        expected[0, 1] = expected[1, 0] = 0.02
        np.testing.assert_allclose(W, expected)

    @pytest.mark.parametrize('backend', ['scipy-kdtree', 'scipy-ckdtree'])
    def test_radius_eps(self, backend):
        """An approximate search never exceeds the radius."""
        data = np.random.default_rng(0).uniform(size=(1000, 2))
        _, dists = nearest_neighbor(data, kind='radius', radius=0.3,
                                    backend=backend, eps=0.5)
        assert max(d.max() for d in dists) < 0.3


class TestEstimateRadius:
    """Test k-NN median radius estimation."""

    @pytest.mark.parametrize('n_samples', [100, 300])
    @pytest.mark.parametrize('dim', [1, 2, 5, 10, 20, 50])
    def test_uniform_average_degree(self, n_samples, dim):
        rng = np.random.default_rng(42 + dim)
        target_k = 10
        X = rng.uniform(size=(n_samples, dim))
        radius = estimate_radius(X, k=target_k)
        assert np.isfinite(radius) and radius > 0
        neighbors, _ = nearest_neighbor(
            X, kind='radius', radius=radius, backend='scipy-pdist'
        )
        avg_degree = float(np.mean([len(n) - 1 for n in neighbors]))
        assert 0.65 * target_k <= avg_degree <= 1.5 * target_k

    def test_clustered_data(self):
        rng = np.random.default_rng(21)
        centers = rng.uniform(-10.0, 10.0, size=(5, 4))
        X = np.vstack([
            rng.normal(loc=c, scale=0.2, size=(60, 4)) for c in centers
        ])
        target_k = 10
        radius = estimate_radius(X, k=target_k)
        neighbors, _ = nearest_neighbor(
            X, kind='radius', radius=radius, backend='scipy-ckdtree'
        )
        avg_degree = float(np.mean([len(n) - 1 for n in neighbors]))
        assert 0.7 * target_k <= avg_degree <= 1.4 * target_k

    @pytest.mark.parametrize(
        'metric,order',
        [
            ('euclidean', 2),
            ('manhattan', 1),
            ('minkowski', 3),
            ('max_dist', np.inf),
        ],
    )
    def test_metrics(self, metric, order):
        rng = np.random.default_rng(99)
        X = rng.uniform(size=(200, 5))
        target_k = 10
        radius = estimate_radius(X, k=target_k, metric=metric, order=order)
        neighbors, _ = nearest_neighbor(
            X,
            metric=metric,
            order=order,
            kind='radius',
            radius=radius,
            backend='scipy-pdist',
        )
        avg_degree = float(np.mean([len(n) - 1 for n in neighbors]))
        assert 0.65 * target_k <= avg_degree <= 1.5 * target_k

    def test_scale_and_translation_invariance(self):
        rng = np.random.default_rng(5)
        X = rng.uniform(size=(150, 6))
        r_base = estimate_radius(X, k=10)
        r_scaled = estimate_radius(7.5 * X + 123.0, k=10)
        np.testing.assert_allclose(r_scaled, 7.5 * r_base, rtol=1e-12)

    def test_duplicate_points_zero_radius(self):
        points = np.random.default_rng(0).uniform(size=(6, 3))
        X = np.repeat(points, 8, axis=0)
        assert estimate_radius(X, k=5) == 0.0
