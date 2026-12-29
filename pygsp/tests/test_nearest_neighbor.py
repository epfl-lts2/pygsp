"""Test suite for the nearest neighbor module of the pygsp package."""

import numpy as np
import pytest

from pygsp._nearest_neighbor import nearest_neighbor, sparse_distance_matrix


@pytest.fixture(scope="module")
def data():
    """Random point cloud for nearest-neighbor testing."""
    return np.random.default_rng(42).uniform(size=(100, 3))


@pytest.fixture(scope="module")
def large_data():
    """Larger random point cloud for sparse distance matrix tests."""
    return np.random.default_rng(42).uniform(size=(200, 3))


@pytest.fixture(scope="module")
def ref_neighbors(data):
    """Reference neighbors from scipy-pdist backend."""
    _, nn = nearest_neighbor(data, backend='scipy-pdist', k=8)
    return nn


@pytest.fixture(scope="module")
def ref_distances(data):
    """Reference distances from scipy-pdist backend."""
    _, dist = nearest_neighbor(data, backend='scipy-pdist', k=8)
    return dist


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


class TestSafeMode:
    """Test safe-mode validation in sparse_distance_matrix."""

    def test_safe_mode_requires_kind(self, large_data):
        neighbors, distances = nearest_neighbor(large_data)
        with pytest.raises(ValueError, match='kind'):
            sparse_distance_matrix(
                neighbors, distances, safe=True, kind=None
            )
