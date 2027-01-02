import numpy as np

from pygsp import utils
from pygsp._nearest_neighbor import (
    estimate_radius,
    nearest_neighbor,
    sparse_distance_matrix,
)

from ..graph import Graph  # prevent circular import in Python < 3.5

_logger = utils.build_logger(__name__)


def _import_pfl():
    try:
        import pyflann as pfl
    except Exception as e:
        raise ImportError(
            "Cannot import pyflann. Choose another nearest "
            "neighbors method or try to install it with "
            "pip (or conda) install pyflann (or pyflann3). "
            "Original exception: {}".format(e)
        )
    return pfl


def _import_sklearn_neighbors():
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception as e:
        raise ImportError(
            "Cannot import sklearn.neighbors. Install scikit-learn "
            "for fallback nearest neighbors support: "
            "pip install scikit-learn. "
            "Original exception: {}".format(e)
        )
    return NearestNeighbors


def _flann_knn(features, k, dist_type, order):
    """Search with FLANN, or scikit-learn or SciPy if it isn't available."""
    try:
        pfl = _import_pfl()
        pfl.set_distance_type(dist_type, order=order)
        flann = pfl.FLANN()

        # Default FLANN parameters (I tried changing the algorithm and
        # testing performance on huge matrices, but the default one
        # seems to work best).
        neighbors, distances = flann.nn(
            features, features, num_neighbors=(k + 1), algorithm="kdtree"
        )
        _logger.debug("Using pyflann for k-NN search")
        return neighbors, distances
    except ImportError:
        _logger.debug("pyflann not available, trying scikit-learn fallback")

    # Map distance types to sklearn metrics
    metric = {
        "manhattan": "manhattan",
        "max_dist": "chebyshev",
        "minkowski": "minkowski",
    }.get(dist_type, "euclidean")
    metric_params = {}
    if metric == "minkowski":
        if order > 0:
            metric_params["p"] = order
        else:
            metric = "euclidean"  # Fallback to euclidean for invalid p

    try:
        NearestNeighbors = _import_sklearn_neighbors()
        nbrs = NearestNeighbors(
            n_neighbors=k + 1,
            algorithm="auto",
            metric=metric,
            metric_params=metric_params,
        ).fit(features)
        distances, neighbors = nbrs.kneighbors(features)
        _logger.debug("Using scikit-learn for k-NN search")
        return neighbors, distances
    except ImportError:
        _logger.debug("scikit-learn not available, falling back to scipy")

    return nearest_neighbor(
        features, metric=dist_type, order=order, k=k, backend="scipy-kdtree"
    )


class NNGraph(Graph):
    r"""Nearest-neighbor graph from given point cloud.

    Parameters
    ----------
    Xin : ndarray
        Input points, Should be an `N`-by-`d` matrix, where `N` is the number
        of nodes in the graph and `d` is the dimension of the feature space.
    NNtype : string, optional
        Type of nearest neighbor graph to create. The options are 'knn' for
        k-Nearest Neighbors or 'radius' for epsilon-Nearest Neighbors (default
        is 'knn').
    use_flann : bool, optional
        Use Fast Library for Approximate Nearest Neighbors (FLANN) or not.
        (default is False)
    center : bool, optional
        Center the data so that it has zero mean (default is True)
    rescale : bool, optional
        Rescale the data so that it lies in a l2-sphere (default is True)
    k : int, optional
        Number of neighbors for ``NNtype='knn'``, or target average degree
        when ``NNtype='radius'`` and ``epsilon`` is estimated automatically
        (default is 10). The target degree is approximate and isolated
        vertices are possible.
    sigma : float, optional
        Width of the similarity kernel.
        By default, it is set to the average of the nearest neighbor distance.
    epsilon : float, callable, or None, optional
        Radius for the epsilon-neighborhood search (default is None).
        When ``NNtype='radius'``:

        * ``None`` estimates the radius from the data as the median distance
          to the ``k``-th nearest neighbor. The resulting average degree is
          approximately ``k`` and isolated vertices are possible.
        * A positive number sets the radius directly.
        * A callable ``epsilon(points, k)`` computes the radius from the
          (optionally centered and rescaled) points and ``k``.
    plotting : dict, optional
        Dictionary of plotting parameters. See :obj:`pygsp.plotting`.
        (default is {})
    symmetrize_type : string, optional
        Type of symmetrization to use for the adjacency matrix. See
        :func:`pygsp.utils.symmetrization` for the options.
        (default is 'average')
    dist_type : string, optional
        Type of distance to compute. See
        :func:`pyflann.index.set_distance_type` for possible options.
        (default is 'euclidean')
    order : float, optional
        Only used if dist_type is 'minkowski'; represents the order of the
        Minkowski distance. (default is 0)

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> X = np.random.default_rng(42).uniform(size=(30, 2))
    >>> G = graphs.NNGraph(X)
    >>> fig, axes = plt.subplots(1, 2)
    >>> _ = axes[0].spy(G.W, markersize=5)
    >>> _ = G.plot(ax=axes[1])

    """

    def __init__(
        self,
        Xin,
        NNtype="knn",
        use_flann=False,
        center=True,
        rescale=True,
        k=10,
        sigma=None,
        epsilon=None,
        plotting={},
        symmetrize_type="average",
        dist_type="euclidean",
        order=0,
        **kwargs,
    ):
        self.Xin = Xin
        self.NNtype = NNtype
        self.use_flann = use_flann
        self.center = center
        self.rescale = rescale
        self.k = k
        self.sigma = sigma
        self.epsilon = epsilon
        self.symmetrize_type = symmetrize_type
        self.dist_type = dist_type
        self.order = order

        N, d = np.shape(self.Xin)
        Xout = self.Xin

        if k >= N:
            raise ValueError(
                "The number of neighbors (k={}) must be smaller "
                "than the number of nodes ({}).".format(k, N)
            )

        if self.center:
            Xout = self.Xin - np.kron(np.ones((N, 1)), np.mean(self.Xin, axis=0))

        if self.rescale:
            bounding_radius = 0.5 * np.linalg.norm(
                np.amax(Xout, axis=0) - np.amin(Xout, axis=0), 2
            )
            scale = np.power(N, 1.0 / float(min(d, 3))) / 10.0
            Xout = Xout * (scale / bounding_radius)  # Don't modify the input.

        params = dict(metric=dist_type, order=order, backend="scipy-kdtree")
        if self.NNtype == "knn":
            if self.use_flann:
                neighbors, distances = _flann_knn(Xout, k, dist_type, order)
            else:
                neighbors, distances = nearest_neighbor(Xout, k=k, **params)
        elif self.NNtype == "radius":
            if epsilon is None:
                epsilon = estimate_radius(Xout, k, metric=dist_type, order=order)
            elif callable(epsilon):
                epsilon = epsilon(Xout, k)
            if not epsilon > 0:
                raise ValueError(f"The radius must be positive (not {epsilon}).")
            self.epsilon = epsilon

            # Points at a distance of exactly epsilon are neighbors.
            radius = np.nextafter(epsilon, np.inf)
            neighbors, distances = nearest_neighbor(
                Xout, kind="radius", radius=radius, **params
            )
        else:
            raise ValueError(f"Unknown NNtype {self.NNtype}")

        W = sparse_distance_matrix(neighbors, distances, symmetrize=False)

        if self.sigma is None:
            if W.nnz == 0:
                raise ValueError("No neighbors found")
            self.sigma = np.mean(W.data)

        W.data = np.exp(-np.power(W.data, 2) / float(self.sigma))

        # Enforce symmetry. Note that checking symmetry with
        # np.abs(W - W.T).sum() is as costly as the symmetrization itself.
        W = utils.symmetrize(W, method=symmetrize_type)

        super().__init__(W, plotting=plotting, coords=Xout, **kwargs)

    def _get_extra_repr(self):
        return {
            "NNtype": self.NNtype,
            "use_flann": self.use_flann,
            "center": self.center,
            "rescale": self.rescale,
            "k": self.k,
            "sigma": f"{self.sigma:.2f}",
            "epsilon": (
                f"{self.epsilon:.2f}"
                if isinstance(self.epsilon, (int, float, np.number))
                else self.epsilon
            ),
            "symmetrize_type": self.symmetrize_type,
            "dist_type": self.dist_type,
            "order": self.order,
        }
