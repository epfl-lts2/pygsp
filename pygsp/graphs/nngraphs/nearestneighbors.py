from numbers import Real

import numpy as np
from scipy import sparse

from pygsp import utils
from pygsp._nearest_neighbor import (
    estimate_radius,
    nearest_neighbor,
    sparse_distance_matrix,
)

from ..graph import Graph  # prevent circular import in Python < 3.5

_logger = utils.build_logger(__name__)


class NearestNeighbors(Graph):
    r"""Nearest-neighbor graph from given point cloud.

    Vertices are points, connected to their nearest neighbors. An edge between
    two points at a distance :math:`d` has the weight

    .. math:: \exp \left( - \left( \frac{d}{\text{scale}} \right)^2 \right).

    Parameters
    ----------
    features : ndarray
        Input points. Should be an `N`-by-`d` matrix, where `N` is the number
        of nodes in the graph and `d` is the dimension of the feature space.
    k : int, optional
        Maximum number of neighbors. Every point is connected to its `k`
        nearest neighbors. Default is 10 if `radius` is not given, and no limit
        otherwise. If `radius` is estimated, it is the target for the average
        number of neighbors instead, and the default is 10.
    radius : float, 'estimate', or callable, optional
        Maximum distance between neighbors. Every point is connected to all the
        points which are not further away. By default, there is no limit.
        If both `k` and `radius` are given, a point is connected to its `k`
        nearest neighbors, except those which are further away than `radius`.
        With 'estimate', the radius is the median distance to the `k`-th nearest
        neighbor. The average number of neighbors is then close to `k`, but some
        points may have none.
        A function ``radius(features, k)`` can be given to estimate it in another
        way. It gets the centered and rescaled points.
    metric : string or float, optional
        Distance between points: 'euclidean' (the default), 'manhattan' (or
        'cityblock'), 'max_dist' (or 'chebyshev'). A number is the order of a
        Minkowski distance. Some backends support more metrics.
    scale : float, optional
        Scale of the distances in the similarity kernel, in the same unit as
        the distances. By default, it is set to the average distance between
        neighbors. Points that are much further away (about 27 times) are not
        connected, because the weights are rounded to 0. A warning is logged.
    center : bool, optional
        Center the data so that it has zero mean (default is True)
    rescale : bool, optional
        Rescale the data so that it lies in a l2-sphere (default is True).
        Note that `radius` and `scale` apply to the rescaled data.
    symmetrize_type : string, optional
        Type of symmetrization to use for the adjacency matrix. See
        :func:`pygsp.utils.symmetrize` for the options.
        (default is 'average')
    backend : string, optional
        Method to search for neighbors: 'scipy-kdtree' (the default),
        'scipy-ckdtree', 'scipy-pdist', 'flann' (needs cyflann), or 'nmslib'.
        The last two are approximate.
    kwargs : dict
        Parameters passed to :class:`Graph`.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> X = np.random.default_rng(42).uniform(size=(30, 2))
    >>> G = graphs.NearestNeighbors(X)
    >>> fig, axes = plt.subplots(1, 2)
    >>> _ = axes[0].spy(G.W, markersize=5)
    >>> _ = G.plot(ax=axes[1])

    At most 5 neighbors, and none further away than 0.3.

    >>> G = graphs.NearestNeighbors(X, k=5, radius=0.3, rescale=False)

    All the neighbors within a radius, which is set to get about 5 of them.

    >>> G = graphs.NearestNeighbors(X, k=5, radius='estimate')

    """

    def __init__(
        self,
        features,
        k=None,
        radius=None,
        *,
        metric="euclidean",
        scale=None,
        center=True,
        rescale=True,
        symmetrize_type="average",
        backend="scipy-kdtree",
        **kwargs,
    ):
        features = np.asanyarray(features)
        N, d = features.shape

        if isinstance(radius, str):
            if radius != "estimate":
                raise ValueError(f"Unknown radius '{radius}'.")
            radius = estimate_radius
        if k is None and (radius is None or callable(radius)):
            k = 10
        if k is not None and not 1 <= k < N:
            raise ValueError(
                f"The number of neighbors (k={k}) must be at least 1, and smaller "
                f"than the number of nodes ({N})."
            )
        if center:
            features = features - np.mean(features, axis=0)

        if rescale:
            bounding_radius = 0.5 * np.linalg.norm(np.ptp(features, axis=0))
            size = np.power(N, 1.0 / float(min(d, 3))) / 10.0
            features = features * (size / bounding_radius)

        params = dict(metric=metric, backend=backend)
        if isinstance(metric, Real):
            params.update(metric="minkowski", order=metric)
        elif metric in ["cityblock", "chebyshev"]:
            names = {"cityblock": "manhattan", "chebyshev": "max_dist"}
            params.update(metric=names[metric])

        if radius is estimate_radius:
            radius, k = estimate_radius(features, k, **params), None
        elif callable(radius):
            radius, k = radius(features, k), None
        if radius is not None and not radius > 0:
            raise ValueError(f"The radius must be positive (not {radius}).")

        if k is not None:
            neighbors, distances = nearest_neighbor(features, k=k, **params)
        else:
            # Points at a distance of exactly radius are neighbors.
            neighbors, distances = nearest_neighbor(
                features, kind="radius", radius=np.nextafter(radius, np.inf), **params
            )

        W = sparse_distance_matrix(neighbors, distances, symmetrize=False)

        if k is not None and radius is not None:
            W = W.tocoo()
            near = W.data <= radius
            W = sparse.csr_matrix(
                (W.data[near], (W.row[near], W.col[near])), shape=W.shape
            )

        if scale is None:
            if W.nnz == 0:
                raise ValueError("No neighbors found")
            scale = self._default_scale(W.data)
        if not scale > 0:
            raise ValueError(f"The scale must be positive (not {scale}).")

        W.data = np.exp(-((W.data / scale) ** 2))
        n_zeros = np.count_nonzero(W.data == 0)
        if n_zeros > 0:
            _logger.warning(
                f"{n_zeros} neighbors are too far to be connected: their weight is "
                "0. Consider increasing the scale."
            )

        # Enforce symmetry. Note that checking symmetry with
        # np.abs(W - W.T).sum() is as costly as the symmetrization itself.
        W = utils.symmetrize(W, method=symmetrize_type)

        self.k = k
        self.radius = radius
        self.metric = metric
        self.scale = scale
        self.center = center
        self.rescale = rescale
        self.symmetrize_type = symmetrize_type
        self.backend = backend

        super().__init__(W, coords=features, **kwargs)

    @staticmethod
    def _default_scale(distances):
        return np.mean(distances)

    def _get_extra_repr(self):
        attrs = {}
        if self.k is not None:
            attrs["k"] = self.k
        if self.radius is not None:
            attrs["radius"] = f"{self.radius:.2g}"
        attrs.update(
            {
                "metric": self.metric,
                "scale": f"{self.scale:.2g}",
                "center": self.center,
                "rescale": self.rescale,
                "symmetrize_type": self.symmetrize_type,
                "backend": self.backend,
            }
        )
        return attrs
