import numpy as np
from scipy import sparse

from pygsp import utils
from pygsp._nearest_neighbor import nearest_neighbor, sparse_distance_matrix

from .graph import Graph  # prevent circular import in Python < 3.5


class SampledSphere(Graph):
    r"""Base class of the graphs whose vertices are on the unit sphere.

    Edges are given, or connect every vertex to its `k` nearest neighbors. Their
    weights are ``exp(-(d / scale)**2)``, where ``d`` is the (euclidean) distance
    between two vertices.

    Parameters
    ----------
    coords : ndarray
        3D coordinates of the vertices, on the unit sphere.
    k : int or None
        Number of nearest neighbors. Only None if there are `edges`.
    scale : float or None
        Scale of the distances. By default, the average length of the edges.
    edges : ndarray
        Pairs of connected vertices, each pair being given once.
    kwargs : dict
        Parameters passed to :class:`Graph`.

    """

    def __init__(self, coords, k=None, scale=None, edges=None, **kwargs):
        N = len(coords)

        if k is not None:
            if not 1 <= k < N:
                raise ValueError(
                    f"The number of neighbors (k={k}) must be at least 1, and "
                    f"smaller than the number of vertices ({N})."
                )
            neighbors, distances = nearest_neighbor(coords, k=k, backend="scipy-kdtree")
            W = sparse_distance_matrix(neighbors, distances)
        else:
            sources, targets = edges.T
            distances = np.linalg.norm(coords[sources] - coords[targets], axis=1)
            W = sparse.csr_matrix((distances, (sources, targets)), (N, N))
            W = (W + W.T).tocsr()

        if scale is None:
            scale = np.mean(W.data)
        if not scale > 0:
            raise ValueError(f"The scale must be positive (not {scale}).")
        W.data = np.exp(-((W.data / scale) ** 2))

        self.k = k
        self.scale = scale

        super().__init__(W, coords=coords, **kwargs)

        lat, lon = utils.xyz2latlon(*coords.T)
        self.set_signal(lat, "lat")
        self.set_signal(lon, "lon")

    def _get_extra_repr(self):
        attrs = {} if self.k is None else {"k": self.k}
        attrs["scale"] = f"{self.scale:.2g}"
        return attrs
