import warnings

import numpy as np

from .nearestneighbors import NearestNeighbors


class NNGraph(NearestNeighbors):
    r"""Deprecated, use :class:`NearestNeighbors` instead.

    The weights are :math:`\exp(-d^2 / \text{sigma})`, as in previous versions.
    With :class:`NearestNeighbors`, they are
    :math:`\exp(-(d / \text{scale})^2)`. Use ``scale=np.sqrt(sigma)`` to get the
    same ones. By default, sigma is the average distance between neighbors.

    The other parameters are replaced as follows:

    * ``Xin`` by ``features``,
    * ``NNtype='knn'`` by ``k``, and ``NNtype='radius'`` by ``radius``,
    * ``epsilon`` by ``radius``, and ``epsilon=None`` by ``radius='estimate'``,
    * ``dist_type`` and ``order`` by ``metric``,
    * ``use_flann`` by ``backend``. It is ignored: the search is always exact.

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
        warnings.warn(
            "NNGraph is deprecated, use NearestNeighbors instead. Its weights are "
            "different, see the documentation of NNGraph.",
            DeprecationWarning,
            stacklevel=2,
        )
        if NNtype not in ["knn", "radius"]:
            raise ValueError(f"Unknown NNtype {NNtype}")

        radius = None
        if NNtype == "radius":
            radius = "estimate" if epsilon is None else epsilon
            if epsilon is not None and not callable(epsilon):
                k = None  # It was ignored.

        super().__init__(
            Xin,
            k=k,
            radius=radius,
            metric=order if dist_type == "minkowski" else dist_type,
            scale=None if sigma is None else np.sqrt(sigma),
            center=center,
            rescale=rescale,
            symmetrize_type=symmetrize_type,
            plotting=plotting,
            **kwargs,
        )

        self.Xin = Xin
        self.NNtype = NNtype
        self.use_flann = use_flann
        self.sigma = self.scale**2 if sigma is None else sigma
        self.epsilon = epsilon if NNtype == "knn" else self.radius
        self.dist_type = dist_type
        self.order = order

    @staticmethod
    def _default_scale(distances):
        return np.sqrt(np.mean(distances))
