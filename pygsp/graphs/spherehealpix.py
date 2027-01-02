import numpy as np

from ._sphere import SampledSphere

# Distances at which the weight is 0.5, optimized for the convolutions on the graph
# to be equivariant to rotations. Given for some k and subdivisions.
_OPTIMAL_WIDTHS = {
    k: dict(zip([32, 64, 128, 256, 512, 1024], widths))
    for k, widths in {
        8: [0.02500, 0.01228, 0.00614, 0.00307, 0.00154, 0.00077],
        20: [0.03185, 0.01564, 0.00782, 0.00391, 0.00196, 0.00098],
        40: [0.042432, 0.021354, 0.010595, 0.005551],
        60: [0.051720, 0.025403, 0.012695, 0.006351],
    }.items()
}


def _optimal_scale(k, subdivisions):
    if k not in _OPTIMAL_WIDTHS:
        raise ValueError(
            f"There is no optimal scale for k={k}, only for k in "
            f"{list(_OPTIMAL_WIDTHS)}. Please choose a scale."
        )
    widths = _OPTIMAL_WIDTHS[k]
    # Distances between vertices are inversely proportional to the subdivisions.
    nearest = max([s for s in widths if s <= subdivisions], default=min(widths))
    width = widths[nearest] * nearest / subdivisions
    return width / np.sqrt(np.log(2))


def _import_healpy():
    try:
        import healpy
    except Exception as e:
        raise ImportError(
            "Cannot import healpy. Choose another graph or try to install it with "
            f"pip (or conda) install healpy. Original exception: {e}"
        )
    return healpy


class SphereHealpix(SampledSphere):
    r"""Sphere sampled with the HEALPix scheme.

    HEALPix :cite:`gorski2005healpix` is made of pixels of equal area, arranged on
    rings of constant latitude. It is a subdivision of the rhombic dodecahedron. See
    :doc:`/background/spherical_samplings`.

    This graph needs `healpy <https://healpy.readthedocs.io>`_.

    Parameters
    ----------
    subdivisions : int
        Number of edges the dodecahedron's edges are divided into (``nside``),
        resulting in ``12 * subdivisions**2`` vertices (``npix``). It must be a
        power of 2 if ``nest=True``.
    indexes : array_like of int
        Pixels to build the graph from, e.g., for partial sky observations. Default
        is all of them.
    nest : bool
        Whether the pixels are in the NESTED or RING (the default) ordering.
    k : int
        Number of nearest neighbors every vertex is connected to.
    scale : float
        Scale of the distances in the weights ``exp(-(d / scale)**2)``. If `k` is 8,
        20, 40, or 60, the default is a scale for which the convolutions on the
        graph are almost equivariant to rotations
        :cite:`defferrard2020deepsphere`. It was optimized from 32 to 1024
        subdivisions (256 for 40 and 60 neighbors), and is extrapolated otherwise.
        There is no default for another `k`.
    kwargs : dict
        Parameters passed to :class:`Graph`.

    Attributes
    ----------
    signals : dict
        Position of the vertices as latitude ``'lat'`` in [-π/2, π/2] and
        longitude ``'lon'`` in [0, 2π[.

    See Also
    --------
    SphereIcosahedral, SphereCubed : other subdivided polyhedra
    SphereEquiangular, SphereGaussLegendre : rings of constant latitude
    Sphere : random sampling

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> G = graphs.SphereHealpix(subdivisions=4)
    >>> G
    SphereHealpix(n_vertices=192, n_edges=1950, subdivisions=4, nest=False, k=20, scale=0.31)
    >>> fig = plt.figure()
    >>> ax1 = fig.add_subplot(131)
    >>> ax2 = fig.add_subplot(132, projection='3d')
    >>> ax3 = fig.add_subplot(133)
    >>> _ = ax1.spy(G.W, markersize=1.5)
    >>> _ = G.plot(ax=ax2)
    >>> G.set_coordinates('sphere', dim=2)
    >>> _ = G.plot(ax=ax3)

    """  # noqa: E501

    def __init__(
        self, subdivisions=4, indexes=None, nest=False, k=20, scale=None, **kwargs
    ):
        healpy = _import_healpy()

        self.subdivisions = subdivisions
        self.nest = nest

        if indexes is None:
            indexes = np.arange(healpy.nside2npix(subdivisions))
        coords = np.stack(healpy.pix2vec(subdivisions, indexes, nest=nest), axis=1)

        if scale is None:
            scale = _optimal_scale(k, subdivisions)

        super().__init__(coords, k=k, scale=scale, **kwargs)

    def _get_extra_repr(self):
        return dict(
            subdivisions=self.subdivisions,
            nest=self.nest,
            **super()._get_extra_repr(),
        )
