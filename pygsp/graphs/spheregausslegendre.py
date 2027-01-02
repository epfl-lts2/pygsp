import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.special import roots_legendre

from pygsp import utils

from ._sphere import SampledSphere


class SphereGaussLegendre(SampledSphere):
    r"""Sphere sampled with a Gauss-Legendre scheme.

    The sphere is sampled at rings of constant latitude, from north to south. The
    latitudes are given by the zeros of the Legendre polynomial. See
    :doc:`/background/spherical_samplings` and :cite:`keiner2008quadrature`.

    Parameters
    ----------
    nlat : int
        Number of rings of constant latitude.
    nlon : int or {'ecmwf-octahedral'}
        Number of vertices per ring, for a full grid of ``nlat*nlon`` vertices.
        Default is ``2 * nlat``.
        If ``'ecmwf-octahedral'``, the grid is reduced towards the poles
        :cite:`hortal1991reduced`. There are ``4*i + 16`` vertices on the i-th
        ring from the nearest pole, starting from 1.
    k : int
        Number of nearest neighbors every vertex is connected to.
    scale : float
        Scale of the distances in the weights ``exp(-(d / scale)**2)``. Default is
        the average length of the edges.
    kwargs : dict
        Parameters passed to :class:`Graph`.

    Attributes
    ----------
    signals : dict
        Position of the vertices as latitude ``'lat'`` in [-π/2, π/2] and
        longitude ``'lon'`` in [0, 2π[.

    See Also
    --------
    SphereEquiangular : rings at equal angles
    SphereIcosahedral, SphereCubed, SphereHealpix : subdivided polyhedra
    Sphere : random sampling

    Notes
    -----
    On full grids, the vertices of a ring get close to each other near the poles.
    When `k` is too small, they are only connected to their own ring, and the graph
    is disconnected (e.g., with 32 latitudes and 10 neighbors). A warning is logged.
    Increase `k`, or use a reduced grid.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> G = graphs.SphereGaussLegendre(nlat=8)
    >>> G
    SphereGaussLegendre(n_vertices=128, n_edges=688, nlat=8, nlon=16, k=10, scale=0.38)
    >>> fig = plt.figure()
    >>> ax1 = fig.add_subplot(131)
    >>> ax2 = fig.add_subplot(132, projection='3d')
    >>> ax3 = fig.add_subplot(133)
    >>> _ = ax1.spy(G.W, markersize=1.5)
    >>> _ = G.plot(ax=ax2)
    >>> G.set_coordinates('sphere', dim=2)
    >>> _ = G.plot(ax=ax3)

    """

    def __init__(self, nlat=8, nlon=None, k=10, scale=None, **kwargs):
        if nlon is None:
            nlon = 2 * nlat

        if isinstance(nlon, str):
            if nlon != "ecmwf-octahedral":
                raise ValueError(f"Unknown reduced grid {nlon}.")
            ring = np.arange(nlat)
            sizes = 4 * (np.minimum(ring, ring[::-1]) + 1) + 16
        else:
            sizes = np.full(nlat, nlon)

        self.nlat = nlat
        self.nlon = nlon

        lat = np.repeat(-np.arcsin(roots_legendre(nlat)[0]), sizes)
        lon = [np.linspace(0, 2 * np.pi, size, endpoint=False) for size in sizes]
        coords = np.stack(utils.latlon2xyz(lat, np.concatenate(lon)), axis=1)

        super().__init__(coords, k=k, scale=scale, **kwargs)

        if connected_components(self.W, directed=False, return_labels=False) > 1:
            self.logger.warning(
                f"The graph is disconnected near the poles with k={k} neighbors. "
                "Increase k, or use a reduced grid."
            )

    def _get_extra_repr(self):
        return dict(nlat=self.nlat, nlon=self.nlon, **super()._get_extra_repr())
