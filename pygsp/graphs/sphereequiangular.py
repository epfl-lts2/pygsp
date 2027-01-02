import numpy as np
from scipy import sparse

from pygsp import utils

from .graph import Graph  # prevent circular import in Python < 3.5


class SphereEquiangular(Graph):
    r"""Sphere sampled with an equiangular scheme.

    The sphere is sampled as a grid whose vertices are separated by equal
    latitudinal and longitudinal angles. It is made of rings of constant
    latitude, from north to south, with the same number of vertices.

    Vertices are connected to their neighbors on the same ring and on the
    adjacent rings. Edge weights are the reciprocal of the distances between
    vertices, as proposed in :cite:`khasanova2017omnidirectional`. See
    :cite:`driscoll1994sphere` for a sampling theorem on such grids, and
    :doc:`/background/spherical_samplings` for an introduction.

    Parameters
    ----------
    nlat : int
        Number of latitudes, including the poles if they are sampled.
    nlon : int
        Number of vertices per ring (at least 3). Default is ``2 * nlat``.
    poles : {0, 1, 2}
        Number of poles to sample. A pole is a single vertex, connected to all
        the vertices of the nearest ring.

        * 0: the first and last rings are at ``dlat/2`` from the poles, where
          ``dlat = π/nlat`` is the angle between rings. The graph has
          ``nlat*nlon`` vertices.
        * 1: the north pole is sampled, and the last ring is at
          ``dlat = π/nlat`` from the south pole. The graph has
          ``(nlat-1)*nlon + 1`` vertices.
        * 2: both poles are sampled, and ``dlat = π/(nlat-1)``. The graph has
          ``(nlat-2)*nlon + 2`` vertices.

    Attributes
    ----------
    signals : dict
        Position of the vertices as latitude ``'lat'`` in [-π/2, π/2] and
        longitude ``'lon'`` in [0, 2π[. The longitude of a pole is 0.

    See Also
    --------
    SphereGaussLegendre : rings at the zeros of the Legendre polynomial
    SphereIcosahedral, SphereCubed, SphereHealpix : subdivided polyhedra
    Sphere : random sampling of the sphere
    Grid2d : grid on the plane

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> G = graphs.SphereEquiangular(nlat=6)
    >>> G
    SphereEquiangular(n_vertices=72, n_edges=132, nlat=6, nlon=12, poles=0)
    >>> fig = plt.figure()
    >>> ax1 = fig.add_subplot(131)
    >>> ax2 = fig.add_subplot(132, projection='3d')
    >>> ax3 = fig.add_subplot(133)
    >>> _ = ax1.spy(G.W, markersize=1.5)
    >>> _ = G.plot(ax=ax2)
    >>> G.set_coordinates('sphere', dim=2)
    >>> _ = G.plot(ax=ax3)

    Sampling of the poles:

    >>> fig = plt.figure()
    >>> for poles in range(3):
    ...     G = graphs.SphereEquiangular(nlat=6, poles=poles)
    ...     ax = fig.add_subplot(1, 3, poles + 1, projection='3d')
    ...     _ = G.plot(ax=ax, title=f'poles={poles}')

    """

    def __init__(self, nlat=8, nlon=None, poles=0, **kwargs):
        if nlon is None:
            nlon = 2 * nlat

        if poles not in [0, 1, 2]:
            raise ValueError("poles must be 0, 1, or 2.")
        if nlat <= poles:
            raise ValueError("There should be at least one ring besides the poles.")
        if nlon < 3:
            raise ValueError("There should be at least 3 vertices per ring.")

        self.nlat = nlat
        self.nlon = nlon
        self.poles = poles

        lat = np.linspace(np.pi / 2, -np.pi / 2, nlat, endpoint=(poles == 2))
        if poles == 0:
            lat -= np.pi / nlat / 2
        lon = np.linspace(0, 2 * np.pi, nlon, endpoint=False)

        # Vertex at each point of the grid. All the points at a pole are the same.
        grid = np.ones((nlat, nlon), dtype=int)
        if poles >= 1:
            grid[0, 1:] = 0
        if poles == 2:
            grid[-1, 1:] = 0
        is_first = grid.astype(bool)
        grid = np.cumsum(grid).reshape(nlat, nlon) - 1
        rings = grid[(poles >= 1) : nlat - (poles == 2)]

        lat, lon = np.meshgrid(lat, lon, indexing="ij")
        lat, lon = lat[is_first], lon[is_first]
        coords = np.stack(utils.latlon2xyz(lat, lon), axis=1)

        # Each vertex is connected to the next one on its ring, and to the south.
        sources = np.concatenate([rings.ravel(), grid[:-1].ravel()])
        targets = np.concatenate([np.roll(rings, -1, axis=1).ravel(), grid[1:].ravel()])
        weights = 1 / np.linalg.norm(coords[sources] - coords[targets], axis=1)

        W = sparse.csr_matrix((weights, (sources, targets)), (len(lat), len(lat)))
        W = W + W.T

        super().__init__(W, coords=coords, **kwargs)

        self.set_signal(lat, "lat")
        self.set_signal(lon, "lon")

    def _get_extra_repr(self):
        return dict(nlat=self.nlat, nlon=self.nlon, poles=self.poles)
