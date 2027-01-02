import numpy as np

from ._sphere import SampledSphere


class SphereCubed(SampledSphere):
    r"""Sphere sampled as a subdivided cube.

    The faces of a cube are subdivided into squares, whose centers are projected to
    the sphere. See :doc:`/background/spherical_samplings`.

    Parameters
    ----------
    subdivisions : int
        Number of edges the cube's edges are divided into, resulting in
        ``6 * subdivisions**2`` vertices.
    spacing : {'equiangular', 'equidistant'}
        Whether the vertices on a face are spaced by equal angles
        :cite:`ronchi1996cubed` or equal distances :cite:`sadourny1972cubed`. Equal
        angles give a more uniform sampling.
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
    SphereIcosahedral, SphereHealpix : other subdivided polyhedra
    SphereEquiangular, SphereGaussLegendre : rings of constant latitude
    Sphere : random sampling

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> G = graphs.SphereCubed(subdivisions=4)
    >>> G
    SphereCubed(n_vertices=96, n_edges=516, subdivisions=4, spacing=equiangular, k=10, scale=0.51)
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
        self, subdivisions=4, spacing="equiangular", k=10, scale=None, **kwargs
    ):
        self.subdivisions = subdivisions
        self.spacing = spacing

        # Centers of the squares, on a face that spans [-1, 1].
        x = (2 * np.arange(subdivisions) + 1) / subdivisions - 1
        if spacing == "equiangular":
            x = np.tan(np.pi / 4 * x)
        elif spacing != "equidistant":
            raise ValueError(f"Unknown spacing {spacing}.")

        x, y = np.meshgrid(x, x)
        x, y = x.ravel(), y.ravel()
        z = np.ones_like(x)

        coords = np.concatenate(
            [
                np.stack([-y, x, z], axis=1),  # North.
                np.stack([z, x, y], axis=1),  # Equator, centered at longitude 0°.
                np.stack([-x, z, y], axis=1),  # Equator, 90°.
                np.stack([-z, -x, y], axis=1),  # Equator, 180°.
                np.stack([x, -z, y], axis=1),  # Equator, 270°.
                np.stack([y, x, -z], axis=1),  # South.
            ]
        )
        coords /= np.linalg.norm(coords, axis=1, keepdims=True)

        super().__init__(coords, k=k, scale=scale, **kwargs)

    def _get_extra_repr(self):
        return dict(
            subdivisions=self.subdivisions,
            spacing=self.spacing,
            **super()._get_extra_repr(),
        )
