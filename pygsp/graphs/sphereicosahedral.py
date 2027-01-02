import numpy as np

from ._sphere import SampledSphere


def _normalize(coords):
    return coords / np.linalg.norm(coords, axis=1, keepdims=True)


def _icosahedron():
    """Vertices and faces of the icosahedron."""
    a, b = _normalize(np.array([[1, (1 + np.sqrt(5)) / 2]]))[0]
    # Corners of three orthogonal golden rectangles.
    vertices = [[-a, b, 0], [a, b, 0], [-a, -b, 0], [a, -b, 0]]
    vertices += [[0, -a, b], [0, a, b], [0, -a, -b], [0, a, -b]]
    vertices += [[b, 0, -a], [b, 0, a], [-b, 0, -a], [-b, 0, a]]
    # Around vertex 0, adjacent faces, around vertex 3, adjacent faces.
    faces = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11]]
    faces += [[1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8]]
    faces += [[3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9]]
    faces += [[4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    return np.array(vertices), np.array(faces)


def _get_edges(faces):
    """Edges of a triangular mesh, and the edges of each face."""
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges, inverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    return edges, inverse.reshape(-1, 3)


def _subdivide(vertices, faces):
    """Divide each face in four, and project the new vertices on the sphere."""
    edges, face_edges = _get_edges(faces)
    a, b, c = faces.T
    ab, bc, ca = len(vertices) + face_edges.T  # Vertices in the middle of the edges.
    vertices = np.concatenate([vertices, _normalize(vertices[edges].sum(axis=1))])
    faces = [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
    return vertices, np.concatenate([np.stack(face, axis=1) for face in faces])


class SphereIcosahedral(SampledSphere):
    r"""Sphere sampled as a subdivided icosahedron.

    The triangular faces of an icosahedron are recursively divided in four, and
    projected to the sphere :cite:`baumgardner1985icosahedral`. The first vertices
    are those of the coarser samplings. See
    :doc:`/background/spherical_samplings`.

    Parameters
    ----------
    subdivisions : int
        Number of edges the icosahedron's edges are divided into, resulting in
        ``10 * subdivisions**2 + 2`` vertices, or ``20 * subdivisions**2`` if
        ``dual=True``. It must be a power of 2.
    dual : bool
        Whether the vertices of the graph are the vertices (``dual=False``) or the
        centers of the faces (``dual=True``) of the subdivided icosahedron.
    k : int
        Number of nearest neighbors every vertex is connected to. By default, the
        edges are those of the subdivided icosahedron, or those between adjacent
        faces if ``dual=True``.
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
    SphereCubed, SphereHealpix : other subdivided polyhedra
    SphereEquiangular, SphereGaussLegendre : rings of constant latitude
    Sphere : random sampling

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> G = graphs.SphereIcosahedral(subdivisions=4)
    >>> G
    SphereIcosahedral(n_vertices=162, n_edges=480, subdivisions=4, dual=False, scale=0.3)
    >>> fig = plt.figure()
    >>> ax1 = fig.add_subplot(131)
    >>> ax2 = fig.add_subplot(132, projection='3d')
    >>> ax3 = fig.add_subplot(133, projection='3d')
    >>> _ = ax1.spy(G.W, markersize=1.5)
    >>> _ = G.plot(ax=ax2)
    >>> G = graphs.SphereIcosahedral(subdivisions=4, dual=True)
    >>> _ = G.plot(ax=ax3, title='dual')

    """  # noqa: E501

    def __init__(self, subdivisions=4, dual=False, k=None, scale=None, **kwargs):
        if subdivisions < 1 or np.log2(subdivisions) % 1 != 0:
            raise ValueError("The number of subdivisions must be a power of 2.")

        self.subdivisions = subdivisions
        self.dual = dual

        coords, faces = _icosahedron()
        for _ in range(int(np.log2(subdivisions))):
            coords, faces = _subdivide(coords, faces)
        edges, face_edges = _get_edges(faces)

        if dual:
            coords = _normalize(coords[faces].sum(axis=1))
            # Each edge belongs to two faces.
            edges = np.argsort(face_edges.ravel(), kind="stable").reshape(-1, 2) // 3

        super().__init__(coords, k=k, scale=scale, edges=edges, **kwargs)

    def _get_extra_repr(self):
        return dict(
            subdivisions=self.subdivisions,
            dual=self.dual,
            **super()._get_extra_repr(),
        )
