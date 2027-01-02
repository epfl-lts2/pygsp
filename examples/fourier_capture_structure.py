r"""
Graph structure captured by the Fourier modes
=============================================

The Fourier modes :attr:`pygsp.graphs.Graph.U` are the eigenvectors of the graph
Laplacian :attr:`pygsp.graphs.Graph.L`. As such, they capture the structure of
the graph. The first modes (ordered by eigenvalue) vary slowly along the edges
and capture the large-scale structure, such as communities or the main
directions of a manifold. The later ones capture finer and finer details. That
is why a signal that is well explained by a graph has a low-frequency content.
"""

import numpy as np
from matplotlib import pyplot as plt

import pygsp as pg

# %%
# Laplacian eigenmaps
# -------------------
#
# `Laplacian eigenmaps
# <https://en.wikipedia.org/wiki/Nonlinear_dimensionality_reduction#Laplacian_eigenmaps>`_
# use the first modes for dimensionality reduction: the vertex :math:`v_i` is
# placed at :math:`(u_1(v_i), u_2(v_i))`. The mode :math:`u_0` is skipped because
# it is constant on a connected graph.
#
# Below, each graph is drawn with its own coordinates (top) and with its first
# two non-constant modes as coordinates (bottom). The modes are computed from the
# edges only, and the colors are the same in both rows. The communities of the
# stochastic block model, invisible in a random layout, get separated. The sensor
# network and the grid are laid out in the plane again, up to some deformation.
# The Swiss roll is unrolled: the vertices are ordered along the spiral. As it is
# much longer than wide, :math:`u_2` also varies along the spiral, at twice the
# frequency of :math:`u_1`, which gives a parabola.

N_COMMUNITIES = 4

sbm = pg.graphs.StochasticBlockModel(200, k=N_COMMUNITIES, p=0.3, q=0.01, seed=42)
sbm.set_coordinates("random2D", seed=42)
sensor = pg.graphs.Sensor(200, seed=42)
grid = pg.graphs.Grid2d(10, 16)
roll = pg.graphs.SwissRoll(400, seed=42)

# The color of a vertex is its community or its position.
examples = [
    ("Stochastic block model", sbm, sbm.z),
    ("Sensor network", sensor, sensor.coords[:, 0]),
    ("Grid", grid, grid.coords[:, 0]),
    ("Swiss roll", roll, np.hypot(roll.x[0], roll.x[2])),
]

fig = plt.figure(figsize=(14, 7))

for i, (name, graph, color) in enumerate(examples):
    graph.compute_fourier_basis()
    options = dict(vertex_size=30, colorbar=False)

    projection = "3d" if graph.coords.shape[1] == 3 else None
    ax = fig.add_subplot(2, 4, i + 1, projection=projection)
    graph.plot(color, ax=ax, title=name, **options)
    ax.set_axis_off()

    graph.set_coordinates(graph.U[:, 1:3])
    graph.plotting.pop("limits", None)  # Limits of the previous coordinates.
    ax = fig.add_subplot(2, 4, i + 5)
    graph.plot(color, ax=ax, title="", **options)
    ax.set(xlabel="$u_1$", ylabel="$u_2$", xticks=[], yticks=[])

fig.tight_layout()

# %%
# How many modes are needed?
# --------------------------
#
# The modes play the same role as the components of a `principal component
# analysis <https://en.wikipedia.org/wiki/Principal_component_analysis>`_ (PCA),
# the eigenvectors of a covariance matrix. Indeed, the pseudo-inverse
# :math:`L^+` of the Laplacian is the covariance of random signals that are
# smooth on the graph. It has the same eigenvectors as :math:`L`, with
# eigenvalues :math:`1 / \lambda_i`. The first Fourier modes are hence the first
# principal components, and the best low-rank approximation of :math:`L^+` is
#
# .. math:: L^+_k = \sum_{i=1}^{k} \frac{1}{\lambda_i} u_i u_i^\top.
#
# The approximation error tells how much of the structure is captured by the
# first :math:`k` non-constant modes.

N_VERTICES = 100


def approximation_errors(graph):
    graph.compute_fourier_basis()
    target = np.linalg.pinv(graph.L.toarray(), hermitian=True)
    approximation = np.zeros_like(target)
    errors = [1]
    for e, u in zip(graph.e[1:], graph.U.T[1:]):
        approximation += np.outer(u, u) / e
        errors.append(np.linalg.norm(target - approximation) / np.linalg.norm(target))
    return errors


# The graphs must be connected: only the first eigenvalue is zero.
graphs = {
    "Fully connected": pg.graphs.FullConnected(N_VERTICES),
    "Erdős–Rényi": pg.graphs.ErdosRenyi(N_VERTICES, p=0.2, seed=42),
    "Barabási–Albert": pg.graphs.BarabasiAlbert(N_VERTICES, m0=3, m=3, seed=42),
    "Stochastic block model": pg.graphs.StochasticBlockModel(
        N_VERTICES, k=N_COMMUNITIES, p=0.5, q=0.02, seed=42
    ),
    "Grid": pg.graphs.Grid2d(int(N_VERTICES**0.5)),
    "Sensor network": pg.graphs.Sensor(N_VERTICES, seed=42),
    "Swiss roll": pg.graphs.SwissRoll(N_VERTICES, seed=42),
}

fig, ax = plt.subplots(figsize=(8, 5))
for name, graph in graphs.items():
    ax.plot(approximation_errors(graph), label=name)
ax.set_xlabel("number of non-constant Fourier modes $k$")
ax.set_ylabel(r"approximation error $\|L^+ - L^+_k\|_F \, / \, \|L^+\|_F$")
ax.legend()
fig.tight_layout()

# %%
# A few modes suffice for the graphs that have a large-scale structure. The grid,
# the sensor network, and the Swiss roll are low-dimensional. For the stochastic
# block model, the error drops over the first three modes, which separate the
# four communities, and then decreases slowly: there is no structure inside the
# communities. The Erdős–Rényi graph has no large-scale structure, and its error
# decreases slowly from the start. In the fully connected graph, all vertices are
# equivalent and no mode is more informative than another.
