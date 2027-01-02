===================================
Graph multiresolution: Kron pyramid
===================================

In this demonstration file, we show how to reduce a graph using the PyGSP. Then we apply the pyramid to simple signal.
To start open a python shell (IPython is recommended here) and import the required packages. You would probably also import numpy as you will need it to create matrices and arrays.

.. plot::
    :context: reset

    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> from pygsp import graphs, reduction

For this demo we will be using a sensor graph with 400 nodes.
We will show the weights of the edges by their transparency. Setting ``normalize_intercept`` to 0 makes the weakest edges invisible.

.. plot::
    :context: close-figs

    >>> G = graphs.Sensor(400, distributed=True, seed=42)
    >>> G.plotting['normalize_intercept'] = 0
    >>> G.compute_fourier_basis()

The function graph_multiresolution computes the graph pyramid for you:

.. plot::
    :context: close-figs

    >>> levels = 5
    >>> Gs = reduction.graph_multiresolution(G, levels, sparsify=False)

Let's look at the graphs.
Each level keeps about half of the nodes. The Kron reduction connects the nodes that were linked through removed ones, so the reduced graphs are much denser, but most of their edges have a small weight.

.. plot::
    :context: close-figs

    >>> fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    >>> for i, (gr, ax) in enumerate(zip(Gs, axes.flat)):
    ...     _, _, weights = gr.get_edge_list()
    ...     title = 'Level {}: {} nodes, {} edges'.format(i, gr.N, gr.Ne)
    ...     _ = gr.plot(edge_color=weights, vertex_size=20, title=title, ax=ax)
    ...     ax.set_axis_off()
    >>> fig.tight_layout()

Next, we will compute the fourier basis of our different graph layers:

.. plot::
    :context: close-figs

    >>> for gr in Gs:
    ...     gr.compute_fourier_basis()

Those that were already computed are returning with an error, meaning that nothing happened.
Let's now create two signals and a filter, resp f, f2 and g:

.. plot::
    :context: close-figs

    >>> f = np.ones((G.N))
    >>> f[np.arange(G.N//2)] = -1
    >>> f = f + 10*Gs[0].U[:, 7]

    >>> f2 = np.ones((G.N, 2))
    >>> f2[np.arange(G.N//2)] = -1

    >>> g = [lambda x: 5./(5 + x)]

Here are the two signals. The two columns of f2 are identical, so we only show the first.

.. plot::
    :context: close-figs

    >>> fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    >>> _ = G.plot(f, vertex_size=30, title='f', ax=axes[0])
    >>> _ = G.plot(f2[:, 0], vertex_size=30, title='f2', ax=axes[1])
    >>> for ax in axes:
    ...     ax.set_axis_off()
    >>> fig.tight_layout()

We will run the analysis of the two signals on the pyramid and obtain a coarse approximation for each layer, with decreasing number of nodes.
Additionally, we will also get prediction errors at each node at every layer.

.. plot::
    :context: close-figs

    >>> ca, pe = reduction.pyramid_analysis(Gs, f, h_filters=g, method='exact')
    >>> ca2, pe2 = reduction.pyramid_analysis(Gs, f2, h_filters=g, method='exact')

The coarse approximations of f keep its overall shape with fewer and fewer nodes. Level 0 is the signal itself.

.. plot::
    :context: close-figs

    >>> limits = [f.min(), f.max()]
    >>> fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    >>> for i, (gr, ax) in enumerate(zip(Gs, axes.flat)):
    ...     _ = gr.plot(ca[i], edges=False, vertex_size=50, limits=limits,
    ...                 title='Approximation at level {}'.format(i), ax=ax)
    ...     ax.set_axis_off()
    >>> fig.tight_layout()

The prediction errors are what is lost from one level to the next. There is none for the last level. At level 0, the errors are largest in the middle, where f jumps and the filter smooths it.

.. plot::
    :context: close-figs

    >>> limit = max(abs(error).max() for error in pe)
    >>> fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    >>> for i, (error, ax) in enumerate(zip(pe, axes.flat)):
    ...     _ = Gs[i].plot(error, edges=False, vertex_size=50, limits=[-limit, limit],
    ...                    title='Prediction error at level {}'.format(i), ax=ax)
    >>> for ax in axes.flat:
    ...     ax.set_axis_off()
    >>> fig.tight_layout()

Given the pyramid, the coarsest approximation and the prediction errors, we will now reconstruct the original signal on the full graph.

.. plot::
    :context: close-figs

    >>> f_pred, _ = reduction.pyramid_synthesis(Gs, ca[levels], pe, method='exact')
    >>> f_pred2, _ = reduction.pyramid_synthesis(Gs, ca2[levels], pe2, method='exact')

The reconstruction can't be told apart from the original signal.

.. plot::
    :context: close-figs

    >>> fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    >>> _ = G.plot(f, vertex_size=30, limits=limits, title='Original', ax=axes[0])
    >>> _ = G.plot(f_pred, vertex_size=30, limits=limits, title='Reconstructed', ax=axes[1])
    >>> for ax in axes:
    ...     ax.set_axis_off()
    >>> fig.tight_layout()

Here are the final errors for each signal after reconstruction.

.. plot::
    :context: close-figs

    >>> err = np.linalg.norm(f_pred-f)/np.linalg.norm(f)
    >>> err2 = np.linalg.norm(f_pred2-f2)/np.linalg.norm(f2)
    >>> assert (err < 1e-10) & (err2 < 1e-10)
