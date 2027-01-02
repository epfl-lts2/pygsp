from __future__ import division

import unittest
import numpy as np
from pygsp._nearest_neighbor import nearest_neighbor as nn
from pygsp._nearest_neighbor import sparse_distance_matrix
from scipy import sparse
import pygsp as pg
from pygsp.utils import distanz
from pygsp.graphs.learned import *

class TestCase(unittest.TestCase):
    def test_prox_sum_log(self):
        np.testing.assert_array_less(0,prox_sum_log(np.random.randn((10)),0.1))
    def test_isvector(self):
        assert(isvector(4)==False)
        assert(isvector([4,4])==False)
        assert(isvector(np.array([4,4,4]))==True)
        assert(isvector(np.zeros([3,4]))==False)
        assert(isvector(np.zeros([3]))==True)
        assert(isvector(np.zeros([3,0]))==False)
        assert(isvector(np.zeros([3,1]))==False)
        assert(isvector(sparse.csr_matrix((10,1)))==True)
        
    def test_issymetric(self):
        data = np.random.RandomState(42).uniform(size=(100, 3))
        # neighbors, distances = nn(data, backend='flann')
        neighbors, distances = nn(data)
        W = sparse_distance_matrix(neighbors, distances)
        assert(issymetric(W))
        W3 = W.copy()
        W3[:,0] = -W3[:,0]
        assert(issymetric(W3)==False)
        
    def test_squareform_sp(self):
        data = np.random.RandomState(42).uniform(size=(100, 3))
        # neighbors, distances = nn(data, backend='flann')
        neighbors, distances = nn(data)
        W = sparse_distance_matrix(neighbors, distances)
        w = squareform_sp(W)
        W2 = squareform_sp(w)
        np.testing.assert_array_almost_equal(W.todense(), W2.todense())
        
    def test_sum_squareform(self):
        nt =10
        # a) Create a random symetric matrix
        A = np.random.rand(nt,nt)
        A = A +A.transpose()
        A = A - np.diag(np.diag(A))
        # b) Make the test
        res1 = np.sum(A, axis=1)
        a = squareform_sp(A)
        S,St = sum_squareform(nt)
        res2 = S.dot(a)
        np.testing.assert_allclose(res1,res2)
        np.testing.assert_array_equal(S.transpose().todense(), St.todense())
        
    def test_sum_squareform_sparse(self):
        data = np.random.uniform(size=(100, 3))
        # neighbors, distances = nn(data, backend='flann')
        neighbors, distances = nn(data)
        W = sparse_distance_matrix(neighbors, distances)
        nt = W.shape[0]
        # b) Make the test
        res1 = np.squeeze(np.asarray(np.sum(W.todense(), axis=1)))
        w = squareform_sp(W)
        S,St = sum_squareform(nt, w)
        wfull = w.data
        res2 = S.dot(wfull)
        np.testing.assert_allclose(res1,res2)
        np.testing.assert_array_equal(S.transpose().todense(), St.todense())
        
    def test_linmap(self):
        np.testing.assert_array_almost_equal(lin_map(np.arange(10)/10,[0,10],[0,1]),np.arange(10))
        np.testing.assert_array_almost_equal(lin_map(np.arange(11)/10,[0,10]),np.arange(11))
        
    def test_norm_S(self):
        edge_mask = None
        for n in range(15):
            S, St = sum_squareform(10, mask=edge_mask)
            res1 = np.linalg.norm(S.todense(),2)
            res2 = norm_S(S)
            np.testing.assert_allclose(res1,res2)
            
    def test_learn_graph_log(self):
        # Create a bunch of signals
        n=100
        d = 400
        G = pg.graphs.Sensor(N=n,k=6, seed=0)
        G.compute_fourier_basis()
        # g = pg.filters.Heat(G, scale=5)
        g = pg.filters.Filter(G,lambda x:1/(1+5*x))
        S = np.random.randn(n,d)
        X = np.squeeze(g.filter(S))
        
        Z = distanz(X.transpose())
        k=6
        theta, theta_min, theta_max = gsp_compute_graph_learning_theta(Z, k)
        learned_W, _ = learn_graph_log_degree(theta*Z, verbosity=0)
        
        neighbors, distances = nn(X, k=3*k, kind='knn')  
        np.testing.assert_equal(distances[:,0],0)
        dmat = distances[:,1:]
        theta2, theta_min2, theta_max2 = gsp_compute_graph_learning_theta(dmat, k)
        np.testing.assert_allclose(theta, theta2)
        np.testing.assert_allclose(theta_min, theta_min2)
        np.testing.assert_allclose(theta_max, theta_max2)
        W = sparse_distance_matrix(neighbors, distances)
        learned_W2, _ = learn_graph_log_degree(W*theta2, edge_mask=W>0, verbosity=0)
        assert(np.sum(np.abs(learned_W2.todense()-learned_W))/np.sum(np.abs(learned_W))<3e-3)
        
    def test_learn_graph_log_degree_verbosity(self):
        """Test that every level of verbosity can be printed."""
        X = np.random.RandomState(42).normal(size=(20, 5))
        Z = distanz(X.transpose())**2
        expected, _ = learn_graph_log_degree(Z, verbosity=0)
        for verbosity in range(1, 5):
            W, _ = learn_graph_log_degree(Z, verbosity=verbosity)
            np.testing.assert_equal(W, expected)

    def test_learned_from_smooth_signals_basic(self):
        """Test LearnedFromSmoothSignals graph construction."""
        np.random.seed(42)
        n = 50
        d = 100
        G = pg.graphs.Sensor(N=n, k=6, seed=0)
        G.compute_fourier_basis()
        g = pg.filters.Filter(G, lambda x: 1 / (1 + 5 * x))
        S = np.random.randn(n, d)
        X = np.squeeze(g.filter(S))

        param_opt = {'verbosity': 0}
        learned_G = pg.graphs.LearnedFromSmoothSignals(X, k=6, param_opt=param_opt)

        # Basic properties
        assert learned_G.W.shape == (n, n), "Wrong graph size"
        assert sparse.issparse(learned_G.W), "W should be sparse"

        # The learned graph should have edges
        assert learned_G.W.nnz > 0, "Learned graph should have edges"

        # Store coordinates for visualization
        learned_G.coords = G.coords

        # Check optimization statistics were stored
        assert hasattr(learned_G, '_stat'), "Should have optimization stats"

    def test_learned_from_smooth_signals_sparse(self):
        """Test LearnedFromSmoothSignals with sparse mode."""
        np.random.seed(42)
        n = 50
        d = 100
        G = pg.graphs.Sensor(N=n, k=6, seed=0)
        G.compute_fourier_basis()
        g = pg.filters.Filter(G, lambda x: 1 / (1 + 5 * x))
        S = np.random.randn(n, d)
        X = np.squeeze(g.filter(S))

        param_opt = {'verbosity': 0}
        learned_G = pg.graphs.LearnedFromSmoothSignals(
            X, k=6, sparse=True, kk=18, param_opt=param_opt
        )

        assert learned_G.W.shape == (n, n)
        assert learned_G.W.nnz > 0

    def test_learned_from_smooth_signals_with_ab(self):
        """Test LearnedFromSmoothSignals with explicit a and b parameters."""
        np.random.seed(42)
        n = 50
        d = 100
        G = pg.graphs.Sensor(N=n, k=6, seed=0)
        G.compute_fourier_basis()
        g = pg.filters.Filter(G, lambda x: 1 / (1 + 5 * x))
        S = np.random.randn(n, d)
        X = np.squeeze(g.filter(S))

        # Pre-compute theta for a and b
        Z = distanz(X.transpose())
        k = 6
        theta, theta_min, theta_max = gsp_compute_graph_learning_theta(Z, k)
        a = 1.0 / theta
        b = 10.0 / theta

        param_opt = {'verbosity': 0}
        learned_G = pg.graphs.LearnedFromSmoothSignals(
            X, a=a, b=b, param_opt=param_opt
        )

        assert learned_G.W.shape == (n, n)
        assert learned_G.W.nnz > 0

    def test_learned_from_smooth_signals_laplacian(self):
        """Test that LearnedFromSmoothSignals can compute Laplacian."""
        np.random.seed(42)
        n = 50
        d = 100
        G = pg.graphs.Sensor(N=n, k=6, seed=0)
        G.compute_fourier_basis()
        g = pg.filters.Filter(G, lambda x: 1 / (1 + 5 * x))
        S = np.random.randn(n, d)
        X = np.squeeze(g.filter(S))

        param_opt = {'verbosity': 0}
        learned_G = pg.graphs.LearnedFromSmoothSignals(X, k=6, param_opt=param_opt)

        # Compute Laplacian
        learned_G.compute_laplacian()
        assert hasattr(learned_G, 'L'), "Should have Laplacian"
        assert learned_G.L.shape == (n, n)

        # Compute Fourier basis
        learned_G.compute_fourier_basis()
        assert hasattr(learned_G, 'e'), "Should have eigenvalues"
        assert hasattr(learned_G, 'U'), "Should have eigenvectors"


suite = unittest.TestLoader().loadTestsFromTestCase(TestCase)