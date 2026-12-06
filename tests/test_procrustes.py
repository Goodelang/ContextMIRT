import unittest
import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import pearsonr

class TestProcrustes(unittest.TestCase):
    def test_orthogonal_procrustes(self):
        np.random.seed(42)
        A = np.random.uniform(0.5, 2.0, size=(50, 3))
        random_mat = np.random.randn(3, 3)
        Q, _ = np.linalg.qr(random_mat)
        B = A @ Q + np.random.normal(0, 0.01, size=(50, 3))
        R, _ = orthogonal_procrustes(B, A)
        B_aligned = B @ R
        r_aligned = pearsonr(A.flatten(), B_aligned.flatten())[0]
        self.assertGreater(r_aligned, 0.99)

if __name__ == '__main__':
    unittest.main()
