import unittest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "independent_task"))
from study_time_statistics import gradient_descent, safe_correlation

class StudyTimeTests(unittest.TestCase):
    def setUp(self):
        self.hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])

    def test_mean_exact(self):
        self.assertAlmostEqual(float(np.mean(self.hours)), 2.8125, places=7)

    def test_population_variance_exact(self):
        self.assertAlmostEqual(float(np.var(self.hours, ddof=0)), 1.55859375, places=7)

    def test_sample_variance_exact(self):
        self.assertAlmostEqual(float(np.var(self.hours, ddof=1)), 1.78125, places=7)

    def test_constant_vector_correlation_undefined(self):
        self.assertIsNone(safe_correlation(np.ones(8), np.arange(8)))

    def test_gradient_first_step_rate_001(self):
        _, losses = gradient_descent(0.01, iterations=1, start=0.0)
        # w1 = 0 - .01*(-6) = .06; loss after the first update = (0.06-3)^2
        self.assertAlmostEqual(losses[1], 8.6436, places=7)

    def test_gradient_rate_01_reduces_loss(self):
        _, losses = gradient_descent(0.1, iterations=50)
        self.assertLess(losses[-1], losses[0])

if __name__ == "__main__":
    unittest.main()
