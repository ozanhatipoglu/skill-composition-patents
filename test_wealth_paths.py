import unittest

import numpy as np

from model import Parameters
from prospective import solve
from wealth_paths import wealth_path


class TestFinancialWealth(unittest.TestCase):
    def test_initial_shares_budget_and_turnover(self):
        par = Parameters()
        for term, direction in ((19., -1), (par.old_term, 0), (20.3, 1)):
            with self.subTest(term=term):
                solution = solve(term, True, par)
                self.assertTrue(solution['valid'])
                times = [0., 5., 10., 19., 20., 20.3, 25., 30.]
                path = wealth_path(times, solution, par, par.reference_growth)
                self.assertAlmostEqual(path['skilled'][0], solution['inherited'], places=12)
                self.assertTrue(np.all(path['unskilled'] == path['unskilled'][0]))
                self.assertLess(path['budget_error'], 1e-8)
                self.assertGreater(path['wage_ratio'], 1.)
                self.assertAlmostEqual(path['gap'][-1], path['gap'][-2], places=10)
                if direction == 0:
                    self.assertLess(np.max(np.abs(path['gap'])), 1e-8)
                else:
                    self.assertTrue(np.all(direction * path['gap'][1:] > 0.))
