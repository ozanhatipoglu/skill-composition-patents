import unittest

from experiments import COST, PAR, REFERENCE
from model import derivatives
from pricing_sensitivity import comparison
from prospective import local_jacobian


class TestPricingSensitivity(unittest.TestCase):
    def test_baseline_and_responsive_prices(self):
        baseline = comparison(PAR, REFERENCE, 0., PAR.growth_elasticity)
        for prefix, expected in [('stationary', derivatives(REFERENCE, COST, PAR)),
                                 ('prospective', local_jacobian(PAR))]:
            self.assertAlmostEqual(baseline[f'{prefix}_fixed'], expected['fixed'], places=10)
            self.assertAlmostEqual(baseline[f'{prefix}_responsive'],
                                   expected['endogenous'], places=10)
        varying = comparison(PAR, REFERENCE, .05, .10)
        fixed = comparison(PAR, REFERENCE, .05, .10, responsive_price=False)
        self.assertEqual(varying['protected_price'], fixed['protected_price'])
        self.assertGreater(varying['stationary_percent'], 0.)
        self.assertGreater(varying['prospective_percent'], 0.)
