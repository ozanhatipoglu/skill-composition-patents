import unittest

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from age_pricing import matched_age_pricing
from experiments import PAR, REFERENCE
from model import anchor
from prospective import budget_high, equations, local_jacobian, quantities, solve
from replicate import TERMS


class HouseholdBudgetRevision(unittest.TestCase):
    def test_basket_identity_off_entry(self):
        cost, base = anchor(PAR)
        g0, skill0 = (base[name] for name in ('growth', 'skill'))
        for g, skill, term in ((g0, skill0, 21.), (.019, .35, 19.), (.021, .32, 20.)):
            _, resource, inherited = quantities(g, skill, cost, PAR, g0)
            entry = equations(g, skill, term, cost, PAR, g0)[0]
            self.assertAlmostEqual(budget_high(g, skill, term, PAR, inherited) - resource,
                                   -g / skill * entry, places=13)

    def test_budget_derivatives_and_all_local_paths(self):
        original = local_jacobian(PAR)
        reduced = local_jacobian(PAR, household_budget=False)
        self.assertLess(original['lambda_eta'], 0.)
        self.assertGreater(original['psi'], 0.)
        self.assertEqual(reduced['psi'], 0.)
        self.assertAlmostEqual(original['endogenous'], reduced['endogenous'], places=10)
        self.assertAlmostEqual(original['determinant'], reduced['determinant'], places=7)
        for term in TERMS:
            for responsive in (False, True):
                a = solve(term, responsive, PAR)
                b = solve(term, responsive, PAR, household_budget=True)
                self.assertTrue(a['valid'] and b['valid'])
                for field in ('growth', 'skill', 'low', 'high', 'inherited', 'welfare'):
                    self.assertAlmostEqual(a[field], b[field], places=10)

    def test_price_schedules_nest_baseline_and_shift_threshold(self):
        baseline = matched_age_pricing(PAR, REFERENCE, 0., .10)
        a = local_jacobian(PAR)
        self.assertAlmostEqual(baseline['prospective_psi'], a['psi'], places=7)
        self.assertLess(baseline['stationary_feedback'], 0.)
        self.assertGreater(baseline['prospective_feedback'], 0.)
        varying = matched_age_pricing(PAR, REFERENCE, .06, .10)
        self.assertGreater(varying['stationary_feedback'], 0.)
        self.assertGreater(varying['adoption_age'], REFERENCE['term'])
        self.assertTrue(np.isfinite(varying['prospective_feedback']))

    def test_age_dependent_schooling_sign_from_rank_budgets(self):
        g, skill, wage = (REFERENCE[key] for key in ('growth', 'skill', 'wage'))
        p, rho = PAR.competitive_price, PAR.rho

        def premium(term, decline):
            def margin(age):
                return 1. - p - decline * (1. - np.exp(-.10 * age))

            def value_flow(start, rate):
                return quad(lambda age: margin(age) * np.exp(-rate * age),
                            min(start, term), term)[0]

            def wealth(x):
                delay = -np.log(x) / g
                def income(start):
                    return value_flow(start, g) - value_flow(start, g + rho)
                return g * (skill * income(0.) + (1. - skill) * income(delay))

            def residual(x):
                expenditure = p * x + g * value_flow(-np.log(x) / g, g)
                return expenditure - 1. / PAR.a0 - wealth(x)

            x = brentq(residual, .1, .99)
            h = 1. - p + wage / PAR.a0 + wealth(x) - g * value_flow(0., g)
            return x > np.exp(-g * term), np.log(h / x)

        for decline in (0., .06, .15):
            for term, active in ((20., False), (26., True)):
                band_lo, low = premium(term - .001, decline)
                band_hi, high = premium(term + .001, decline)
                self.assertEqual((band_lo, band_hi), (active, active))
                self.assertEqual(high > low, active)
