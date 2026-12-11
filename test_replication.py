import unittest
from dataclasses import replace

import numpy as np
from scipy.integrate import quad

from model import Parameters, anchor, derivatives, equilibrium
from transition import Reform, inactive_derivative, inactive_quantities, mesh_for


class StationaryTests(unittest.TestCase):
    def test_entrant_and_remaining_life_value(self):
        for par in [Parameters(), replace(Parameters(),a1=1.1,growth_elasticity=.6)]:
            with self.subTest(price=par.competitive_price):
                _, s = anchor(par)
                g, skill, eta, tau = (s[k] for k in
                                     ('growth','skill','term','adoption_delay'))

                def value(age):
                    mature = quad(lambda a: np.exp(-(par.rho+g)*(a-age)),age,eta)[0]
                    late = (quad(lambda a: np.exp(-(par.rho+g)*(a-age)),
                                 max(age,tau),eta)[0] if tau < eta else 0.)
                    return par.rent*(skill*mature+(1-skill)*late)

                wealth = quad(lambda age: g*np.exp(-g*age)*value(age),0,eta,
                              points=[tau] if tau<eta else None)[0]
                self.assertAlmostEqual(s['value'],value(0.),places=11)
                self.assertAlmostEqual(s['wealth'],wealth,places=11)

    def test_prices_resources_and_funding(self):
        par = Parameters()
        cost, s = anchor(par)
        self.assertTrue(s['feasible'])
        self.assertLess(s['low'],s['expired'])
        self.assertGreater(s['high'],1.)
        self.assertAlmostEqual(s['low']*par.competitive_price,1/par.a0+s['net'])
        self.assertAlmostEqual(s['high']-par.rent*s['expired'],s['wage']/par.a0+s['net'])
        self.assertAlmostEqual(s['profit'] - s['research']*s['wage']/par.a0,
                               par.rho*s['wealth'])
        self.assertAlmostEqual(s['resource'],0.,places=10)
        self.assertAlmostEqual(s['value'],cost*s['wage']/par.a0)

    def test_multiplier_branch_and_both_adoption_regimes(self):
        for par in [Parameters(), replace(Parameters(),a1=1.1,growth_elasticity=.6)]:
            cost, s = anchor(par)
            found = derivatives(s,cost,par)
            for fixed in [s['skill'], None]:
                eps = .00001
                upper = equilibrium(20.+eps,cost,par,s['growth'],fixed)
                lower = equilibrium(20.-eps,cost,par,s['growth'],fixed)
                numerical = (upper['growth']-lower['growth'])/(2*eps)
                column = 'endogenous' if fixed is None else 'fixed'
                self.assertAlmostEqual(numerical,found[column],places=8)


class TransitionTests(unittest.TestCase):
    def test_baseline_matches_independent_stationary_wealth(self):
        for responsive in [False,True]:
            reform = Reform(20.,mesh_for(20.),responsive)
            d = reform.diagnostics(reform.solve())
            self.assertTrue(d['accepted'])
            self.assertAlmostEqual(d['initial_wealth'],reform.base['wealth'],places=11)
            self.assertAlmostEqual(d['terminal_growth'],reform.base['growth'],places=11)

    def test_purchase_bands_and_budgets_from_independent_quantities(self):
        for term in [19.,20.3]:
            reform = Reform(term,mesh_for(term),True)
            y = reform.solve()
            q = reform.unpack(y)
            d = reform.diagnostics(y)
            self.assertTrue(d['accepted'])
            ql,qh = inactive_quantities(d['terminal_growth'],d['skill'],reform.cost,
                                        reform.par,reform.base['growth'])
            self.assertAlmostEqual(ql,q[3],places=8)
            self.assertAlmostEqual(qh,q[3]*q[4],places=8)
            self.assertGreater(d['band_margin'],0.)
            self.assertAlmostEqual(d['skill'],np.log(q[4]) /
                                   (reform.par.rho*reform.par.schooling_cost),places=9)

    def test_grandfathering(self):
        a = Reform(19.,mesh_for(19.),False)
        b = Reform(20.3,mesh_for(20.3),False)
        t = np.array([0.,19.5,20.,20.25,21.])
        old_a,new_a,_ = a.intervals(t,a.unpack(a.initial())[0])
        old_b,new_b,_ = b.intervals(t,b.unpack(b.initial())[0])
        np.testing.assert_allclose(old_a,old_b)
        self.assertEqual(old_a[2],1.)
        self.assertGreater(new_a[1],1.)
        self.assertEqual(new_b[3],1.)

    def test_local_welfare_formula(self):
        analytic = inactive_derivative()
        h = .005
        for responsive in (False,True):
            r1 = Reform(20.-h,mesh_for(20.-h),responsive)
            r2 = Reform(20.+h,mesh_for(20.+h),responsive)
            derivative = (r2.utility(r2.solve())-r1.utility(r1.solve()))/(2*h)
            field = 'welfare_responsive' if responsive else 'welfare_fixed'
            self.assertAlmostEqual(derivative,analytic[field],places=5)


if __name__ == '__main__':
    unittest.main()
