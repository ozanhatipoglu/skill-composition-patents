import unittest
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from derivatives import analytic, finite_difference, matched_shape, education_distribution
from experiments import (COST,PAR,REFERENCE, asset_resume, benchmark_reference)
from model import anchor, schooling, stationary
from prospective import decomposition, local_jacobian, solve
from replicate import TERMS


class RegimeAudit(unittest.TestCase):
    def test_stationary_derivatives_and_signs(self):
        for par in (PAR,replace(PAR,a1=1.1,growth_elasticity=.6)):
            cost,state=anchor(par)
            d=analytic(state,cost,par)
            active=d['active']
            self.assertGreater(d['x_lambda'],0)
            self.assertGreater(d['E_lambda'],1)
            self.assertGreater(d['T'],0)
            self.assertGreater(d['B'],0)
            self.assertEqual(d['D_eta']>0,active)
            self.assertEqual(d['lambda_eta']>0,active)
            self.assertEqual(d['psi']<0,active)
            columns=[('A','B','T'),('E_gamma','E_lambda','E_eta'),
                     ('x_gamma','x_lambda','x_eta'),('h_gamma','h_lambda','h_eta'),
                     ('b_gamma','b_lambda','b_eta'),('D_gamma','D_lambda','D_eta')]
            v=np.array([[d[name] for name in row] for row in columns])
            np.testing.assert_allclose(v,finite_difference(state,cost,par,1e-5),
                                       rtol=1e-6,atol=2e-7)

    def test_direction_with_conditionally_responsive_schooling_at_kink(self):
        def state(term):
            return stationary(.02,schooling(.02,term,PAR),term,COST,PAR)

        def gap(term):
            s=state(term)
            return s['low']-s['expired']

        term=brentq(gap,20,23)
        for step in [1e-3,1e-5]:
            self.assertLess(gap(term-step),0.)
            self.assertGreater(gap(term+step),0.)
            self.assertLess(state(term)['skill'],state(term-step)['skill'])
            self.assertLess(state(term)['skill'],state(term+step)['skill'])

    def test_density_changes_magnitude_at_same_cutoff(self):
        s=REFERENCE
        estimates=[]
        for a in [.65,1.,1.6]:
            shape=matched_shape(a,s['skill'])
            cutoff=np.log(s['high']/s['low'])/PAR.rho
            cdf,density=education_distribution(cutoff,PAR,shape)
            self.assertAlmostEqual(cdf,s['skill'],places=11)
            estimates.append((density,analytic(s,COST,PAR,shape)['response_ratio']))
        self.assertTrue(all(x[1]<1 for x in estimates))
        self.assertLess(min(x[1] for x in estimates),max(x[1] for x in estimates))

    def test_unequal_shares_nest_equal_equilibrium(self):
        equal=asset_resume(0.,20.)
        self.assertAlmostEqual(equal['growth'],REFERENCE['growth'],places=10)
        self.assertAlmostEqual(equal['skill_low'],equal['skill_high'],places=10)
        unequal=asset_resume(.90,20.)
        self.assertGreater(unequal['skill_low'],unequal['skill_high'])
        self.assertAlmostEqual(unequal['resource'],0.,places=10)


class ProspectiveAudit(unittest.TestCase):
    def test_common_fixed_schooling_slope_and_different_feedback(self):
        stationary_slope=analytic(REFERENCE,COST,PAR)
        prospective_slope=local_jacobian()
        self.assertAlmostEqual(stationary_slope['fixed'],prospective_slope['fixed'],places=10)
        self.assertLess(stationary_slope['endogenous'],stationary_slope['fixed'])
        self.assertLess(prospective_slope['fixed'],prospective_slope['endogenous'])

    def test_exact_welfare_decomposition_and_price_bands(self):
        for responsive in (False,True):
            base=solve(20.,responsive)
            for term in TERMS:
                outcome=solve(term,responsive)
                self.assertTrue(outcome['valid'])
                parts=decomposition(base,outcome,PAR.rho)
                self.assertAlmostEqual(parts['total'],PAR.rho*(outcome['welfare']-base['welfare']),
                                       places=12)
                if not responsive:
                    self.assertEqual(parts['composition'],0.)
                    self.assertEqual(parts['education'],0.)
        self.assertAlmostEqual(decomposition(solve(20.,True),solve(20.3,True),PAR.rho)
                               ['growth_share'],.9799297371706968,places=8)

    def test_joint_target_counterexample(self):
        alternative=benchmark_reference()
        self.assertAlmostEqual(alternative['research'],.010625,places=10)
        self.assertGreater(alternative['stat_amplification'],0.)
        self.assertGreater(alternative['prosp_amplification'],0.)
