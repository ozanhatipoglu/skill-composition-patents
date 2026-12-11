"""Check stationary equilibria across changes in the price of the marginal purchase."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

PACKAGE = Path(__file__).resolve().parent / "core"
sys.path.insert(0, str(PACKAGE))

from model import Parameters, anchor, annuity, quantities


def stationary(growth, skill, term, cost, par):
    """Solve the balanced-growth conditions when either group can buy with a delay or at a boundary."""
    expired = np.exp(-growth*term)
    wage = par.premium(growth,skill)
    rate = par.rho+growth
    shares = np.array([1-skill,skill])

    def flows(net):
        x = quantities(np.array([1.,wage])/par.a0 + net,expired,par)
        age = np.maximum(-np.log(x)/growth,0.)
        value = par.rent*np.dot(shares,np.exp(-rate*age)*annuity(rate,
                              np.maximum(term-age,0.)))
        gains = par.rent*np.dot(shares,np.maximum(np.minimum(x,1.)-expired,0.))
        return x,value,gains

    def error(net):
        _,v,p = flows(net)
        return net-p+growth*v

    net = brentq(error,-1e-12,par.rent+1e-12,xtol=1e-14)
    x,value,_ = flows(net)
    return value-cost*wage/par.a0, x


def stationary_roots(term, skill, par=Parameters()):
    """Locate sign changes in the entry condition at positive growth and the specified skilled share."""
    cost,_=anchor(par)
    wage_floor = par.reference_growth*((skill/par.reference_skill)**par.skill_elasticity
                                       /par.wage_level)**(1/par.growth_elasticity)
    grid = np.geomspace(wage_floor,skill/cost,900)
    def f(g): return stationary(g,skill,term,cost,par)[0]
    values = np.array([f(g) for g in grid])
    roots = [brentq(f,a,b,xtol=1e-13) for a,b,fa,fb in zip(
              grid[:-1],grid[1:],values[:-1],values[1:]) if fa*fb<0]
    return [(g,*stationary(g,skill,term,cost,par)[1]) for g in roots]

