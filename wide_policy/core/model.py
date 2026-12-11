"""Solve for balanced growth when patents expire and households start with equal equity."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq, root_scalar


@dataclass(frozen=True)
class Parameters:
    rho: float = .04
    a0: float = 2.
    a1: float = 1.55
    schooling_cost: float = 42.
    wage_level: float = 1.95
    skill_elasticity: float = .15
    growth_elasticity: float = .10
    reference_skill: float = .38
    reference_growth: float = .02
    old_term: float = 20.

    @property
    def competitive_price(self):
        return self.a1 / self.a0

    @property
    def rent(self):
        return 1 - self.competitive_price

    def premium(self, growth, skill):
        return (self.wage_level * (skill / self.reference_skill) ** (-self.skill_elasticity)
                * (growth / self.reference_growth) ** self.growth_elasticity)


def annuity(rate, length):
    if abs(rate) < 1e-12:
        return length
    return -np.expm1(-rate * length) / rate


def entrant(growth, skill, low_quantity, term, par):
    rate = par.rho + growth
    delay = np.maximum(-np.log(low_quantity) / growth, 0.)
    low_stream = np.exp(-rate * delay) * annuity(rate, np.maximum(term - delay, 0.))
    return par.rent * (skill * annuity(rate, term) + (1 - skill) * low_stream)


def quantities(expenditure, expired, par):
    """Recover the basket from spending when expired varieties come first in the purchase order."""
    return np.maximum(expenditure, np.minimum(expenditure / par.competitive_price,
                                             expenditure + par.rent * expired))


def stationary(growth, skill, term, research_cost, par=Parameters()):
    wage = par.premium(growth, skill)
    expired = np.exp(-growth * term)

    def components(net):
        low = quantities(1 / par.a0 + net, expired, par)
        high = quantities(wage / par.a0 + net, expired, par)
        value = entrant(growth, skill, low, term, par)
        profit = par.rent * (skill * (1 - expired) + (1 - skill)
                             * max(min(low, 1.) - expired, 0.))
        return low, high, value, profit

    def wealth_error(net):
        _, _, value, profit = components(net)
        return net - profit + growth * value

    net = brentq(wealth_error, -1e-12, par.rent + 1e-12, xtol=1e-14)
    low, high, value, profit = components(net)
    premium = np.log(high / low) / par.rho
    skill_target = np.clip(premium / par.schooling_cost, 0, 1)
    production = par.a1 * ((1 - skill) * min(low, 1.) + skill * min(high, 1.))
    production += par.a0 * ((1 - skill) * max(low - 1, 0) + skill * max(high - 1, 0))
    research = research_cost * growth
    entry = value - wage * research_cost / par.a0
    return dict(growth=growth, skill=skill, term=term, wage=wage, low=low, high=high,
                research=research, value=value, profit=profit, wealth=net / par.rho,
                net=net, entry=entry, schooling=skill-skill_target,
                resource=production - (1 - skill + wage * (skill - research)),
                expired=expired, adoption_delay=-np.log(low) / growth,
                feasible=0 < low < 1 < high and 0 < research < skill and 0 < skill < 1)


def schooling(growth, term, par):
    return brentq(lambda skill: stationary(growth, skill, term, 0., par)['schooling'],
                  1e-5, 1 - 1e-5, xtol=1e-13)


def anchor(par=Parameters()):
    g, eta = par.reference_growth, par.old_term
    skill = schooling(g, eta, par)
    s = stationary(g, skill, eta, 0., par)
    cost = par.a0 * s['value'] / s['wage']
    return cost, stationary(g, skill, eta, cost, par)


def equilibrium(term, cost, par, guess, fixed=None):
    """Follow a nearby stationary root. The caller must check continuity and feasibility."""
    def residual(g):
        skill = schooling(g, term, par) if fixed is None else fixed
        return stationary(g, skill, term, cost, par)['entry']
    solution = root_scalar(lambda log_g: residual(np.exp(log_g)),
                           x0=np.log(guess), x1=np.log(guess)+.001, xtol=1e-11)
    if not solution.converged:
        raise ValueError("Local stationary continuation did not converge")
    g = np.exp(solution.root)
    skill = schooling(g, term, par) if fixed is None else fixed
    row = stationary(g, skill, term, cost, par)
    if not row['feasible'] or abs(row['entry']) > 1e-8:
        raise ValueError('Stationary solution outside maintained regimes')
    return row


def derivatives(row, cost, par):
    g, l, eta = (row[name] for name in ('growth', 'skill', 'term'))
    regime = row['low'] > row['expired']
    jac = []
    for j, step in enumerate([g * 1e-5, l * 1e-5, eta * 1e-5]):
        args = np.array([g, l, eta])
        offset = np.eye(3)[j] * step
        lower = stationary(*(args - offset), cost, par)
        upper = stationary(*(args + offset), cost, par)
        if any((s['low'] > s['expired']) != regime for s in [lower, upper]):
            raise ValueError('Derivative crosses adoption threshold')
        jac.append([(upper[f] - lower[f]) / (2 * step)
                    for f in ('entry', 'schooling', 'low', 'high')])
    (a, b, t), (eg, el, ee), _, _ = np.array(jac).T
    lg, le = -eg / el, -ee / el
    fixed, endogenous = -t / a, -(t + b * le) / (a + b * lg)
    return dict(A=a, B=b, T=t, E_skill=el, skill_growth=lg, skill_term=le,
                chi=-b * lg / a, psi=-b * le / t, fixed=fixed, endogenous=endogenous)


def weak_skill_bias(par, benchmark):
    """Remove the direct effect of growth on the wage ratio and preserve the reference ratio."""
    anchored = benchmark['wage'] * (benchmark['skill'] / par.reference_skill) ** par.skill_elasticity
    return replace(par, growth_elasticity=0., wage_level=anchored)
