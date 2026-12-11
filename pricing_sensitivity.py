"""Compute local derivatives when the protected price varies with the skilled share."""
from dataclasses import replace

import numpy as np

from model import annuity


def comparison(par, reference, price_slope, wage_elasticity, responsive_price=True):
    """Choose parameters to recover the reference growth rate, skilled share, wage ratio and term."""
    par = replace(par, growth_elasticity=wage_elasticity)
    g0, l0, eta0 = (reference[key] for key in ('growth', 'skill', 'term'))
    p = par.competitive_price

    def market(growth, skill, term):
        r = par.rho + growth
        price = 1. - price_slope * (skill if responsive_price else l0)
        margin = price - p
        wage = par.premium(growth, skill)
        expired = np.exp(-growth * term)
        value = margin * skill * annuity(r, term)
        return r, price, margin, wage, expired, value

    def stationary_baskets(growth, skill, term):
        _, price, margin, wage, expired, value = market(growth, skill, term)
        net = margin * skill * (1. - expired) - growth * value
        return (1. / par.a0 + net) / p, wage / par.a0 + net + 1. - price + margin * expired

    _, price, _, wage, expired, value = market(g0, l0, eta0)
    q, h = stationary_baskets(g0, l0, eta0)
    cost = par.a0 * value / wage
    schooling_cost = np.log(h / q) / (par.rho * l0)
    if not (p < price <= 1. and 0. < q < expired < 1. < h and 0. < cost * g0 < l0 < 1.):
        raise ValueError('Matched pricing exercise is outside the early-market region')

    def residuals(growth, skill, term, stationary):
        r, _, margin, wage, expired, value = market(growth, skill, term)
        if stationary:
            low, high = stationary_baskets(growth, skill, term)
        else:
            inherited = margin * skill * (annuity(r, eta0)
                        - np.exp(-g0 * eta0) * annuity(r - g0, eta0))
            low = (1. / par.a0 + par.rho * inherited) / p
            high = 1. + (1. - skill + wage * (skill - cost * growth)
                         - par.a1 * ((1. - skill) * low + skill)) / (par.a0 * skill)
            # Recover the skilled household’s expenditure from its present-value budget.
            protected = inherited / (margin * skill) + growth * annuity(r, term) / par.rho
            service_budget = (high - (1. - p) - wage / par.a0) / par.rho
            # Away from free entry, the budget difference equals the funding gap.
            funding_gap = growth * (value - cost * wage / par.a0) / (skill * par.rho)
            if abs(service_budget + margin * protected - inherited - funding_gap) > 1e-8:
                raise ValueError('Prospective purchasing and funding accounts disagree')
            expired = min(np.exp(-g0 * eta0), np.exp(-growth * max(term, eta0)))
        if not 0. < low < expired < 1. < high:
            raise ValueError('Derivative step crosses a household price boundary')
        return np.array([value - cost * wage / par.a0,
                         skill - np.log(high / low) / (par.rho * schooling_cost)])

    point = np.array([g0, l0, eta0])

    def multipliers(stationary, step):
        if np.max(np.abs(residuals(*point, stationary))) > 1e-10:
            raise ValueError('The matched reference does not solve the pricing case')
        jac = np.array([
            (residuals(*(point + offset), stationary) - residuals(*(point - offset), stationary))
            / (2. * increment)
            for offset, increment in zip(np.diag(point * step), point * step)
        ]).T
        a, b, t = jac[0]
        _, schooling_skill, _ = jac[1]
        fixed = -t / a
        responsive = np.linalg.solve(jac[:, :2], -jac[:, 2])[0]
        if not (a < 0. < t and schooling_skill > 0. and fixed > 0. and responsive > 0.):
            raise ValueError('Pricing exercise left the regular positive-multiplier region')
        return np.array([fixed, responsive])

    results = {}
    for case, stationary in [('stationary', True), ('prospective', False)]:
        fixed, responsive = multipliers(stationary, 1e-5)
        if np.max(abs(np.array([fixed, responsive]) - multipliers(stationary, 3e-6))) > 1e-8:
            raise ValueError('Pricing derivatives did not converge')
        results.update({f'{case}_fixed': fixed, f'{case}_responsive': responsive,
                        f'{case}_percent': 100. * (responsive / fixed - 1.)})
    return dict(price_discount=price_slope, responsive_price=responsive_price,
                wage_elasticity=wage_elasticity,
                protected_price=price, schooling_cost=schooling_cost, research_cost=cost,
                adoption_age=-np.log(q) / g0, **results)
