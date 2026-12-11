"""Compare local derivatives when the administered price changes during the patent term."""
from dataclasses import replace

import numpy as np

from model import annuity
from prospective import multipliers


def matched_age_pricing(par, reference, decline, elasticity):
    """Reset education and research costs to preserve reference growth, skill, wages and term."""
    g0, skill0, term0 = (reference[key] for key in ('growth', 'skill', 'term'))
    decay = 0.10
    par = replace(par, growth_elasticity=elasticity)
    p, rho = par.competitive_price, par.rho

    def rent_annuity(rate, term):
        return ((par.rent - decline) * annuity(rate, term)
                + decline * annuity(rate + decay, term))

    def baskets(g, skill, term, prospective):
        r = rho + g
        wage = par.premium(g, skill)
        value = skill * rent_annuity(r, term)
        if prospective:
            inherited = (skill * g0 / (r - g0)
                         * (rent_annuity(g0, term0) - rent_annuity(r, term0)))
            q = (1. / par.a0 + rho * inherited) / p
            h = wage / par.a0 + rho * inherited + par.rent - rho * inherited / skill
            h -= g * rent_annuity(r, term)
        else:
            gross = g * rent_annuity(g, term)
            net = skill * gross - g * value
            q = (1. / par.a0 + net) / p
            h = 1. - p + wage / par.a0 + net - gross
        return q, h, value, wage

    point = np.array([g0, skill0, term0])
    q, h, value, wage = baskets(*point, False)
    inherited_q, inherited_h, _, _ = baskets(*point, True)
    cost = value * par.a0 / wage
    schooling_cost = np.log(h / q) / (rho * skill0)
    if max(abs(inherited_q - q), abs(inherited_h - h)) > 1e-12:
        raise ValueError('Stationary and inherited benchmarks differ')
    if not (0. < q < np.exp(-g0 * term0) < 1. < h and 0. < cost * g0 < skill0 < 1.):
        raise ValueError('Matched reference lies outside the reported price and labor bands')

    def residual(g, skill, term, prospective):
        q, h, value, wage = baskets(g, skill, term, prospective)
        expired = np.exp(-g * term)
        if prospective:
            expired = min(np.exp(-g0 * term0), np.exp(-g * max(term, term0)))
        if not 0. < q < expired < 1. < h:
            raise ValueError('Derivative stencil crosses a price boundary')
        return np.array([value - cost * wage / par.a0,
                         skill - np.log(h / q) / (rho * schooling_cost)])

    results = {}
    for label, prospective in [('stationary', False), ('prospective', True)]:
        step = 1e-5 * point
        matrix = np.array([
            (residual(*(point + offset), prospective) - residual(*(point - offset), prospective))
            / (2. * increment)
            for offset, increment in zip(np.diag(step), step)
        ]).T
        result = multipliers(matrix)
        # On a regular positive branch the sign of this margin is the sign of chi - psi.
        margin = result['T'] * result['lambda_gamma'] - result['A'] * result['lambda_eta']
        results.update({f'{label}_margin': margin, f'{label}_chi': result['chi'],
                        f'{label}_psi': result['psi'], f'{label}_entry_slope': result['A'],
                        f'{label}_schooling_slope': result['E_lambda'],
                        f'{label}_fixed': result['fixed'],
                        f'{label}_feedback': 100. * (result['endogenous'] / result['fixed'] - 1.)})
    return dict(decline=decline, expiry_price_drop=decline * (1. - np.exp(-decay * term0)),
                elasticity=elasticity, adoption_age=-np.log(q)/g0,
                kappa=cost, schooling_cost=schooling_cost, **results)
