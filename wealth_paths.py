"""Track financial wealth after a new-grant reform on the early-market branch."""
import numpy as np
from scipy.integrate import quad, solve_ivp

from model import annuity


def wealth_path(times, solution, par, inherited_growth):
    """Value active patents and recover financial wealth per household in each skill group."""
    growth, skill, term, initial = (
        solution[key] for key in ('growth', 'skill', 'term', 'inherited')
    )
    rate = par.rho + growth
    premium = par.premium(growth, skill)

    def portfolio(time):
        # Divide the value of each patent vintage by the current stock of available varieties.
        old_value = 0.
        if time < par.old_term:
            old_value = quad(
                lambda issue: inherited_growth * np.exp(inherited_growth * issue - growth * time)
                * annuity(rate, issue + par.old_term - time),
                time - par.old_term, 0.,
            )[0]
        new_value = quad(
            lambda age: growth * np.exp(-growth * age) * annuity(rate, term - age),
            0., min(time, term),
        )[0]
        return par.rent * skill * (old_value + new_value)

    def skilled_budget(time, holdings):
        # The normalized expenditure can be calculated from the expired quantities.
        expired_old = np.exp(inherited_growth * min(time - par.old_term, 0.) - growth * time)
        expired_new = (np.exp(-growth * min(time, term))
                       * -np.expm1(-growth * max(time - term, 0.)))
        spending = solution['high'] - par.rent * (expired_old + expired_new)
        return par.rho * holdings + premium / par.a0 - spending

    times = np.asarray(times, dtype=float)
    aggregate = np.array([portfolio(time) for time in times])
    unskilled = np.full_like(times, initial)
    skilled = (aggregate - (1. - skill) * unskilled) / skill
    # Cross-check the portfolio calculation against the skilled household's flow budget.
    budget = solve_ivp(skilled_budget, (0., times[-1]), [initial], t_eval=times,
                       rtol=1e-10, atol=1e-12, max_step=.15)
    if not budget.success:
        raise RuntimeError(budget.message)
    return dict(time=times, aggregate=aggregate, skilled=skilled, unskilled=unskilled,
                gap=100. * (skilled / unskilled - 1.),
                budget_error=np.max(np.abs(skilled - budget.y[0])),
                wage_ratio=premium)
