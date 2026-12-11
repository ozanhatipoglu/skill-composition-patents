"""Selected perfect-foresight reforms with constant marginal price bands.

All cash and quantity flows are measured separately. The solver proposes a
local equilibrium. Independent residuals and household optimality gate reporting.
"""
import numpy as np
from scipy.optimize import least_squares
from numpy.polynomial.legendre import leggauss

from model import Parameters, anchor, annuity

NODES, WEIGHTS = leggauss(8)


def steps(mesh):
    widths = np.diff(mesh)
    return (mesh[:-1, None] + widths[:, None] * (.5 + .5 * NODES)).ravel(), (
        widths[:, None] * .5 * WEIGHTS).ravel()


class Path:
    def __init__(self, mesh, rates):
        self.mesh = mesh
        self.rates = rates
        width = np.diff(mesh)
        self.slopes = np.diff(rates) / width
        self.levels = np.r_[0, np.cumsum(width * (rates[1:] + rates[:-1]) / 2)]

    def integral(self, t):
        i = np.minimum(np.searchsorted(self.mesh, t, side='right') - 1, len(self.mesh)-1)
        u = t - self.mesh[i]
        return self.levels[i] + u * (self.rates[i] + .5 * u * np.r_[self.slopes, 0.][i])

    def rate(self, t):
        return np.interp(t, self.mesh, self.rates)

    def inverse(self, level):
        level = np.maximum(level, 0.)
        i = np.searchsorted(self.levels, level, side='right') - 1
        difference = level - self.levels[i]
        slope = np.r_[self.slopes, 0.][i]
        return self.mesh[i] + 2 * difference / (self.rates[i] + np.sqrt(
            np.maximum(self.rates[i] ** 2 + 2 * slope * difference, 0.)))


class Discount:
    def __init__(self, path):
        self.path = path
        self.levels = np.r_[0, np.cumsum(self.partial(np.arange(len(path.slopes)),
                                                    np.diff(path.mesh)))]

    def partial(self, i, width):
        loc = width[..., None] * (.5 + .5 * NODES)
        value = np.exp(-self.path.levels[i, None] - loc * (
            self.path.rates[i, None] + .5 * loc * np.r_[self.path.slopes, 0.][i, None]))
        return .5 * width * (value @ WEIGHTS)

    def integral(self, t):
        i = np.searchsorted(self.path.mesh, t, side='right') - 1
        return self.levels[i] + self.partial(i, t - self.path.mesh[i])


class Reform:
    def __init__(self, term, mesh, responsive, par=Parameters()):
        self.term, self.mesh, self.responsive, self.par = term, np.asarray(mesh), responsive, par
        self.cost, self.base = anchor(par)
        self.T = self.mesh[-1]
        self.size = len(mesh)
        self.low_price = 1. if self.base['low'] > self.base['expired'] else par.competitive_price
        self.quad, self.weights = steps(self.mesh)
        self.heritage_times, self.heritage_weights = steps(
            np.unique(np.r_[self.mesh[self.mesh < par.old_term], par.old_term]))

    def initial(self):
        b = self.base
        return np.r_[np.full(self.size, b['growth']), np.full(self.size, b['growth']),
                     np.log([b['low'], b['high']/b['low']]),
                     [b['skill']] if self.responsive else []]

    def unpack(self, y):
        growth = Path(self.mesh, y[:self.size])
        real_return = Path(self.mesh, y[self.size:2*self.size])
        interest = Path(self.mesh, real_return.rates + self.par.rho)
        low, ratio = np.exp(y[2*self.size:2*self.size+2])
        skill = y[-1] if self.responsive else self.base['skill']
        return growth, real_return, interest, low, ratio, skill

    def intervals(self, t, growth):
        prior = np.exp(self.base['growth'] * np.minimum(t - self.par.old_term, 0.))
        current_low = np.exp(growth.integral(np.maximum(t - self.term, 0.)))
        frontier = np.exp(growth.integral(t))
        return prior, current_low, frontier

    def flows(self, t, q):
        growth, real_return, interest, low, ratio, skill = q
        n0, n1, frontier = self.intervals(t, growth)
        low_q = low * np.exp(real_return.integral(t))
        real = np.stack([low_q, low_q * ratio])
        protected = np.maximum(np.minimum(real, 1.) - n0, 0) + np.maximum(
            np.minimum(real, frontier) - n1, 0)
        varieties = np.minimum(real, frontier)
        outlays = real - self.par.rent * (varieties - protected)
        labor = self.par.a1 * varieties + self.par.a0 * (real - varieties)
        wage = self.par.premium(growth.rate(t), skill)
        return real, outlays, labor, wage, frontier

    def entry(self, t, q):
        growth, real_return, interest, low, ratio, skill = q
        frontier_log = growth.integral(t)
        discount = Discount(interest)
        end = t + self.term
        discount_end = discount.integral(end)
        adoption = np.clip(real_return.inverse(frontier_log - np.log(low)), t, end)
        members = skill * (discount_end - discount.integral(t))
        members += (1-skill) * (discount_end - discount.integral(adoption))
        return (self.par.rent * members * np.exp(interest.integral(t))
                - self.cost * self.par.premium(growth.rate(t), skill) / self.par.a0)

    def initial_wealth(self, q, dense=False):
        _, real_return, interest, low, ratio, skill = q
        t, weights = self.heritage_times, self.heritage_weights
        if dense:
            t, weights = steps(np.unique(np.r_[self.mesh[self.mesh < self.par.old_term],
                np.linspace(0, self.par.old_term, 301)]))
        inherited_lower = np.exp(self.base['growth'] * (t - self.par.old_term))
        cutoff = low * np.exp(real_return.integral(t))
        demand = (1-skill) * np.maximum(np.minimum(cutoff, 1.) - inherited_lower, 0)
        demand += skill * np.maximum(np.minimum(cutoff*ratio, 1.) - inherited_lower, 0)
        return self.par.rent * np.dot(weights, demand * np.exp(-interest.integral(t)))

    def budgets(self, q, dense=False):
        growth, _, interest, _, _, _ = q
        t, weights = self.quad, self.weights
        if dense:
            t, weights = steps(np.sort(np.r_[self.mesh, (self.mesh[:-1]+self.mesh[1:])/2]))
        _, outlays, _, wage, frontier = self.flows(t, q)
        wages = np.stack([frontier, frontier * wage]) / self.par.a0
        present_values = (outlays-wages) @ (weights * np.exp(-interest.integral(t)))
        # Integrate the post-splice window directly. Outlays depend on vintages
        # issued before the splice until the last of those patents expires.
        window = self.T + max(self.term, self.par.old_term)
        t, weights = steps(np.linspace(self.T, window, 41 if dense else 15))
        _, outlays, _, wage, frontier = self.flows(t, q)
        wages = np.stack([frontier, frontier*wage]) / self.par.a0
        present_values += (outlays-wages) @ (weights * np.exp(-interest.integral(t)))
        _, outlays, _, wage, frontier = self.flows(np.array([window]), q)
        wages = np.stack([frontier, frontier*wage]) / self.par.a0
        tail_rate = self.par.rho + growth.rates[-1] - q[1].rates[-1]
        present_values += (outlays[:,0]-wages[:,0])*np.exp(-interest.integral(window))/tail_rate
        return present_values - self.initial_wealth(q, dense=dense)

    def resources(self, t, q):
        growth, _, _, _, _, skill = q
        _, _, labor, wage, frontier = self.flows(t, q)
        used = ((1-skill)*labor[0] + skill*labor[1]) / frontier
        supplied = 1-skill + wage * (skill-self.cost*growth.rate(t))
        return used - supplied

    def residual(self, y):
        q = self.unpack(y)
        _, ret, _, _, ratio, skill = q
        return np.r_[self.entry(self.mesh, q), self.resources(self.mesh, q),
                     .1*self.budgets(q)[0], 10*(y[self.size-1]-ret.rates[-1]),
                     [skill - np.log(ratio) / (self.par.rho*self.par.schooling_cost)]
                     if self.responsive else []]

    def solve(self, previous=None):
        start = self.initial()
        if previous is not None:
            old, vector = previous
            q = old.unpack(vector)
            start[:self.size] = q[0].rate(self.mesh)
            start[self.size:2*self.size] = q[1].rate(self.mesh)
            start[2*self.size:2*self.size+2] = np.log([q[3], q[4]])
            if self.responsive:
                start[-1] = q[-1]
        if max(abs(self.residual(start))) < 1e-10:
            return start
        lower = np.r_[np.full(2*self.size, .001), [-3, .01], [.01] if self.responsive else []]
        upper = np.r_[np.full(2*self.size, .10), [0, 1.2], [.95] if self.responsive else []]
        result = least_squares(self.residual, start, bounds=(lower,upper),
                               xtol=2e-11, gtol=5e-13, ftol=2e-11, max_nfev=35)
        if max(abs(self.residual(result.x))) > 5e-6:
            raise ValueError('Transition equations did not converge')
        return result.x

    def utility(self, y):
        _, ret, _, low, ratio, skill = self.unpack(y)
        rho = self.par.rho
        future = np.dot(self.weights, np.exp(-rho*self.quad)*ret.rate(self.quad))
        future += ret.rates[-1]*np.exp(-rho*self.T)/rho
        return ((1 + np.log(low) + skill*np.log(ratio) + future)/rho
                - self.par.schooling_cost*skill**2/2)

    def consumer_gap(self, t, q):
        """Return the largest gain from switching baskets at a given date, using the budget multiplier."""
        growth, _, _, _, _, _ = q
        a, b, n = self.intervals(t, growth)
        real, cash, _, _, _ = self.flows(t, q)
        # Prices for the five successive segments: expired, inherited protected,
        # newly expired, newly protected, competitive residual service.
        bounds = [np.zeros_like(t), a, np.ones_like(t), b, n, np.full_like(t,np.inf)]
        p = self.par.competitive_price
        prices = [p, 1., p, 1., 1.]
        gain = 0.
        for typ, current_price in enumerate([self.low_price, 1.]):
            multiplier = 1 / (real[typ]*current_price)
            cumulative = np.zeros_like(t)
            for lo, hi, price in zip(bounds[:-1], bounds[1:], prices):
                chosen = np.clip(1/(multiplier*price), lo, hi)
                cost = cumulative + price*(chosen-lo)
                candidate = np.log(np.maximum(chosen,1e-300)/real[typ]) - multiplier*(cost-cash[typ])
                gain = max(gain, np.max(candidate))
                cumulative = cumulative + price*(hi-lo)
        return gain

    def diagnostics(self, y):
        q = self.unpack(y)
        t = np.unique(np.r_[np.linspace(0,self.T+max(self.term,self.par.old_term),1501),
                            self.mesh, self.term, self.par.old_term, self.T+self.term])
        budget = self.budgets(q,dense=True)
        real, _, _, _, n = self.flows(t,q)
        inherited_edge, new_edge, _ = self.intervals(t,q[0])
        active_edge = np.where(t < self.par.old_term, inherited_edge,new_edge)
        band_margin = np.min((active_edge-real[0])/n)
        out = dict(collocation=max(abs(self.residual(y))), entry=max(abs(self.entry(t,q))),
                   resource=max(abs(self.resources(t,q))), low_budget=abs(budget[0]),
                   high_budget=abs(budget[1]), household_gap=self.consumer_gap(t,q),
                   skill=q[-1], initial_wealth=self.initial_wealth(q,dense=True),
                   initial_growth=q[0].rates[0], terminal_growth=q[0].rates[-1],
                   welfare=self.utility(y), band_margin=band_margin,
                   feasibility=bool((self.low_price == 1. or band_margin > 0.)
                     and np.min(real[1]/n)>1
                     and np.max(real[0]/n)<1 and np.max(q[0].rates)*self.cost<q[-1]))
        out['accepted'] = bool(out['feasibility'] and out['entry'] < 1e-4
            and out['resource'] < 1e-4 and max(out['low_budget'],out['high_budget']) < 1e-6
            and out['household_gap'] < 1e-8)
        return out


def mesh_for(term, level=1, horizon=160.):
    cutoff = min(40., horizon)
    early = np.linspace(0,cutoff,16*level+1)
    tail = np.linspace(cutoff,horizon,8*level+1)
    return np.unique(np.r_[early, tail, term, 20.])


def inactive_quantities(growth, skill, cost, par, historical_growth):
    """Independent constant-rate construction when all protected sales go to skilled buyers."""
    r = par.rho + growth
    heritage = par.rent * skill * (
        annuity(r, par.old_term) - np.exp(-historical_growth * par.old_term)
        * annuity(r - historical_growth, par.old_term))
    ql = (1 / par.a0 + par.rho * heritage) / par.competitive_price
    wage = par.premium(growth, skill)
    production_labor = 1-skill + wage * (skill-cost*growth)
    qh = 1 + (production_labor - par.a1*((1-skill)*ql+skill))/(par.a0*skill)
    return ql, qh


def inactive_derivative(par=Parameters()):
    """Compute local derivatives at the common no-reform allocation within its original price bands."""
    cost, base = anchor(par)
    g, l = base['growth'], base['skill']

    def outcomes(growth, skill):
        ql, qh = inactive_quantities(growth, skill, cost, par, g)
        schooling = skill - np.log(qh/ql)/(par.rho*par.schooling_cost)
        welfare = ((1 + (1-skill)*np.log(ql) + skill*np.log(qh))/par.rho
                   + growth/(par.rho**2) - par.schooling_cost*skill**2/2)
        return np.array([schooling,welfare])

    dg, dl = 1e-6*g, 1e-6*l
    eg, wg = (outcomes(g+dg,l)-outcomes(g-dg,l))/(2*dg)
    el, wl = (outcomes(g,l+dl)-outcomes(g,l-dl))/(2*dl)
    j = annuity(par.rho+g,par.old_term)
    jg = (annuity(par.rho+g+dg,par.old_term)-annuity(par.rho+g-dg,par.old_term))/(2*dg)
    a = par.rent*l*jg - cost*base['wage']*par.growth_elasticity/(par.a0*g)
    b = par.rent*j + cost*base['wage']*par.skill_elasticity/(par.a0*l)
    t = par.rent*l*np.exp(-(par.rho+g)*par.old_term)
    lg = -eg/el
    chi = -b*lg/a
    mf = -t/a
    me = mf/(1-chi)
    return dict(A=a,B=b,T=t,chi=chi,skill_growth=lg,
                growth_fixed=mf,growth_responsive=me,
                welfare_fixed=wg*mf,welfare_responsive=(wg+wl*lg)*me)
