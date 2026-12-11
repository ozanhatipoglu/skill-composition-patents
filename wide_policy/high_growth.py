"""Backward construction of a high-growth transition for prospective extensions.

After crossing the legacy price boundary, both household types have the unit
marginal price and the economy grows at constant rates. Before crossing, the
old frontier of expired goods and the forward-looking entry equation determine
the short adjustment. Household financial wealth can diverge after date zero.
"""
import numpy as np
from scipy.optimize import brentq, root
from scipy.integrate import solve_ivp, quad
from functools import lru_cache

from diffusion import Parameters, anchor, annuity


class HighBranch:
    def __init__(self, term, responsive, par=Parameters(), fixed_skill=None):
        self.term=term
        self.par=par
        self.responsive=responsive
        self.cost,self.base=anchor(par)
        self.hist=self.base['growth']
        self.fixed_skill=self.base['skill'] if fixed_skill is None else fixed_skill
        self.rho=par.rho

    def construct(self,G,skill,rtol=2e-9):
        if not 0 < G < .26 or not 0 < skill < 1:
            raise ValueError('Tail proposal outside the feasible search domain')
        p=self.par
        k=self.cost
        eta=self.term
        hist=self.hist
        r=self.rho+G
        unit_cost=k*p.premium(G,skill)/p.a0
        protected_discount=np.exp(-r*eta)
        arrival=protected_discount+r*(unit_cost-p.rent*skill*annuity(r,eta))/(
            p.rent*(1-skill))
        if not protected_discount < arrival < 1:
            raise ValueError('Tail does not have interior protected adoption')
        low=arrival**(G/r)
        high=1+(1-skill+p.premium(G,skill)*(skill-k*G)
                 -p.a1*((1-skill)*low+skill))/(p.a0*skill)
        if not 0<low<1<high or low>=np.exp(-hist*p.old_term):
            raise ValueError('Tail does not start at the intended legacy crossing')
        log_low=np.log(low)
        low_coef=p.a1*(1-skill)
        high_coef=p.a0*skill*high
        turn=skill*p.growth_elasticity/(k*(1+p.growth_elasticity))

        def state(s,n,discount):
            border=low*np.exp(hist*s-n)
            remaining=s+eta
            adoption=np.clip((n-log_low)/G,0.,max(remaining,0.))
            future=p.rent*(skill*annuity(r,remaining)+(1-skill)
                                  *np.exp(-r*adoption)*annuity(r,remaining-adoption))
            projected=p.rent*skill*discount+future

            def periods(g):
                wage=p.premium(g,skill)
                income=1-skill+wage*(skill-k*g)+(p.a0-p.a1)*skill
                discount_band=income/(low_coef*low/p.competitive_price+high_coef)
                protected_band=income/(low_coef*low+high_coef)
                at_border=(income-low_coef*border)/high_coef
                real_factor=np.clip(at_border,discount_band,protected_band)
                log_discount=self.rho*s+n+np.log(real_factor)
                return (k*wage/p.a0-np.exp(log_discount)*projected,
                        real_factor,log_discount)

            floor=max(turn,hist+1e-7)
            cap=min(skill/k*.999,.23)
            f_floor=periods(floor)[0]
            if f_floor>0:
                # Continue a short distance beyond the turning point before
                # rejecting this tail. The admissible root remains continuous.
                floor=min(floor*.74,G*.9)
            g=brentq(lambda candidate:periods(candidate)[0],floor,cap,xtol=1e-13)
            _,factor,log_discount=periods(g)
            ql=max(low*factor,min(border,low*factor/p.competitive_price))
            qh=high*factor
            return g,ql,qh,log_discount,border

        def equation(s,y):
            g,_,_,discount,_=state(s,*y)
            return [g,-np.exp(-discount)]

        def inherited_match(s,y):
            return log_low-y[0]+hist*s+hist*p.old_term

        inherited_match.terminal=True
        path=solve_ivp(equation,[0.,-min(12.,eta*.5)],[0.,0.],
                      events=inherited_match,dense_output=True,
                      rtol=rtol,atol=rtol*.05,max_step=.18)
        if not len(path.t_events[0]):
            raise ValueError('Path did not reach the inherited frontier')
        tb=-path.t[-1]
        nb=-path.y[0,-1]
        fit0=state(-tb,*path.y[:,-1])
        if fit0[1]>=1 or fit0[2]<=1:
            raise ValueError('Initial household rankings lie outside the construction')

        @lru_cache(maxsize=4096)
        def at(t):
            s=t-tb
            if s>=0:
                return G,low,high,r*s,np.exp(-G*eta),nb+G*s
            n,discount=path.sol(s)
            return (*state(s,n,discount),nb+n)

        initial_disc=fit0[3]

        def flows(t):
            g,ql,qh,log_d,border,log_n=at(t)
            low_cash=ql-p.rent*min(ql,border)
            high_cash=qh-p.rent*border
            wage=p.premium(g,skill)
            budget_difference=high_cash-low_cash-(wage-1)/p.a0
            return (budget_difference*np.exp(log_n-log_d+initial_disc),
                    np.log(qh/ql), (1-skill)*np.log(ql)+skill*np.log(qh)+log_n)

        budget_gap=quad(lambda t:flows(t)[0],0.,tb,epsabs=1e-10)[0]
        diff=high-low-(p.premium(G,skill)-1)/p.a0
        budget_gap+=diff*np.exp(nb+initial_disc)/self.rho
        premium=quad(lambda t:np.exp(-self.rho*t)*flows(t)[1],0.,tb,epsabs=1e-10)[0]
        premium+=np.exp(-self.rho*tb)*np.log(high/low)/self.rho
        utility=quad(lambda t:np.exp(-self.rho*t)*flows(t)[2],0.,tb,epsabs=1e-9)[0]
        utility+=np.exp(-self.rho*tb)*(((1-skill)*np.log(low)+skill*np.log(high)+nb)/self.rho
                                    +G/self.rho**2)
        welfare=1/self.rho+utility-p.schooling_cost*skill**2/2
        # Check that only skilled consumers are able to buy new goods through the
        # early phase and that both types face the intended bands at its end.
        chronology=np.linspace(0.,tb,101)
        checks=np.array([at(t) for t in chronology[:-1]])
        protected_introduction=max(checks[:,1])<1 and min(checks[:,2])>1
        tail_band=True
        # In the tail, for t<old expiry the legacy border relative to N falls
        # because G>hist. Between old and new expiry it falls at growth G.
        # Once new patents expire, the border is N(t-eta)/N(t).
        # Before t_b+eta, delayed N(t-eta) follows the computed early path.
        for t in np.unique(np.r_[np.linspace(tb,tb+eta,501),p.old_term,eta]):
            if t<tb:
                continue
            log_n=at(t)[-1]
            if t>=eta:
                edge=np.exp(at(t-eta)[-1]-log_n)
            elif t>=p.old_term:
                edge=np.exp(-log_n)
            else:
                edge=np.exp(hist*(t-p.old_term)-log_n)
            tail_band &= edge<=low+3e-10
        early_band=float(np.min(checks[:,4]-checks[:,1]))
        return dict(term=eta,skill=skill,initial_growth=fit0[0],terminal_growth=G,
                    budget_gap=budget_gap,education_gap=skill-premium/p.schooling_cost,
                    welfare=welfare,switch_year=tb,early_band=early_band,
                    tail_low=low,tail_high=high,
                    feasible=bool(tail_band and protected_introduction
                                  and early_band>=-1e-8 and np.max(checks[:,0])*k<skill),
                    callable=at,initial_discount=initial_disc)

    def solve(self,seed=None,rtol=2e-9):
        if seed is None:
            seed=[.09,.35] if self.responsive else [.09]
        def residual(x):
            skill=x[1] if self.responsive else self.fixed_skill
            result=self.construct(x[0],skill,rtol)
            budget=result['budget_gap']
            return [budget,result['education_gap']] if self.responsive else [budget]
        sol=root(residual,seed,tol=2e-9)
        if max(abs(np.asarray(residual(sol.x))))>1e-7:
            raise ValueError('Budgets or schooling failed')
        return self.construct(sol.x[0],sol.x[1] if self.responsive else self.fixed_skill,rtol)


def verify(branch, trial):
    """Reintegrate lifecycle cash flows and both budgets at the actual vintage prices."""
    p = branch.par
    eta = branch.term
    skill = trial['skill']
    cut = trial['switch_year']
    g_tail = trial['terminal_growth']
    at = trial['callable']
    disc0 = trial['initial_discount']
    shares = np.array([1-skill,skill])

    @lru_cache(maxsize=4096)
    def detail(t):
        g,low,high,log_interest,_,log_frontier=at(t)
        n=np.exp(log_frontier)
        q=n*np.array([low,high])
        old=np.exp(branch.hist*min(t-p.old_term,0.))
        new=np.exp(at(max(t-eta,0.))[-1])
        prices=[p.competitive_price,1.,p.competitive_price,1.,1.]
        bounds=[0.,old,1.,new,n,np.inf]
        coverage=np.maximum(np.minimum(q,1.)-old,0.)+np.maximum(np.minimum(q,n)-new,0.)
        cash=q-p.rent*(np.minimum(q,n)-coverage)
        wage=p.premium(g,skill)
        return (g,n,q,cash,wage,log_interest-disc0,prices,bounds)

    def wealth_flow(t):
        _,_,q,_,_,discount,_,bounds=detail(t)
        old_units=np.maximum(np.minimum(q,1.)-bounds[1],0.)
        return p.rent*np.exp(-discount)*(shares@old_units)

    old_breaks=[cut] if cut<p.old_term else []
    wealth=quad(wealth_flow,0.,p.old_term,points=old_breaks,epsabs=3e-9)[0]
    after=cut+max(p.old_term,eta)
    marks=sorted({t for t in (cut, p.old_term, eta, cut+eta) if 0<t<after})

    def pv_budget(t,typ):
        _,n,_,cash,wage,disc,_,_=detail(t)
        return (cash[typ]-n*(1. if typ==0 else wage)/p.a0)*np.exp(-disc)

    budgets=[quad(pv_budget,0.,after,args=(i,),points=marks,epsabs=3e-9)[0]
              +pv_budget(after,i)/p.rho-wealth for i in (0,1)]

    def direct_value(t,j):
        endpoint=t+eta
        return_at_t=detail(t)[5]
        end_quantities=detail(endpoint)[2]
        initial_quantities=detail(t)[2]
        value=0.
        for typ,weight in enumerate(shares):
            if initial_quantities[typ]>=j:
                start=t
            elif end_quantities[typ]<j:
                continue
            else:
                start=brentq(lambda s:detail(s)[2][typ]-j,t,endpoint,xtol=5e-13)
            points=[cut] if start<cut<endpoint else []
            value+=weight*quad(lambda s:np.exp(return_at_t-detail(s)[5]),
                                start,endpoint,points=points,epsabs=2e-9)[0]
        return p.rent*value

    entry=0.
    resources=0.
    consumer_gap=0.
    times=sorted(set(np.r_[np.linspace(0.,cut,25),np.linspace(cut,after+2.,120),
                    np.maximum(0.,np.asarray([cut,p.old_term,eta,after])-1e-7),
                    np.asarray([cut,p.old_term,eta,after])+1e-7]))
    min_growth=np.inf
    min_premium=np.inf
    max_rd=0.
    prior_quantity=np.zeros(2)
    paths_monotone=True
    for t in times:
        g,n,q,cash,wage,_,prices,bounds=detail(t)
        efficacy=(p.a1*np.minimum(q,n)+p.a0*np.maximum(q-n,0.))@shares/n
        resources=max(resources,abs(efficacy-(1-skill+wage*(skill-branch.cost*g))))
        min_growth=min(min_growth,g)
        min_premium=min(min_premium,wage)
        max_rd=max(max_rd,g*branch.cost)
        paths_monotone &= bool(np.all(q>=prior_quantity-1e-7))
        prior_quantity=q
        # Higher frontier consumption stays at the unit marginal price.
        # Its multiplier gives the common growth factor in both willingness scales.
        willingness=q[1]*np.array([trial['tail_low']/trial['tail_high'],1.])
        accumulated=0.
        for lo,hi,price in zip(bounds[:-1],bounds[1:],prices):
            if hi<=lo:
                continue
            best=np.clip(willingness/price,lo,hi)
            outlay=accumulated+price*(best-lo)
            gain=np.log(np.maximum(best,1e-300)/q)-(outlay-cash)/willingness
            consumer_gap=max(consumer_gap,max(gain))
            accumulated+=price*(hi-lo)

    for t in np.r_[np.linspace(0.,cut,16),np.linspace(cut,after+2.,10)]:
        _,n,_,_,wage,_,_,_=detail(t)
        entry=max(entry,abs(direct_value(t,n)-branch.cost*wage/p.a0))
    checks=dict(entry=entry, resource=resources, low_budget=abs(budgets[0]),
                high_budget=abs(budgets[1]), household_gap=consumer_gap,
                initial_wealth=wealth, min_growth=min_growth, min_premium=min_premium,
                max_research=max_rd, monotone_quantities=paths_monotone)
    checks['accepted']=bool(trial['feasible'] and paths_monotone and min_growth>0
        and min_premium>1 and max_rd<skill and entry<1e-4 and resources<1e-4
        and max(abs(budgets[0]),abs(budgets[1]))<1e-6 and consumer_gap<1e-8
        and (not branch.responsive or abs(trial['education_gap'])<1e-6))
    return checks
