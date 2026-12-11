"""Solve the constant-growth reform independently, keeping the original expiry dates of past grants."""
import numpy as np
from scipy.optimize import brentq, root

from model import Parameters, anchor, annuity


def quantities(g, skill, cost, par, baseline_growth):
    r=par.rho+g
    old=par.old_term
    inherited=par.rent*skill*(annuity(r,old) -
                    np.exp(-baseline_growth*old)*annuity(r-baseline_growth,old))
    q=(1/par.a0+par.rho*inherited)/par.competitive_price
    w=par.premium(g,skill)
    h=1+(1-skill+w*(skill-cost*g)-par.a1*((1-skill)*q+skill))/(par.a0*skill)
    return q,h,inherited


def budget_high(g, skill, term, par, inherited):
    """Compute the skilled household’s consumption from its present-value budget."""
    return (par.premium(g, skill) / par.a0 + par.rho * inherited + par.rent
            - par.rho * inherited / skill - par.rent * g * annuity(par.rho + g, term))


def equations(g, skill, term, cost, par, baseline_growth, *, household_budget=False):
    q,h,inherited=quantities(g,skill,cost,par,baseline_growth)
    if household_budget:
        h = budget_high(g, skill, term, par, inherited)
    entry=par.rent*skill*annuity(par.rho+g,term)-cost*par.premium(g,skill)/par.a0
    schooling=skill-np.log(max(h,1e-12)/q)/(par.rho*par.schooling_cost)
    return np.array([entry,schooling])


def solve(term, responsive, par=Parameters(), *, household_budget=False):
    cost,base=anchor(par)
    g0,skill0=base['growth'],base['skill']
    if responsive:
        def fun(point):
            g,skill=np.exp(point)
            return equations(g,skill,term,cost,par,g0,household_budget=household_budget)
        result=root(fun,np.log([g0,skill0]),tol=1e-11)
        if np.max(abs(fun(result.x)))>1e-8:
            raise ValueError('Local algebraic solution could not be identified')
        g,skill=np.exp(result.x)
    else:
        g=brentq(lambda rate:equations(rate,skill0,term,cost,par,g0)[0],
                 g0*.30,g0*3,xtol=5e-15)
        skill=skill0
    q,h,A0=quantities(g,skill,cost,par,g0)
    if household_budget:
        h = budget_high(g, skill, term, par, A0)
    r=par.rho+g
    w=par.premium(g,skill)
    slack_low=min(np.exp(-g0*par.old_term),
                  np.exp(-g*max(term,par.old_term)))-q
    slack_high=h-1
    education_slack=min(np.log(h/q)/par.rho,par.schooling_cost-np.log(h/q)/par.rho)
    private_cost=par.schooling_cost*skill**2/2
    welfare=(1+(1-skill)*np.log(q)+skill*np.log(h))/par.rho+g/par.rho**2-private_cost
    # PV of new protected units follows by integrating over issuance dates
    # first. The old protected units are already valued in inherited equity.
    pv_protected=A0/(par.rent*skill)+g*annuity(r,term)/par.rho
    low_budget=(par.competitive_price*q-1/par.a0)/par.rho-A0
    high_budget=(h-par.rent-w/par.a0)/par.rho+par.rent*pv_protected-A0
    entry,school=equations(g,skill,term,cost,par,g0)

    # Full pointwise segment check, with exact break dates included. For the
    # short interval with old and new rights of different terms, the price
    # schedule need not be convex in quantity.
    t=np.unique(np.r_[np.linspace(0.,max(term,par.old_term)+1,501),
                      term,par.old_term])
    old_edge=np.exp(g0*np.minimum(t-par.old_term,0.))
    new_edge=np.exp(g*np.maximum(t-term,0.))
    n=np.exp(g*t)
    bundles=np.array([q,h])[:,None]*n
    protected=np.maximum(np.minimum(bundles,1.)-old_edge,0.)+np.maximum(
        np.minimum(bundles,n)-new_edge,0.)
    outlays=bundles-par.rent*(np.minimum(bundles,n)-protected)
    willingness=np.array([par.competitive_price,1.])[:,None]*bundles
    edges=[np.zeros_like(n),old_edge,np.ones_like(n),new_edge,n,np.full_like(n,np.inf)]
    spent=np.zeros_like(n)
    gap=0.
    for a,b,price in zip(edges[:-1],edges[1:],
                         [par.competitive_price,1.,par.competitive_price,1.,1.]):
        choice=np.clip(willingness/price,a,b)
        gain=np.log(np.maximum(choice,1e-300)/bundles)-(spent+price*(choice-a)-outlays)/willingness
        gap=max(gap,np.max(gain))
        spent=spent+price*(b-a)

    production=par.a1*((1-skill)*q+skill)+par.a0*skill*(h-1)
    labor_residual=production-(1-skill+w*(skill-cost*g))
    valid=bool(min(slack_low,slack_high,education_slack,w-1,skill-cost*g,q,
                   1-skill)>0 and max(abs(low_budget),abs(high_budget),gap,
                     abs(entry),abs(labor_residual),abs(school) if responsive else 0.)<1e-8)
    return dict(term=term,responsive=responsive,growth=g,skill=skill,low=q,high=h,
                inherited=A0,welfare=welfare,private_cost=private_cost,
                band_low=slack_low,band_high=slack_high,education_slack=education_slack,
                labor_slack=skill-cost*g,low_budget=low_budget,high_budget=high_budget,
                household_gap=gap,entry=entry,schooling_error=school if responsive else 0.,
                resource=labor_residual,tvc_factor_200=np.exp(-200*par.rho),
                valid=valid,kappa=cost)


def multipliers(matrix):
    A,B,T=matrix[0]
    Eg,El,Et=matrix[1]
    lg,le=-Eg/El,-Et/El
    chi=-B*lg/A
    psi=-B*le/T
    return dict(A=A,B=B,T=T,E_gamma=Eg,E_lambda=El,E_eta=Et,
                determinant=np.linalg.det(matrix[:,:2]),chi=chi,psi=psi,
                lambda_gamma=lg,lambda_eta=le,fixed=-T/A,
                endogenous=-(T+B*le)/(A+B*lg))


def local_jacobian(par=Parameters(), *, household_budget=True):
    cost,base=anchor(par)
    g,l,e=(base[k] for k in ('growth','skill','term'))
    values=np.array([g,l,e])
    columns=[]
    for i,step in enumerate(values*1e-6):
        displacement=np.eye(3)[i]*step
        plus=equations(*(values+displacement),cost,par,g,household_budget=household_budget)
        minus=equations(*(values-displacement),cost,par,g,household_budget=household_budget)
        columns.append((plus-minus)/(2*step))
    return multipliers(np.array(columns).T)


def decomposition(reference,policy,rho):
    lam0,lam=reference['skill'],policy['skill']
    low=(1-lam0)*np.log(policy['low']/reference['low'])
    high=lam0*np.log(policy['high']/reference['high'])
    composition=(lam-lam0)*np.log(policy['high']/policy['low'])
    education=-rho*(policy['private_cost']-reference['private_cost'])
    growth=(policy['growth']-reference['growth'])/rho
    total=low+high+composition+education+growth
    return dict(low=low,high=high,composition=composition,education=education,
                growth=growth,total=total,ce=100*np.expm1(total),
                growth_share=growth/total if abs(total)>1e-13 else np.nan)
