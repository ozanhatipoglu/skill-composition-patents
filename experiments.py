"""Trace stationary equilibria and check sensitivity to wages, prices, schooling costs and equity ownership."""
from dataclasses import replace
import json

import numpy as np
from scipy.optimize import brentq, root

from derivatives import analytic, education_distribution, finite_difference, matched_shape
from model import Parameters, anchor, annuity, quantities, schooling, stationary
from prospective import decomposition, local_jacobian, solve
from transition import Reform, mesh_for

PAR = Parameters()
COST, REFERENCE = anchor(PAR)


def fixed_primitive_continuation():
    def point(g):
        def entry(eta):
            return stationary(g,schooling(g,eta,PAR),eta,COST,PAR)['entry']
        term=brentq(entry,8.,70.,xtol=1e-13)
        return stationary(g,schooling(g,term,PAR),term,COST,PAR)

    def margin(g):
        s=point(g)
        return s['low']-s['expired']

    kink=brentq(margin,.02,.022,xtol=5e-16)
    cut=point(kink)
    fold=brentq(lambda g:analytic(point(g),COST,PAR)['jacobian_det'],.05,.07,xtol=1e-13)
    fold_state=point(fold)
    dg=.00001
    curve=(point(fold+dg)['term']+point(fold-dg)['term']-2*fold_state['term'])/dg**2
    # At the smooth fold the reduced entry curvature is minus the duration
    # curvature times the (nonzero) reduced duration derivative.
    fd=analytic(fold_state,COST,PAR)
    fold_term_slope=fd['T']+fd['B']*fd['lambda_eta']
    states=[point(g) for g in np.unique(np.r_[np.linspace(.012,.104,370),
                       kink-1e-8,kink+1e-8,fold-1e-7,fold+1e-7])]
    rows=[dict(s,**analytic(s,COST,PAR)) for s in states]
    if not all(r['feasible'] for r in rows):
        raise RuntimeError('Continuation left maintained feasibility')
    event=dict(kink_growth=kink,kink_term=cut['term'],kink_low=cut['low'],
               fold_growth=fold,fold_term=fold_state['term'],fold_curve=curve,
               fold_reduced_eta=fold_term_slope)
    return rows,event,cut


def matched_experiments():
    g,l,eta=(REFERENCE[n] for n in ('growth','skill','term'))
    rows=[]
    def record(exercise,setpoint,par,cost=COST,shape=(1.,1.)):
        s=stationary(g,l,eta,cost,par)
        d=analytic(s,cost,par,shape)
        cutoff=d['D']/par.rho
        if abs(education_distribution(cutoff,par,shape)[0]-l)>1e-10 or abs(s['entry'])>1e-10:
            raise ValueError('Matched allocation does not solve entry and schooling')
        rows.append(dict(exercise=exercise,setpoint=setpoint,price=par.competitive_price,
                         a0=par.a0,kappa=cost,cutoff=cutoff,cost_max=par.schooling_cost,
                         beta_a=shape[0],beta_b=shape[1],**d))

    for a in [.35,.65,1.,1.6,3.]:
        record('Cost-density shape',a,PAR,shape=matched_shape(a,l))
    for field,label,values in [('growth_elasticity','Wage response to growth',[0.,.05,.1,.15,.25]),
                               ('skill_elasticity','Wage response to skill supply',[0.,.075,.15,.30,.45,.8,1.1])]:
        for value in values:
            params=replace(PAR,**{field:value})
            level=REFERENCE['wage']/params.premium(g,l)
            record(label,value,replace(params,wage_level=params.wage_level*level))
    # Preserve g, skill, wages, term. Reset cost scale and research cost to
    # recover the same g and skill when spending or production changes.
    for p in [.65,.70,.75,.775,.80,.85]:
        params=replace(PAR,a1=PAR.a0*p)
        s=stationary(g,l,eta,COST,params)
        params=replace(params,schooling_cost=np.log(s['high']/s['low'])/(params.rho*l))
        record('Technology and price wedge',p,params,s['value']*params.a0/s['wage'])
    for a0 in [1.92,1.97,2.,2.04,2.09]:
        params=replace(PAR,a0=a0,a1=a0*PAR.competitive_price)
        s=stationary(g,l,eta,COST,params)
        params=replace(params,schooling_cost=np.log(s['high']/s['low'])/(params.rho*l))
        record('Wage numeraire and equity share',a0,params,s['value']*a0/s['wage'])
    return rows


def asset_resume(spread, term, freeze=None):
    """Two equal asset groups with multipliers 1±spread; schooling costs are independent."""
    weights=np.array([1-spread,1+spread])
    def trial(x):
        g,l,b=np.exp(x)
        p=PAR
        w=p.premium(g,l)
        d=np.exp(-g*term)
        lo=quantities(1/p.a0+b*weights,d,p)
        hi=quantities(w/p.a0+b*weights,d,p)
        skill=np.clip(np.log(hi/lo)/(p.rho*p.schooling_cost),0,1) if freeze is None else freeze
        rate=p.rho+g
        tau=np.maximum(-np.log(lo)/g,0.)
        length=np.maximum(term-tau,0.)
        low_patent=np.exp(-rate*tau)*annuity(rate,length)
        value=p.rent*np.mean(skill*annuity(rate,term)+(1-skill)*low_patent)
        gross=p.rent*np.mean(skill*(1-d)+(1-skill)*np.maximum(lo-d,0.))
        production=np.mean(p.a1*((1-skill)*lo+skill)+p.a0*skill*(hi-1))
        resource=production-(1-l+w*(l-COST*g))
        residual=np.array([value-COST*w/p.a0,l-np.mean(skill),b-gross+g*value])
        return residual,dict(growth=g,skill=l,skill_low=skill[0],skill_high=skill[1],
                net=b,low_margins=lo-d,high=hi,low=lo,resource=resource)
    guess=np.log([REFERENCE[k] for k in ('growth','skill','net')])
    fit=root(lambda x:trial(x)[0],guess,tol=1e-11)
    res,out=trial(fit.x)
    if max(abs(res))>1e-9 or abs(out['resource'])>1e-8 or min(out['high'])<=1 or max(out['low'])>=1:
        raise RuntimeError('Unequal initial share experiment reached an invalid root')
    return out


def unequal_shares():
    data=[]
    for spread in (0.,.25,.5,.9):
        y=asset_resume(spread,20.)
        ell=np.array([y['skill_low'],y['skill_high']])
        der=[]
        for frozen in (ell,None):
            lo=asset_resume(spread,19.999,frozen)
            hi=asset_resume(spread,20.001,frozen)
            der.append((hi['growth']-lo['growth'])/.002)
        data.append(dict(spread=spread,growth=y['growth'],skill=y['skill'],
                    poor=y['skill_low'],rich=y['skill_high'],ratio=der[1]/der[0],
                    fixed=der[0],responsive=der[1],adoption_margin=max(y['low_margins'])))
    return data


def welfare_perturbations():
    data=[]
    base=solve(20.,True)
    policy=solve(20.3,True)
    for rho in [.025,.04,.06]:
        data.append(dict(experiment='Same paths, welfare discount only',parameter=rho,
                         term=20.3,valid=True,kappa=COST,
                         rho=rho,**decomposition(base,policy,rho)))
    for field,label,values in [
            ('rho','Re-equilibrated discount rate',[.025,.04,.06]),
            ('growth_elasticity','Re-equilibrated skill bias',[.05,.10,.15]),
            ('skill_elasticity','Re-equilibrated skill supply',[.05,.15,.30]),
            ('schooling_cost','Re-equilibrated education cost',[35.,42.,55.]),
            ('a1','Re-equilibrated technology and price',[1.45,1.55,1.65])]:
        for param in values:
            par=replace(PAR,**{field:param})
            ref,out=solve(20.,True,par),solve(20.1,True,par)
            valid=ref['valid'] and out['valid']
            parts=decomposition(ref,out,par.rho) if valid else {
                n:np.nan for n in ['low','high','composition','education','growth','total','ce','growth_share']}
            data.append(dict(experiment=label,parameter=param,term=20.1,valid=valid,
                        kappa=ref['kappa'],rho=par.rho,**parts))
    return data


def benchmark_reference():
    """Match four U.S. benchmarks without using external estimates for the model elasticities."""
    g,l,w,research=.020,.445,1543/930,.010625
    k=research/g
    a0=1.75
    p=replace(PAR,a0=a0,wage_level=w*(l/PAR.reference_skill)**PAR.skill_elasticity)

    def allocated(price):
        return stationary(g,l,20.,k,replace(p,a1=a0*price))

    price=brentq(lambda p0:allocated(p0)['entry'],.75,.99,xtol=1e-13)
    state=allocated(price)
    alt=replace(p,a1=a0*price,schooling_cost=np.log(state['high']/state['low'])/(p.rho*l))
    cost,state=anchor(alt)
    stationary_feedback=analytic(state,cost,alt)
    prospective_feedback=local_jacobian(alt)
    base,change=solve(20.,True,alt),solve(20.1,True,alt)
    if not state['feasible'] or not base['valid'] or not change['valid']:
        raise ValueError('Targeted reference leaves the model regime')
    return dict(growth=g,skill=l,wage=w,research=research,price=price,a0=a0,kappa=cost,
                schooling_cost=alt.schooling_cost,adoption_delay=state['adoption_delay'],
                wealth_share=stationary_feedback['wealth_share'],
                stat_amplification=stationary_feedback['response_ratio']-1,
                prosp_amplification=prospective_feedback['endogenous']/prospective_feedback['fixed']-1,
                prospective_ce=decomposition(base,change,alt.rho)['ce'],
                initial_high_slack=base['band_high'],
                condition_scaled=stationary_feedback['condition_scaled'])
