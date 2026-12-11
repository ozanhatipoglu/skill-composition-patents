"""Differentiate the stationary equilibrium after imposing the equity budget."""
import numpy as np
from scipy.special import betainc, betaln
from scipy.optimize import brentq

from model import annuity, stationary


def education_distribution(cutoff, par, shape=(1., 1.)):
    """Return the cumulative probability and density for the scaled beta cost distribution."""
    a, b = shape
    u = cutoff / par.schooling_cost
    if not 0 < u < 1:
        return (float(u >= 1), 0.)
    density = np.exp((a-1)*np.log(u)+(b-1)*np.log1p(-u)-betaln(a,b))/par.schooling_cost
    return betainc(a,b,u), density


def matched_shape(a, skill):
    b = brentq(lambda shape: betainc(a,shape,skill)-skill,.01,100.)
    return a,b


def cost_moment(rate, start, end):
    """Integrate age times the discount factor over the stated interval."""
    def primitive(age):
        return np.exp(-rate*age)*(1+rate*age)
    return (primitive(start)-primitive(end))/(rate**2)


def analytic(state, cost, par, shape=(1.,1.), side=None):
    g,l,eta,w,x,h,d,wealth=(state[n] for n in
        ('growth','skill','term','wage','low','high','expired','net'))
    tau=-np.log(x)/g
    r=par.rho+g
    price,pi=par.competitive_price,par.rent
    active=x>d if side is None else side
    delta=(w-1)/par.a0
    dg,dl,dt=-eta*d,0.,-g*d
    wg,wl=w*par.growth_elasticity/g,-w*par.skill_elasticity/l
    j=annuity(r,eta)
    k=np.exp(-r*tau)*annuity(r,eta-tau) if active else 0.
    jg=-cost_moment(r,0.,eta)
    J_eta=np.exp(-r*eta)
    if active:
        fixed_vg=pi*(l*jg+(1-l)*(-cost_moment(r,tau,eta)+np.exp(-r*tau)*tau/g))
        vx=pi*(1-l)*x**(par.rho/g)/g
        H=1-pi*(1-l)+g*vx
        xg=(-state['value']-g*fixed_vg)/H
        xl=pi*(1-x-g*(j-k))/H
        xt=-g*pi*J_eta/H
        bg,bl,bt=xg-pi*dg,xl,xt-pi*dt
        hg,hl,ht=xg+wg/par.a0,xl+wl/par.a0,xt
        G=delta
        gap_derivatives=np.array([wg/par.a0,wl/par.a0,0.])
        vg=fixed_vg+vx*xg
        T=pi*J_eta+vx*xt
    else:
        vx=0.
        H=1.
        bg=pi*l*(-dg-j-g*jg)
        bl=pi*(1-d-g*j)
        bt=pi*l*g*d*(1-np.exp(-par.rho*eta))
        xg,xl,xt=np.array([bg,bl,bt])/price
        hg,hl,ht=bg+wg/par.a0+pi*dg,bl+wl/par.a0,bt+pi*dt
        G=delta+pi*d
        gap_derivatives=np.array([wg/par.a0+pi*dg,wl/par.a0,pi*dt])
        vg=pi*l*jg
        T=pi*l*J_eta
    D=np.log(h/x)
    Dz=np.array([hg,hl,ht])/h-np.array([xg,xl,xt])/x
    _,cost_density=education_distribution(D/par.rho,par,shape)
    he=cost_density/par.rho
    Eg,El,Et=np.array([0.,1.,0.])-he*Dz
    Z=he/El
    lg,le=Z*Dz[[0,2]]
    market=pi*(j-k)
    feedback=vx*xl
    wage=-cost*wl/par.a0
    B=market+feedback+wage
    A=vg-cost*wg/par.a0
    J=np.array([[A,B],[Eg,El]])
    # Scale each column by its reference level, then divide each row by its Euclidean norm.
    # The resulting condition number is invariant to the units of growth and of the residuals.
    scaled=J@np.diag([g,l])
    scaled/=np.linalg.norm(scaled,axis=1)[:,None]
    total_slope=A+B*lg
    return dict(A=A,B=B,T=T,E_gamma=Eg,E_lambda=El,E_eta=Et,
        x_gamma=xg,x_lambda=xl,x_eta=xt,h_gamma=hg,h_lambda=hl,h_eta=ht,
        b_gamma=bg,b_lambda=bl,b_eta=bt,D=D,D_gamma=Dz[0],D_lambda=Dz[1],D_eta=Dz[2],
        lambda_gamma=lg,lambda_eta=le,chi=-B*lg/A,psi=-B*le/T,
        fixed=-T/A,endogenous=-(T+B*le)/total_slope,response_ratio=(T+B*le)*A/(T*total_slope),
        jacobian_det=np.linalg.det(J),condition_scaled=np.linalg.cond(scaled),
        early_value_share=l*j/(l*j+(1-l)*k),wealth_share=wealth/(1/par.a0+wealth),
        adoption_gap=eta-tau,adoption_margin=x-d,density=cost_density,Z=Z,H=H,
        B_early=market,B_wealth=feedback,B_wage=wage,skill_bias=par.growth_elasticity,
        skill_supply=par.skill_elasticity,coverage_gamma=gap_derivatives[0]/h,
        coverage_eta=gap_derivatives[2]/h,purchasing_gamma=-G*xg/(h*x),
        purchasing_eta=-G*xt/(h*x),
        active=active,strict_slack=min(x,1-x,h-1,l-cost*g,l,1-l,w-1),
        schooling_slack=min(D/par.rho,par.schooling_cost-D/par.rho))


def finite_difference(state, cost, par, scale):
    point=np.array([state[n] for n in ('growth','skill','term')])
    columns=[]
    for i,axis in enumerate(np.eye(3)):
        step=axis*point[i]*scale
        a,b=(stationary(*args,cost,par) for args in (point-step,point+step))
        if (a['low']>a['expired'])!=(b['low']>b['expired']):
            raise ValueError('Stencil crosses the kink')
        def values(s):
            return np.array([s['entry'],s['schooling'],s['low'],s['high'],s['net'],
                             np.log(s['high']/s['low'])])
        columns.append((values(b)-values(a))/(2*step[i]))
    return np.array(columns).T
