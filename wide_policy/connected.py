"""Solve for the early-market branch at constant growth and locate its endpoints."""
from scipy.optimize import brentq, root
import numpy as np

from diffusion import Parameters, anchor, annuity
from transition import inactive_quantities, Reform, mesh_for


class ConnectedBranch:
    def __init__(self, par=Parameters()):
        self.par = par
        self.cost,self.base = anchor(par)
        self.g0 = self.base['growth']

    def skill_entry(self,g,term):
        p=self.par
        scaled_wage=p.wage_level*p.reference_skill**p.skill_elasticity
        scaled_wage*=(g/p.reference_growth)**p.growth_elasticity
        value=p.rent*annuity(p.rho+g,term)
        return (self.cost*scaled_wage/(p.a0*value))**(1/(1+p.skill_elasticity))

    def schooling_error(self,g,term):
        skill=self.skill_entry(g,term)
        q,h=inactive_quantities(g,skill,self.cost,self.par,self.g0)
        return skill-np.log(max(h,1e-10)/q)/(self.par.rho*self.par.schooling_cost)

    def fold(self):
        def equations(point):
            g,term=point
            step=1e-5*g
            slope=(self.schooling_error(g+step,term)-self.schooling_error(g-step,term))/(2*step)
            return self.schooling_error(g,term),g*slope
        candidate=root(equations,[.0045,16.5],tol=1e-11)
        if not candidate.success and max(abs(np.array(equations(candidate.x))))>1e-8:
            raise RuntimeError('Could not find the responsive-schooling branch fold')
        g,term=candidate.x
        step=1e-4*g
        curvature=(self.schooling_error(g+step,term)-2*self.schooling_error(g,term)
                    +self.schooling_error(g-step,term))/step**2
        policy_slope=(self.schooling_error(g,term+1e-4)-
                      self.schooling_error(g,term-1e-4))/.0002
        return dict(term=term,growth=g,curvature=curvature,policy_slope=policy_slope)

    def allocation(self,term,responsive):
        fixed=self.base['skill']
        if responsive:
            fold=self.fold()
            if term < fold['term']-1e-10:
                return None
            # At these terms the highest solution of the early-market schooling
            # equation is the one connected to the no-reform solution.
            g=brentq(lambda growth:self.schooling_error(growth,term),
                     fold['growth'],.075,xtol=5e-15)
            skill=self.skill_entry(g,term)
        else:
            g=brentq(lambda growth:self.skill_entry(growth,term)-fixed,1e-6,.075,xtol=5e-15)
            skill=fixed
        q,h=inactive_quantities(g,skill,self.cost,self.par,self.g0)
        return g,skill,q,h

    def affordability_edge(self):
        return brentq(lambda t:self.allocation(t,False)[3]-1,11.,12.,xtol=1e-12)

    def adoption_edge(self,responsive):
        def margin(term):
            g,_,q,_=self.allocation(term,responsive)
            return np.exp(-g*term)-q
        return brentq(margin,20.3,20.5,xtol=1e-12)

    def evaluate(self,term,responsive):
        alloc=self.allocation(term,responsive)
        if alloc is None:
            return None,'below responsive-schooling fold'
        g,skill,q,h=alloc
        price_margin=min(np.exp(-self.g0*self.par.old_term),
                         np.exp(-g*max(term,self.par.old_term)))-q
        if price_margin<=0:
            return None,'low-skill protected price boundary'
        if h<=1:
            return None,'skilled consumers do not buy at launch'
        r=Reform(term,mesh_for(term),responsive,self.par)
        vector=np.r_[np.full(2*r.size,g),np.log([q,h/q]),[skill] if responsive else []]
        diagnostics=r.diagnostics(vector)
        checks={**diagnostics,'wage_premium':self.par.premium(g,skill),'frontier_margin':h-1}
        if not diagnostics['accepted']:
            return None,'transition failed a verification gate'
        return (r,vector,checks),'verified'


if __name__=='__main__':
    branch=ConnectedBranch()
    print('Fold:',branch.fold())
    print('Affordability:',branch.affordability_edge())
    for responsive in (False,True):
        print('Adoption edge:',responsive,branch.adoption_edge(responsive))
        for term in [10.,11.,12.,13.,14.,15.,16.,16.5,17.,18.,19.,20.,20.3,21.,25.,30.]:
            item,status=branch.evaluate(term,responsive)
            print(term,responsive,status,(item[2]['terminal_growth'],item[2]['welfare']) if item else '')
