"""Trace and verify reform paths across the 10–30-year patent-term grid."""
import csv
import json
from pathlib import Path

import numpy as np

from connected import ConnectedBranch
from diffusion import stationary_roots
from high_growth import HighBranch, verify

OUTPUT = Path(__file__).resolve().parent / 'output'
GRID = np.arange(10.,30.001,.25)
FIELDS = ['branch','schooling','term','status','welfare','consumption_equivalent_pct',
          'annual_growth_pct','skill_pct','initial_growth_pct','research_workforce_pct',
          'switch_year','entry','resource','low_budget','high_budget',
          'household_gap','education_gap','initial_wealth']


def csv_file(file, rows, fields=None):
    with (OUTPUT / file).open('w', newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ce(welfare,baseline,rho):
    return 100*np.expm1(rho*(welfare-baseline))


def row(label, mode, term, d, baseline, cost, rho, status):
    result=dict(branch=label,schooling=mode,term=term,status=status)
    if d is None:
        return result
    if term == 20. and abs(d['welfare']-baseline)>1e-7:
        raise RuntimeError('The no-reform welfare does not match its reference solution')
    result.update(welfare=d['welfare'],
                  consumption_equivalent_pct=0. if term==20. else ce(d['welfare'],baseline,rho),
                  annual_growth_pct=100*d['terminal_growth'],
                  initial_growth_pct=100*d['initial_growth'],
                  skill_pct=100*d['skill'], research_workforce_pct=100*cost*d['terminal_growth'])
    result.update({field:d[field] for field in FIELDS if field not in result and field in d})
    return result


def early_market(connected, boundaries):
    rows=[]
    base=connected.evaluate(20.,False)[0][2]['welfare']
    extras=[boundaries['fixed_lower']+.0001,boundaries['responsive_fold']['term']+.0001,
            boundaries['fixed_upper']-.0001,boundaries['responsive_upper']-.0001,20.3]
    for resp in (False,True):
        for term in sorted({*GRID,*extras}):
            item,status=connected.evaluate(term,resp)
            d=item[2] if item is not None else None
            rows.append(row('Early market','Responsive' if resp else 'Fixed',term,d,
                         base,connected.cost,connected.par.rho,status))
    return rows


def protected_adoption(mode, baseline_solution, fixed_skill=None):
    responsive=mode=='Responsive'
    anchor=HighBranch(20.,responsive,fixed_skill=fixed_skill)
    start=baseline_solution or anchor.solve()
    base=start['welfare']
    def seed(solution):
        return ([solution['terminal_growth'],solution['skill']] if responsive
                else [solution['terminal_growth']])
    def evaluate(term,previous):
        fit=HighBranch(term,responsive,fixed_skill=fixed_skill)
        try:
            solved=fit.solve(seed(previous))
            validation=verify(fit,solved)
            if validation['accepted']:
                return {**solved,**validation},'verified'
            return None,'failed independent verification'
        except (ValueError,RuntimeError):
            return None,'high-growth continuation unresolved'

    rows=[]
    d,status=evaluate(20.,start)
    if d is None:
        raise RuntimeError('Independent tests failed for the high-growth no-reform path')
    rows.append(row('Protected adoption',mode,20.,d,base,anchor.cost,anchor.par.rho,status))
    checkpoints=[]
    for grid in (GRID[GRID<20.][::-1],GRID[GRID>20.]):
        previous=start
        for term in grid:
            d,status=evaluate(term,previous)
            rows.append(row('Protected adoption',mode,term,d,base,anchor.cost,
                            anchor.par.rho,status))
            if d is not None:
                previous=d
                if term in (15.,17.,25.,30.):
                    checkpoints.append((term,d))
    for term,d in checkpoints:
        branch=HighBranch(term,responsive,fixed_skill=fixed_skill)
        strict=branch.solve(seed(d),rtol=3e-11)
        exact=verify(branch,strict)
        if not exact['accepted'] or abs(strict['welfare']-d['welfare'])>3e-5:
            raise RuntimeError(f'High-growth resolution check at term {term}')
    return rows


def main():
    OUTPUT.mkdir(exist_ok=True)
    connected=ConnectedBranch()
    bounds=dict(fixed_lower=connected.affordability_edge(),
                responsive_fold=connected.fold(),
                fixed_upper=connected.adoption_edge(False),
                responsive_upper=connected.adoption_edge(True))
    rows=early_market(connected,bounds)
    print('Verified early-market solutions',flush=True)
    high_responsive=HighBranch(20.,True).solve()
    high_fixed=HighBranch(20.,False).solve()
    rows+=protected_adoption('Fixed',high_fixed)
    print('Verified high-growth solutions with original schooling fixed',flush=True)
    rows+=protected_adoption('Responsive',high_responsive)
    print('Verified high-growth solutions with responsive schooling',flush=True)
    rows+=protected_adoption('Fixed at high-growth reference',high_responsive,
                             fixed_skill=high_responsive['skill'])
    print('Verified high-growth solutions with matched fixed schooling',flush=True)
    rows.sort(key=lambda r:(r['branch'],r['schooling'],r['term']))
    csv_file('welfare_grid.csv',rows,FIELDS)

    # The fixed-share stationary search is only a diagnostic. A transition
    # may accumulate different assets across households despite equal initial shares.
    stationary=[]
    for term in np.arange(10.,31.):
        roots=stationary_roots(term,connected.base['skill'])
        if not roots:
            stationary.append(dict(term=term,growth='',low='',high='',
                                   status='no sign-changing stationary root detected'))
        for g,low,high in roots:
            stationary.append(dict(term=term,growth=g,low=low,high=high,
                                   status='equal-wealth stationary root'))
    csv_file('stationary_diagnostic.csv',stationary)

    summary=[]
    for label,mode in sorted({(r['branch'],r['schooling']) for r in rows}):
        verified=[r for r in rows if (r['branch'],r['schooling'])==(label,mode)
                  and r['status']=='verified']
        summary.append(dict(branch=label,schooling=mode,verified_terms=len(verified),
              min_term=min(r['term'] for r in verified),max_term=max(r['term'] for r in verified),
              peak=max(verified,key=lambda r:r['welfare']),
              no_reform=next(r for r in verified if r['term']==20.),
              increasing_at_sampled_terms=all(a['welfare']<b['welfare'] for a,b in
                                                zip(verified[:-1],verified[1:]))))
    (OUTPUT/'summary.json').write_text(json.dumps(dict(boundaries=bounds,branches=summary,
          maximum_errors={k:max(r.get(k,0.) for r in rows) for k in
                           ('entry','resource','low_budget','high_budget','household_gap')}),
          indent=2)+'\n')
    for i,(label,mode) in enumerate(sorted({(r['branch'],r['schooling']) for r in rows})):
        series=[dict(term=r['term'],ce=r['consumption_equivalent_pct'])
                for r in rows if r['branch']==label and r['schooling']==mode
                and r['status']=='verified']
        csv_file(f'figure_series_{i}.csv',series)


if __name__=='__main__':
    main()
