"""Compute the stationary reference results and the local prospective reform paths."""
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from model import Parameters, anchor, derivatives, equilibrium, weak_skill_bias
from transition import Reform, mesh_for, inactive_derivative

OUTPUT = Path(__file__).resolve().parent / 'output'
TERMS = [19., 19.25, 19.5, 19.75, 19.9, 20., 20.1, 20.2, 20.3]


def save_csv(name, rows):
    with (OUTPUT / (name + '.csv')).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_table(name, columns, rows, span=None):
    lines = ['\\begin{tabular}{' + 'l' + 'r'*(len(columns)-1) + '}',
             '\\toprule', ' & '.join(columns) + r' \\', '\\midrule']
    if span is not None:
        lines[2:2] = span
    lines.extend(' & '.join(row) + r' \\' for row in rows)
    lines.extend(['\\bottomrule', '\\end{tabular}'])
    (OUTPUT / (name + '.tex')).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def stationary_tables():
    par = Parameters()
    cost, base = anchor(par)
    (OUTPUT / 'parameters.json').write_text(json.dumps(dict(
        reference=asdict(par), kappa=float(cost),
        active_example_changes=dict(a1=1.1,growth_elasticity=.60)),indent=2)+'\n')
    row = base
    by_term = {}
    for term in np.linspace(20.3, 17., 67):
        row = equilibrium(term, cost, par, row['growth'])
        by_term[round(term, 2)] = dict(row, **derivatives(row, cost, par))
    save_csv('stationary_branch', list(reversed(list(by_term.values()))))
    active_par = replace(par, a1=1.1, growth_elasticity=.60)
    active_cost, active = anchor(active_par)
    weak = weak_skill_bias(par,base)
    scenarios = [('Reference, 18 years',par,cost,by_term[18.]),
                 ('Reference, 20 years',par,cost,base),
                 ('Zero direct wage bias',weak,cost,base),
                 ('Protected adoption',active_par,active_cost,active)]
    data = [dict(case=name, **(state | derivatives(state,k,p)))
            for name,p,k,state in scenarios]
    save_csv('expansion_channels', data)
    write_table('reference', ['Input or outcome','Value'], [
        ('Discount rate $\\rho$',f'{par.rho:.3f}'),
        ('Backstop and efficient labor coefficients', f'{par.a0:.2f}, {par.a1:.2f}'),
        ('Competitive price after expiry', f'{par.competitive_price:.3f}'),
        ('Schooling cost upper bound',f'{par.schooling_cost:.0f}'),
        ('Skill-supply and growth wage elasticities',f'{par.skill_elasticity:.2f}, {par.growth_elasticity:.2f}'),
        ('Research coefficient $\\kappa$',f'{cost:.4f}'),
        ('Growth target (percent)',f'{100*base["growth"]:.2f}'),
        ('Skilled share (percent)',f'{100*base["skill"]:.2f}'),
        ('Skilled wage relative to unskilled wage',f'{base["wage"]:.3f}'),
        ('Researchers (percent of workforce)',f'{100*base["research"]:.2f}'),
        ('Researchers (percent of skilled workforce)',f'{100*base["research"]/base["skill"]:.2f}'),
        ('Age at low-skill adoption (years)',f'{base["adoption_delay"]:.2f}'),
        ('Gross dividends per unit of the frontier',f'{base["profit"]:.5f}'),
        ('Equity purchases financing research',f'{base["research"]*base["wage"]/par.a0:.5f}')])
    write_table('channels', ['Scenario','$A$','$\\chi$','$\\psi$','$M_f$','$M_e$'], [
        (s['case'],f'{s["A"]:.2f}',f'{s["chi"]:.3f}',f'{s["psi"]:.3f}',
         f'{100*s["fixed"]:.3f}',f'{100*s["endogenous"]:.3f}') for s in data])
    save_csv('reference_choices', [dict(rank=base[name], expenditure=base[name]
                    -par.rent*min(base[name],base['expired'])) for name in ('low','high')])
    save_csv('reference_demand', [dict(rank=x, expenditure=x-par.rent*min(x,base['expired']))
            for x in sorted(set([0.,base['expired'],base['low'],1.,base['high'],1.22]))])


def policy_tables():
    par = Parameters()
    rows, vectors, paths = [], {}, []
    baseline = Reform(20.,mesh_for(20.),True,par)
    no_reform = baseline.utility(baseline.initial())
    for term in TERMS:
        for responsive in [False,True]:
            reform = Reform(term,mesh_for(term),responsive,par)
            y = reform.solve()
            d = reform.diagnostics(y)
            if not d['accepted']:
                raise RuntimeError(f'Unverified policy at {term}, schooling {responsive}: {d}')
            d.update(term=term, schooling='Responsive' if responsive else 'Fixed',
                     ce=100*np.expm1(par.rho*(d['welfare']-no_reform)))
            rows.append(d)
            vectors[f'eta_{term}_{responsive}'] = y
            vectors[f'mesh_{term}'] = reform.mesh
            if term in (19.,20.,20.3) and responsive:
                t = np.linspace(0,45,181)
                q = reform.unpack(y)
                lower_old, lower_new, frontier = reform.intervals(t,q[0])
                for date, lo, ln, N in zip(t,lower_old,lower_new,frontier):
                    paths.append(dict(term=term,time=date,legacy=(1-lo)/N,new=(N-ln)/N))
    local = inactive_derivative(par)
    save_csv('local_policy_derivatives',[dict(representation='Resource-reduced system',**local)])
    save_csv('policy_grid',rows)
    save_csv('patent_vintages',paths)
    save_csv('illustrated_vintages',[row for row in paths if row['term']==20.3])
    np.savez_compressed(OUTPUT / 'transition_vectors.npz',**vectors)
    write_table('reforms',['Term','Skilled','Growth','CE (\\%)','Skilled','Growth','CE (\\%)'], [
        (f'{a["term"]:.2f}',f'{100*a["skill"]:.3f}',f'{100*a["terminal_growth"]:.3f}',f'{a["ce"]:+.3f}',
         f'{100*b["skill"]:.3f}',f'{100*b["terminal_growth"]:.3f}',f'{b["ce"]:+.3f}')
        for a,b in zip(rows[::2],rows[1::2]) if a['term'] in (19.,19.5,19.9,20.,20.1,20.2,20.3)], span=[
         r' & \multicolumn{3}{c}{Fixed schooling} & \multicolumn{3}{c}{Responsive schooling} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}'])
    gain_rows = [dict(term=a['term'],fixed=a['ce'],responsive=b['ce'],difference=b['ce']-a['ce'])
                 for a,b in zip(rows[::2],rows[1::2])]
    save_csv('policy_gains',gain_rows)

    checks = []
    for term in (19.,20.3):
        for responsive in (False,True):
            reference = next(d for d in rows if d['term']==term and
                             (d['schooling']=='Responsive')==responsive)
            original = Reform(term, mesh_for(term),responsive,par)
            vector = vectors[f'eta_{term}_{responsive}']
            for level,horizon in [(2,120.),(2,200.)]:
                r = Reform(term,mesh_for(term,level,horizon),responsive,par)
                refined = r.solve((original,vector))
                checked = r.diagnostics(refined)
                ce_error = 100*abs(np.expm1(par.rho*(checked['welfare']-reference['welfare'])))
                if not checked['accepted'] or ce_error > 1e-4:
                    raise RuntimeError('Welfare ranking failed independent resolution check')
                checks.append(dict(checked,term=term, responsive=responsive,
                                   level=level,horizon=horizon,ce_error=ce_error))
    save_csv('convergence',checks)
    write_table('validation',['Max. error','Reported grid','Refined checks'],[
        (label,f'{max(d[key] for d in rows):.2e}',f'{max(d[key] for d in checks):.2e}')
        for key,label in [('entry','Entry'),('resource','Resources'),('low_budget','Low-skill budget'),
                          ('high_budget','High-skill budget'),('household_gap','Household deviation gain')]])


if __name__=='__main__':
    OUTPUT.mkdir(exist_ok=True)
    stationary_tables()
    policy_tables()
