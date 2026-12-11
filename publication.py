"""Write figure data, display tables and diagnostics for the stationary and reform exercises."""
import json
from pathlib import Path

import numpy as np

from derivatives import analytic, finite_difference
from age_pricing import matched_age_pricing
from experiments import (PAR, COST, REFERENCE, fixed_primitive_continuation,
                         matched_experiments, unequal_shares, welfare_perturbations,
                         benchmark_reference)
from model import stationary, schooling
from prospective import solve, decomposition, local_jacobian
from pricing_sensitivity import comparison as pricing_comparison
from replicate import TERMS, save_csv, write_table
from transition import Reform, mesh_for
from wealth_paths import wealth_path

OUTPUT=Path(__file__).resolve().parent/'output'


def folded_figure(rows, event):
    inactive=[dict(term=r['term'],growth=100*r['growth']) for r in rows if not r['active']]
    active=[dict(term=r['term'],growth=100*r['growth']) for r in rows if r['active']]
    kink=dict(term=event['kink_term'],growth=100*event['kink_growth'])
    save_csv('regime_inactive',inactive+[kink])
    save_csv('regime_active',[kink]+active)
    save_csv('regime_events',[dict(event='adoption',**kink),
                             dict(event='fold',term=event['fold_term'],growth=100*event['fold_growth'])])
    # Hold growth fixed and solve for the schooling cutoff at each patent term.
    # Save a separate limiting value on each side of the adoption boundary.
    from scipy.optimize import brentq
    g=REFERENCE['growth']
    def state(e):
        return stationary(g,schooling(g,e,PAR),e,COST,PAR)
    equality=brentq(lambda e:state(e)['low']-state(e)['expired'],20.,23.,xtol=1e-13)
    for side,terms in [(False,np.linspace(17.,equality,80)),(True,np.linspace(equality,24.,80))]:
        save_csv('direct_active' if side else 'direct_inactive',[
            dict(term=e,x=s['low'],d=s['expired'],direct=100*a['lambda_eta'],
                 wealth=a['wealth_share'],coverage=100*a['coverage_eta'],
                 purchasing=100*a['purchasing_eta'])
            for e in terms for s in [state(e)] for a in [analytic(s,COST,PAR,side=side)]])
    return equality


def derivative_checks(cut):
    from dataclasses import replace
    from model import anchor
    alternative=replace(PAR,a1=1.1,growth_elasticity=.6)
    examples=[('First adoption follows expiry',PAR,COST,REFERENCE),
              ('First adoption precedes expiry',alternative,*anchor(alternative))]
    cols=[('A','B','T'),('E_gamma','E_lambda','E_eta'),('x_gamma','x_lambda','x_eta'),
          ('h_gamma','h_lambda','h_eta'),('b_gamma','b_lambda','b_eta'),
          ('D_gamma','D_lambda','D_eta')]
    audit=[]
    for label,p,k,s in examples:
        v=analytic(s,k,p)
        exact=np.array([[v[key] for key in col] for col in cols])
        for step in [1e-4,3e-5,1e-5,3e-6]:
            numerical=finite_difference(s,k,p,step)
            error=max(abs(exact-numerical).ravel())
            if error>1e-5:
                raise ValueError('Analytic derivative comparison failed')
            audit.append(dict(regime=label,relative_step=step,max_absolute_error=error))
    for side,sgn in [(False,-1),(True,1)]:
        g,l,e=(cut[k] for k in ('growth','skill','term'))
        v=analytic(cut,COST,PAR,side=side)
        for step in [1e-3,1e-4,1e-5]:
            pert=stationary(g,l,e+sgn*step,COST,PAR)
            assert (pert['low']>pert['expired'])==side
            observed=(np.log(pert['high']/pert['low'])-v['D'])/(sgn*step)
            assert abs(v['D_eta']-observed)<1e-6
            audit.append(dict(regime='Right derivative at kink' if side else 'Left derivative at kink',
                              relative_step=step/e,max_absolute_error=abs(v['D_eta']-observed)))
    save_csv('derivative_audit',audit)


def pricing_checks():
    cases = [(delta, elasticity, True) for delta in (0., .025, .05, .10)
             for elasticity in (0., .05, .10, .15)]
    cases += [(delta, .10, False) for delta in (.025, .05, .10)]
    rows = [pricing_comparison(PAR, REFERENCE, *case) for case in cases]
    save_csv('pricing_sensitivity', rows)
    selected = [rows[i] for i in (0, 2, 3, 6, 10, 14, 17)]
    labels = ['Fixed price', 'Fixed price', 'Fixed price', 'Price responds',
              'Price responds', 'Price responds', 'Fixed lower price']
    headers = ['Pricing rule', 'Ref. price', 'Wage elasticity', 'Stationary']
    pairs = []
    for label, row in zip(labels, selected):
        pairs.append((label, f"{row['protected_price']:.3f}", f"{row['wage_elasticity']:.2f}",
                      f"{row['stationary_percent']:+.1f}", f"{row['prospective_percent']:+.1f}"))
    write_table('pricing_main', headers, [row[:4] for row in pairs])
    write_table('pricing_policy', headers + ['Prospective'], pairs)


def write_wealth_paths(reports):
    terms = {'shorter': 19., 'reference': PAR.old_term, 'longer': 20.3}
    times = np.unique(np.r_[np.arange(301) / 10., list(terms.values())])
    paths = {
        name: wealth_path(times, next(row for row in reports
                                     if row['responsive'] and row['term'] == term),
                          PAR, REFERENCE['growth'])
        for name, term in terms.items()
    }
    error = max(path['budget_error'] for path in paths.values())
    if error > 1e-8 or max(abs(paths['reference']['gap'])) > 1e-8:
        raise ValueError('The prospective wealth paths failed their accounting checks')
    save_csv('wealth_paths', [
        dict(time=time, **{f'{name}_{field}': path[field][index]
                           for name, path in paths.items()
                           for field in ('gap', 'skilled', 'unskilled', 'aggregate')})
        for index, time in enumerate(times)
    ])
    write_table(
        'wealth_levels', ['New term (years)', 'Initial, both groups', 'Final, unskilled',
                          'Final, skilled'],
        [(f'{term:g}', f"{paths[name]['unskilled'][0]:.4f}",
          f"{paths[name]['unskilled'][-1]:.4f}", f"{paths[name]['skilled'][-1]:.4f}")
         for name, term in terms.items()],
    )
    shorter, longer = paths['shorter'], paths['longer']
    mantissa, exponent = f'{error:.1e}'.split('e')
    macros = {
        'wealthShortEnd': f"{shorter['gap'][-1]:.1f}",
        'wealthLongEnd': f"{longer['gap'][-1]:+.1f}",
        'wealthShortAtTen': f"{abs(shorter['gap'][np.searchsorted(times, 10.)]):.1f}",
        'wealthShortWageRatio': f"{shorter['wage_ratio']:.2f}",
        'wealthBudgetError': rf'\({mantissa}\times 10^{{{int(exponent)}}}\)',
    }
    (OUTPUT / 'wealth_values.tex').write_text(''.join(
        f'\\newcommand{{\\{name}}}{{{value}}}\n' for name, value in macros.items()
    ))


def policy_validation():
    reports=[]
    parts=[]
    budget_checks=[]
    for term in TERMS:
        for responsive in (False,True):
            solution=solve(term,responsive)
            if not solution['valid']:
                raise ValueError(f'Invalid independent prospective solution at {term}')
            budget_solution=solve(term,responsive,household_budget=True)
            keys=('growth','skill','low','high','inherited','welfare')
            discrepancies={key+'_difference':abs(budget_solution[key]-solution[key]) for key in keys}
            if not budget_solution['valid'] or max(discrepancies.values()) > 1e-8:
                raise ValueError(f'Original household budgets disagree at {term}')
            budget_checks.append(dict(term=term,responsive=responsive,**discrepancies))
            reform=Reform(term,mesh_for(term),responsive)
            y=reform.solve()
            q=reform.unpack(y)
            fields=('growth','skill','low','high','inherited','welfare')
            reference=solve(20.,responsive)
            decomposition_row=decomposition(reference,solution,PAR.rho)
            if abs(decomposition_row['total']-PAR.rho*(solution['welfare']-reference['welfare']))>1e-12:
                raise ValueError('Log CE components do not add up')
            parts.append(dict(term=term,responsive=responsive,**decomposition_row))
            reconstructed=[q[0].rates[-1],q[-1],q[3],q[3]*q[4],reform.initial_wealth(q,dense=True),
                           reform.utility(y)]
            delta={name+'_difference':abs(solution[name]-other)
                   for name,other in zip(fields,reconstructed)}
            if max(delta.values())>1e-8:
                raise ValueError('The two policy solvers disagree')
            reports.append(dict(**solution,**delta))
    save_csv('independent_policy',reports)
    save_csv('literal_budget_check',budget_checks)
    save_csv('log_ce_components',parts)
    write_wealth_paths(reports)
    chart_rows={(row['term'],row['responsive']):row['ce'] for row in parts}
    macros={}
    for term, direction in ((19.,'short'),(20.3,'long')):
        for responsive, schooling in ((False,'Fixed'),(True,'Responsive')):
            value=chart_rows[term,responsive]
            if (value>0) != (direction=='long'):
                raise ValueError('The example welfare chart labels no longer match the results')
            name=direction+schooling
            macros[name]=f'{value:.8f}'
            macros[name+'Label']=f'{abs(value):.2f}' if value>0 else f'-{abs(value):.2f}'
    (OUTPUT/'policy_chart_values.tex').write_text(''.join(
        '\\newcommand{\\'+name+'}{'+value+'}\n' for name,value in macros.items()))

    write_table('audit_comparison',['Quantity','Maximum difference'],
        [(name.title(),f'{max(r[name+"_difference"] for r in reports):.2e}')
         for name in fields])
    b=next(p for p in parts if p['term']==20.3 and p['responsive'])
    growth_stress=[]
    for years in (10,20,30):
        retained_growth=b['growth']*(-np.expm1(-PAR.rho*years))
        log_ce=b['total']-b['growth']+retained_growth
        growth_stress.append(dict(years=years,growth=retained_growth,total=log_ce,
                                  ce=100*np.expm1(log_ce)))
    save_csv('finite_growth_accounting',growth_stress)
    names=['low','high','composition','education','growth','total']
    save_csv('welfare_totals',[dict(component=i,value=100*b[n])
                for i,n in enumerate(['growth','total'])])
    save_csv('welfare_current',[dict(component=i,value=100*b[n])
                for i,n in enumerate(names[:4])])
    write_table('welfare_component_table',['Component','Log CE points'],
        [(label,f'{100*b[n]:+.4f}') for n,label in zip(names,
           ['Low-skill consumption','High-skill consumption','Composition','Education costs',
            'Permanent growth','Total'])])
    return b,reports


def readable_results(stationary, prospective):
    import csv

    with (OUTPUT/'expansion_channels.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    by_case={row['case']:row for row in rows}
    early=float(by_case['Protected adoption']['adoption_delay'])
    late=float(by_case['Reference, 20 years']['adoption_delay'])
    if not 0 < early < 20 < late < 25:
        raise ValueError('The timelines do not match the two example equilibria')
    macros=dict(earlyAdoption=f'{early:.6f}',lateAdoption=f'{late:.6f}',
                earlyAdoptionLabel=f'{early:.1f}',lateAdoptionLabel=f'{late:.1f}')
    for term, suffix in [(18,'Short'),(20,'Ref')]:
        reference=by_case[f'Reference, {term} years']
        for column, label in [('fixed','fixed'),('endogenous','responsive')]:
            macros[label+suffix]=f'{100*float(reference[column]):.3f}'

    (OUTPUT/'reader_figures.tex').write_text(''.join(
        '\\newcommand{\\'+name+'}{'+value+'}\n' for name,value in macros.items()))
    with (OUTPUT/'stationary_branch.csv').open(newline='',encoding='utf-8') as f:
        branch=list(csv.DictReader(f))
    save_csv('feedback_readable',[
        dict(term=row['term'],effect=100*(float(row['endogenous'])/float(row['fixed'])-1))
        for row in branch
    ])
    write_table('readable_channels',
                ['Reference','Fixed schooling','Responsive','Change (\\%)'],[
        (name,f'{100*float(row["fixed"]):.3f}',f'{100*float(row["endogenous"]):.3f}',
         f'{100*(float(row["endogenous"])/float(row["fixed"])-1):+.1f}')
        for name,row in by_case.items()])
    write_table('readable_same_reference',['Comparison',r'$\chi$',r'$\psi$','Fixed','Responsive'],[
        (label,f'{result["chi"]:.3f}',f'{result["psi"]:.3f}',
         f'{100*result["fixed"]:.3f}',f'{100*result["endogenous"]:.3f}')
        for label,result in [('Long-run economies',stationary),('Reform of new grants',prospective)]])


def age_price_checks():
    bounds = []
    cases = []
    for decline in np.linspace(0., .15, 31):
        report = matched_age_pricing(PAR, REFERENCE, decline, .10)
        lower = matched_age_pricing(PAR, REFERENCE, decline, 0.)
        upper = matched_age_pricing(PAR, REFERENCE, decline, .16)
        results = {}
        for label in ('stationary','prospective'):
            for row in (lower, upper):
                if not (row[f'{label}_entry_slope'] < 0
                        and row[f'{label}_schooling_slope'] > 0
                        and row[f'{label}_chi'] < 1 and row[f'{label}_psi'] < 1):
                    raise ValueError('Age-price sensitivity left the regular response region')
            left = lower[f'{label}_margin']
            right = upper[f'{label}_margin']
            if not left < 0. < right:
                raise ValueError('The plotted wage threshold is outside the verified interval')
            # At a matched allocation the margin is affine in the growth-wage elasticity.
            results[f'{label}_threshold'] = -.16 * left / (right - left)
            threshold = results[f'{label}_threshold']
            check = matched_age_pricing(PAR, REFERENCE, decline, threshold)
            if abs(check[f'{label}_feedback']) > 1e-6:
                raise ValueError('The implied wage threshold did not reproduce zero feedback')
        if results['prospective_threshold'] >= results['stationary_threshold']:
            raise ValueError('The common-convention thresholds cross on the sampled schedules')
        bounds.append(dict(decline=decline, price_drop=100*report['expiry_price_drop'],**results))
        cases.extend((lower,report,upper))
    save_csv('age_price_thresholds',bounds)
    save_csv('age_price_cases',cases)
    (OUTPUT/'age_price_values.tex').write_text(''.join(
        rf'\newcommand{{\{name}}}{{{value:.5f}}}'+'\n'
        for name,value in {'wageThresholdS':bounds[0]['stationary_threshold'],
                           'wageThresholdI':bounds[0]['prospective_threshold']}.items()))


def build_results():
    rows,events,cut=fixed_primitive_continuation()
    save_csv('regime_continuation',rows)
    derivative_checks(cut)
    direct=folded_figure(rows,events)
    events['fixed_growth_direct_kink']=direct
    stationary=analytic(REFERENCE,COST,PAR)
    prospective=local_jacobian()
    reduced=local_jacobian(household_budget=False)
    if abs(prospective['endogenous']-reduced['endogenous'])>1e-9:
        raise ValueError('Budget and resource bases disagree on the total derivative')
    readable_results(stationary,prospective)
    save_csv('matched_feedback',[dict(case='Stationary',fixed=stationary['fixed'],
                 endogenous=stationary['endogenous'],chi=stationary['chi'],psi=stationary['psi'],
                 determinant=stationary['jacobian_det']),
                 dict(case='Prospective',fixed=prospective['fixed'],endogenous=prospective['endogenous'],
                      chi=prospective['chi'],psi=prospective['psi'],determinant=prospective['determinant'])])
    save_csv('policy_residual_representations',[
        dict(representation='Original household budgets',**prospective),
        dict(representation='Resource-reduced system',**reduced),
    ])
    write_table('same_reference',['Comparison','$\\chi$','$\\psi$','$M_f$','$M_e$'],[
        (label,f'{a["chi"]:.4f}',f'{psi:.4f}',f'{100*a["fixed"]:.5f}',
         f'{100*a["endogenous"]:.5f}') for label,a,psi in
        [('Stationary',stationary,stationary['psi']),('Prospective',prospective,prospective['psi'])]])
    age_price_checks()
    matched=matched_experiments()
    save_csv('matched_sensitivity',matched)
    ownership=unequal_shares()
    save_csv('ownership_sensitivity',ownership)
    write_table('ownership_table',['Share spread','Low-asset schooling','High-asset schooling','$M_e/M_f$'],
        [(f'{100*r["spread"]:.0f}\\%',f'{100*r["poor"]:.3f}\\%',f'{100*r["rich"]:.3f}\\%',
          f'{r["ratio"]:.4f}') for r in ownership])
    perturbations=welfare_perturbations()
    save_csv('welfare_sensitivity',perturbations)
    write_table('sensitivity_table',['Exercise','Setting','CE (\\%)','Growth share (\\%)'],[
        (r['experiment'].replace('Re-equilibrated','New reference:').replace('Same paths, welfare discount only',
            'Same paths: discount'),f'{r["parameter"]:g}',f'{r["ce"]:.3f}' if r['valid'] else r'\textemdash',
            f'{100*r["growth_share"]:.1f}' if r['valid'] else r'\textemdash') for r in perturbations])
    benchmark=benchmark_reference()
    save_csv('benchmark_comparison',[benchmark])
    benchmark_rows = [
        ('Growth (percent)',f'{100*REFERENCE["growth"]:.2f}',f'{100*benchmark["growth"]:.2f}'),
        ('Skilled share (percent)',f'{100*REFERENCE["skill"]:.2f}',f'{100*benchmark["skill"]:.2f}'),
        ('Wage ratio',f'{REFERENCE["wage"]:.3f}',f'{benchmark["wage"]:.3f}'),
        ('Research workforce (percent)',f'{100*REFERENCE["research"]:.2f}',f'{100*benchmark["research"]:.2f}'),
        ('Competitive price',f'{PAR.competitive_price:.3f}',f'{benchmark["price"]:.3f}'),
        ('Model adoption age (years)',f'{REFERENCE["adoption_delay"]:.2f}',f'{benchmark["adoption_delay"]:.2f}'),
        ('Stationary feedback (percent)',f'{100*(stationary["response_ratio"]-1):+.2f}',
         f'{100*benchmark["stat_amplification"]:+.2f}'),
        ('Prospective feedback (percent)',f'{100*(prospective["endogenous"]/prospective["fixed"]-1):+.2f}',
         f'{100*benchmark["prosp_amplification"]:+.2f}')]
    benchmark_columns = ['Quantity', 'Illustrative reference', 'Joint-target sensitivity']
    write_table('benchmark_table', benchmark_columns, benchmark_rows)
    write_table('benchmark_main', benchmark_columns, benchmark_rows[:-1])
    pricing_checks()
    b,reports=policy_validation()
    summary=dict(events=events,policy_20_3=b,stationary_percent=100*(stationary['response_ratio']-1),
         prospective_percent=100*(prospective['endogenous']/prospective['fixed']-1),
         minimum_low_slack=min(r['band_low'] for r in reports),
         minimum_high_slack=min(r['band_high'] for r in reports))
    (OUTPUT/'revision_results.json').write_text(json.dumps(summary,indent=2)+'\n')
    macros=dict(kinkTerm=events['kink_term'],kinkGrowth=100*events['kink_growth'],
                foldTerm=events['fold_term'],foldGrowth=100*events['fold_growth'],
                directKink=direct,stationaryAttenuation=-summary['stationary_percent'],
                prospectiveAmplification=summary['prospective_percent'],
                welfareGrowthShare=100*b['growth_share'],prospectiveGain=b['ce'],
                lowBandSlack=summary['minimum_low_slack'],highBandSlack=summary['minimum_high_slack'],
                prospectiveDet=prospective['determinant'],
                benchmarkStat=100*benchmark['stat_amplification'],
                benchmarkProsp=100*benchmark['prosp_amplification'])
    (OUTPUT/'revision_values.tex').write_text(''.join(
        '\\newcommand{\\'+name+'}{'+f'{value:.7f}'+'}\n' if name=='lowBandSlack' else
        '\\newcommand{\\'+name+'}{'+f'{value:.4f}'+'}\n' for name,value in macros.items()))


if __name__=='__main__':
    build_results()
