"""Recompute the 10–30-year policy results and typeset the supplementary note."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

from scan import OUTPUT, main

ROOT = Path(__file__).resolve().parent


def prepare_tex():
    data=json.loads((OUTPUT/'summary.json').read_text())
    rows=list(csv.DictReader((OUTPUT/'welfare_grid.csv').open()))
    series={(r['branch'],r['schooling'],float(r['term'])):r for r in rows}
    branches={(r['branch'],r['schooling']):r for r in data['branches']}
    early,late='Early market','Protected adoption'
    order=[(early,'Fixed'),(early,'Responsive'),(late,'Fixed'),(late,'Responsive')]
    lines=[]
    for term in [10.,12.,15.,17.,18.,19.,20.,20.25,21.,25.,30.]:
        entries=[series.get((branch,mode,term),{}).get('consumption_equivalent_pct','')
                 for branch,mode in order]
        cells=[f'{term:g}']+[f'{float(v):+.2f}' if v else r'\textemdash' for v in entries]
        lines.append(' & '.join(cells)+r' \\')
    (OUTPUT/'note_table.tex').write_text('\n'.join(lines)+'\n')
    bounds=data['boundaries']
    fields=dict(fixedFloor=bounds['fixed_lower'],schoolFold=bounds['responsive_fold']['term'],
                fixedCeiling=bounds['fixed_upper'],schoolCeiling=bounds['responsive_upper'])
    for name,(branch,mode) in zip(['earlyFixed','earlySchool','highFixed','highSchool'],order):
        peak=branches[branch,mode]['peak']
        fields[name+'CE']=peak['consumption_equivalent_pct']
        fields[name+'Growth']=peak['annual_growth_pct']
        fields[name+'Research']=peak['research_workforce_pct']
    matched=branches[late,'Fixed at high-growth reference']
    fields['matchedCE']=matched['peak']['consumption_equivalent_pct']
    fields['matchedSkill']=matched['no_reform']['skill_pct']
    tex=''.join(r'\newcommand{'+chr(92)+key+'}{'+f'{value:.2f}'+'}\n'
                for key,value in fields.items())
    (OUTPUT/'note_values.tex').write_text(tex)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-compute',action='store_true')
    flags=parser.parse_args()
    if not flags.skip_compute:
        main()
    prepare_tex()
    for _ in range(2):
        subprocess.run(['pdflatex','-halt-on-error','-interaction=nonstopmode',
                        'patent_term_10_30.tex'],check=True,cwd=ROOT,stdout=subprocess.DEVNULL)
