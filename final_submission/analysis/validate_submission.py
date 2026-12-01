#!/usr/bin/env python3
"""Statically validate the report bundle. No TeX engine, model, or project imports."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import platform
import re
import shutil
import sys
import numpy as np
import matplotlib
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT/'overleaf'
checks = []


def check(name, passed, detail=None):
    checks.append({'check':name,'passed':bool(passed),**({'detail':detail} if detail is not None else {})})
    if not passed:
        raise ValueError(name + ': ' + str(detail))


def clean_tex(s):
    s = re.sub(r'\\verb\*?(\W)([^\n]*?)\1', '', s)
    return re.sub(r'(?<!\\)%[^\n]*', '', s)


def main():
    sources = list(TEX.rglob('*.tex'))
    labels, refs, citations = [], [], []
    document = (TEX/'main.tex').read_text()
    bibliography = set(re.findall(r'\\bibitem(?:\[[^]]*\])?\{([^}]+)\}', document))
    check('single main.tex document', {p.relative_to(TEX).as_posix() for p in sources} == {'main.tex'})
    check('upload contains only main.tex and figures', {p.name for p in TEX.iterdir()} == {'main.tex', 'figures'})
    check('no external TeX or bibliography dependencies', not re.search(r'\\(?:input|include|bibliography|bibliographystyle)\b', clean_tex(document)))
    all_text = ''
    for p in sources:
        text = clean_tex(p.read_text())
        all_text += '\n' + text
        depth = 0
        for m in re.finditer(r'(?<!\\)[{}]',text):
            depth += 1 if m.group() == '{' else -1
            check(f'{p.relative_to(TEX)}: no unmatched closing brace at {m.start()}',depth>=0)
        check(f'{p.relative_to(TEX)}: balanced braces',depth==0)
        stack=[]
        for m in re.finditer(r'\\(begin|end)\{([^}]+)\}',text):
            kind,env=m.groups()
            if kind=='begin':stack.append(env)
            else:
                check(f'{p.relative_to(TEX)}: environment {env}',bool(stack) and stack.pop()==env)
        check(f'{p.relative_to(TEX)}: all environments closed',not stack)
        for target in re.findall(r'\\input\{([^}]+)\}',text):
            check(f'input exists: {target}',(TEX/(target+'.tex')).is_file())
        for target in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',text):
            check(f'figure exists: {target}',(TEX/target).is_file())
        labels += re.findall(r'\\label\{([^}]+)\}',text)
        refs += re.findall(r'\\(?:eqref|ref)\{([^}]+)\}',text)
        for cite in re.findall(r'\\cite\w*(?:\[[^]]*\])*\{([^}]+)\}',text):
            citations.extend(cite.split(','))
    check('no duplicate labels',len(labels)==len(set(labels)))
    check('all referenced labels exist',set(refs)<=set(labels),sorted(set(refs)-set(labels)))
    check('all cited bibliography entries exist',set(citations)<=bibliography,sorted(set(citations)-bibliography))
    check('all six bibliography entries cited',bibliography==set(citations))
    check('no TODO/TBD placeholders in report',not re.search(r'\b(?:TODO|TBD|PLACEHOLDER)\b',all_text,re.I))
    pngs=list((ROOT/'preview').glob('*.png'));pdfs=list((TEX/'figures').glob('*.pdf'))
    expected={'fig1_training','fig2_evaluation'}
    check('two report figures and previews', {p.stem for p in pngs} == {p.stem for p in pdfs} == expected)
    check('upload contains exactly the two referenced figure PDFs', {p.name for p in (TEX/'figures').iterdir()} == {s+'.pdf' for s in expected})
    check('one core table and two multi-panel figures', len(re.findall(r'\\begin\{table\}', document)) == 1 and len(re.findall(r'\\begin\{figure\}', document)) == 2)
    check('five main sections', len(re.findall(r'\\section\{', document)) == 5)
    for p in pngs:
        with Image.open(p) as im:
            size=im.size;im.verify()
        check(f'{p.name}: readable preview',size[0]>=600 and size[1]>=400,list(size))
    for p in pdfs:
        check(f'{p.name}: PDF file signature',p.read_bytes().startswith(b'%PDF-'))
    data=json.loads((ROOT/'results/results.json').read_text())
    with (ROOT/'results/evaluation_summary.csv').open() as f:ev=list(csv.DictReader(f))
    check('all four parsing rates agree with report', all(f"{float(r['parse_failure_pct']):.2f}\\%" in all_text for r in ev))
    check('four complete evaluation rows',len(ev)==4 and {r['method'] for r in ev}=={'base','psr','nsr','mixed'})
    for row in ev:
        d=next(r for r in data['evaluation'] if r['method']==row['method'])
        for k in [1,2,4,6]:
            check(f'{row["method"]}: CSV/JSON pass{k} agreement',np.isclose(float(row[f'pass{k}_pct']),d[f'pass{k}_pct'],atol=1e-12))
        check(f'{row["method"]}: response category accounting',sum(int(row[k]) for k in ['correct_responses','parsed_wrong_responses','unparsed_responses'])==7914)
    check('all method-to-method pass1 intervals span zero',all(r['ci_lower_pp']<=0<=r['ci_upper_pp'] for r in data['paired_comparisons'] if r['reference']!='base' and r['metric']=='pass1'))
    check('all baseline pass1 intervals above zero',all(r['ci_lower_pp']>0 for r in data['paired_comparisons'] if r['reference']=='base' and r['metric']=='pass1'))
    audit=json.loads((ROOT/'analysis/artifact_audit.json').read_text())
    check('saved artifact audit completed',audit['status']=='passed' and all(c['passed'] for c in audit['checks']))
    check('audit counter agrees',audit['checks_count']==len(audit['checks']))
    compact=json.loads((ROOT/'analysis/compact_figure_audit.json').read_text())
    check('compact figure replay audit passed', compact['status']=='passed' and all(c['ordered_replay_matches_prefix_sums'] and c['budget_6144_equals_pass6'] for c in compact['checks']))
    check('compact figures use the audited experiment banks', all(audit['sources_sha256'][p] == h for p,h in compact['source_hashes'].items()))
    with (ROOT/'results/token_budget_success.csv').open() as f: budget=list(csv.DictReader(f))
    check('20 token-budget rows', len(budget)==20)
    for n in ['base','psr','nsr','mixed']:
        group=sorted([r for r in budget if r['method']==n], key=lambda r:int(r['token_budget']))
        rates=[float(r['success_rate']) for r in group]
        check(f'{n}: budgeted success monotonic', all(a<=b for a,b in zip(rates,rates[1:])))
        check(f'{n}: largest budget equals pass6', np.isclose(rates[-1]*100, next(r['pass6_pct'] for r in data['evaluation'] if r['method']==n)))
        one=next(r for r in group if int(r['token_budget'])==1024)
        check(f'{n}: reported one-cap budget score agrees', f"{100*float(one['success_rate']):.2f}\\%" in document)
    for n in ['psr','nsr','mixed']:
        ident=json.loads((ROOT/f'evidence/training/{n}/config.json').read_text())
        for rel,expected in ident['code_hashes'].items():
            p=ROOT/'reproducibility/code'/rel
            check(f'code snapshot matches {n}: {rel}',p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected)
    check('actual config snapshot agrees',json.loads((ROOT/'reproducibility/code/configs/llm.actual.json').read_text())==audit['actual_training_config'])
    with (ROOT/'results/selected_examples.jsonl').open() as f:examples=[json.loads(s) for s in f]
    check('complete illustrative answer banks',len(examples)==48 and all(c==6 for c in Counter((r['selection'],r['method']) for r in examples).values()))
    engines={k:shutil.which(k) for k in ['pdflatex','xelatex','lualatex','tectonic']}
    report={'status':'passed','scope':'static TeX links/structure/citations, numerical-output agreement and asset/code-snapshot integrity',
            'not_verified':'LaTeX compilation, final typesetting/pagination, or any new model execution',
            'latex_compiled':False,'available_tex_engines':engines,
            'environment':{'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__},
            'checks_count':len(checks),'checks':checks}
    (ROOT/'analysis/submission_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))


if __name__=='__main__':main()
