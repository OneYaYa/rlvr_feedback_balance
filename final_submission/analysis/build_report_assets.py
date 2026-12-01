#!/usr/bin/env python3
"""Audit saved artifacts and build report figures. Does not load or run any model.

Usage: python final_submission/analysis/build_report_assets.py --repo .
Dependencies: Python, NumPy, Matplotlib. All inputs are JSON/JSONL files.
No imports from the experiment package; no training, inference, or verifier rerun.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import comb
from pathlib import Path
import re
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

NAMES = ['base', 'psr', 'nsr', 'mixed']
ARMS = NAMES[1:]
LABEL = {'base': 'Initial Instruct', 'psr': 'PSR', 'nsr': 'NSR', 'mixed': 'Mixed'}
COLOR = {'base': '#737D8C', 'psr': '#277DA8', 'nsr': '#D08730', 'mixed': '#168577'}
REPS, SEED = 10000, 42
KS = (1, 2, 4, 6)


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def rows(p):
    with p.open(encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def csvout(p, records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    with p.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def tex(s):
    chars = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
             '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    s = str(s).replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"').replace('–', '--').replace('—', '---')
    return ''.join(chars.get(c, c) for c in s)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    args = ap.parse_args()
    repo = args.repo.resolve()
    out = Path(__file__).resolve().parents[1]
    result, evidence = out/'results', out/'evidence'
    figdir = out/'analysis/supporting_figures'
    fragments = {}
    for p in [result, evidence, figdir]:
        p.mkdir(parents=True, exist_ok=True)
    root = repo/'runs/instruct'
    evalroot = root/'eval_test'
    source_train = {r['prompt_id']: r for r in rows(repo/'artifacts/data/train.jsonl')}
    source_test = {r['prompt_id']: r for r in rows(repo/'artifacts/data/test.jsonl')}
    checks, files, warnings = [], {}, []

    def check(label, ok, detail=None):
        record = {'check': label, 'passed': bool(ok)}
        if detail is not None:
            record['detail'] = detail
        checks.append(record)
        if not ok:
            raise ValueError(label + ': ' + str(detail))

    def register(p):
        files[str(p.relative_to(repo))] = hashlib.sha256(p.read_bytes()).hexdigest()

    def copy(p, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        register(p)

    train, identities, logs, train_ids = {}, {}, {}, {}
    train_rows = []
    for n in ARMS:
        path = root/n
        train[n], identities[n] = load(path/'training_summary.json'), load(path/'config.json')
        logs[n] = rows(path/'train.jsonl')
        t, identity = train[n], identities[n]
        check(f'{n}: training completed', load(path/'status.json')['status'] == 'completed' and t['formal_complete'])
        check(f'{n}: saved budget and counts', t['rollout_batches'] == identity['rollout_budget'] == 125 and
              t['examples_seen'] == 1000 and t['generated_responses'] == 6000 and len(logs[n]) == 125)
        check(f'{n}: optimizer accounting', t['optimizer_steps'] + t['skipped_steps'] == 125)
        check(f'{n}: final checkpoint', Path(t['checkpoint']).name == 'batch-000125' and
              (path/'checkpoints/batch-000125/COMMITTED').is_file())
        if n != ARMS[0]:
            for k in ['config', 'rollout_budget', 'example_budget', 'train_questions', 'data_hash', 'assets_hash', 'code_hashes', 'versions']:
                check(f'{n}: common training {k}', identity[k] == identities[ARMS[0]][k])
            check(f'{n}: common adapter initialization', t['initial_adapter_hash'] == train[ARMS[0]]['initial_adapter_hash'])
        current_ids, raw_count, raw_tokens = [], 0, 0
        total_rewards, parse_count, capped_count = 0, 0, 0
        cats = Counter()
        for b, record in enumerate(logs[n], 1):
            p = path/f'rollouts/batch-{b:06d}.json'
            d = load(p)
            check(f'{n} rollout {b}: log matches bank metrics', d['metrics'] == record)
            bank = d['records']
            check(f'{n} rollout {b}: full bank', len(bank) == 48)
            qgroups = defaultdict(list)
            for r in bank:
                source = source_train[r['prompt_id']]
                if any(r[k] != source[k] for k in ['question','gold','question_hash','source_index']):
                    raise ValueError(f'{n}: training question or target differs from split file')
                expected_input = '<|im_start|>system\n' + identity['config']['system_prompt'] + '<|im_end|>\n<|im_start|>user\n' + r['question'] + '<|im_end|>\n<|im_start|>assistant\n'
                if r['input_text'] != expected_input:
                    raise ValueError(f'{n}: training chat input differs from question-only template')
                qgroups[r['prompt_id']].append(r)
            check(f'{n} rollout {b}: 8 complete groups', len(qgroups) == 8 and all(len(v) == 6 for v in qgroups.values()))
            current_ids.extend(qgroups)
            for group in qgroups.values():
                c = sum(r['reward'] for r in group)
                cats['all_correct_groups' if c == 6 else 'all_wrong_groups' if c == 0 else 'mixed_groups'] += 1
                for r in group:
                    a = r['reward'] - c/6
                    expected = max(a, 0) if n == 'psr' else min(a, 0) if n == 'nsr' else .5*a
                    check_value = all(np.isclose(r[k], v, rtol=2e-6, atol=1e-7) for k, v in
                                      [('advantage', a), ('weighted_advantage_before_scale', expected), ('weighted_advantage', expected)])
                    if not check_value:
                        raise ValueError(f'{n} batch {b}: incorrect saved A/B')
            check(f'{n} rollout {b}: rescale=1', record['rescale'] == 1)
            check(f'{n} rollout {b}: update iff signal', record['updated'] == record['has_signal'])
            check(f'{n} rollout {b}: denominator', record['loss_denominator'] == 48*1024)
            raw_count += len(bank)
            raw_tokens += sum(r['completion_tokens'] for r in bank)
            total_rewards += sum(r['reward'] for r in bank)
            parse_count += sum(r['parse_failed'] for r in bank)
            capped_count += sum(r['termination'] == 'cap' for r in bank)
            register(p)
        train_ids[n] = current_ids
        check(f'{n}: unique training questions', len(current_ids) == len(set(current_ids)) == 1000)
        check(f'{n}: raw training totals', raw_count == t['generated_responses'] and raw_tokens == t['generated_tokens'] and
              parse_count == t['parse_failures'] and capped_count == t['truncated_responses'])
        check(f'{n}: raw group totals', all(cats[k] == t[k] for k in cats))
        if n != ARMS[0]:
            check(f'{n}: same ordered training question sequence', current_ids == train_ids[ARMS[0]])
        row = {'method': n, 'rollout_batches': 125, 'questions_seen': 1000, 'responses': raw_count,
               'train_reward_mean': total_rewards/raw_count,
               'all_correct_pct': 100*t['all_correct_groups']/1000,
               'all_wrong_pct': 100*t['all_wrong_groups']/1000,
               'mixed_pct': 100*t['mixed_groups']/1000,
               'parse_failure_pct': 100*parse_count/raw_count, 'truncation_pct': 100*capped_count/raw_count,
               'optimizer_steps': t['optimizer_steps'], 'skipped_steps': t['skipped_steps'],
               'train_hours': t['training_seconds']/3600, 'generation_hours': t['generation_seconds']/3600,
               'generated_tokens': raw_tokens, 'mean_tokens': t['mean_tokens'],
               'grad_norm_mean': t['lora_grad_norm_before_clip_mean'], 'grad_norm_max': t['gradient_norm_max'],
               'peak_allocated_gib': t['peak_allocated_gib'], 'peak_reserved_gib': t['peak_reserved_gib']}
        train_rows.append(row)
        for f in ['training_summary.json', 'config.json', 'progress.json', 'status.json', 'hardware.json', 'train.jsonl', 'invocation-001.json']:
            copy(path/f, evidence/'training'/n/f)
    csvout(result/'training_summary.csv', train_rows)
    csvout(result/'training_curves.csv', [dict(method=n, **{k:v for k,v in row.items() if k!='method'}) for n in ARMS for row in logs[n]])
    config = identities['psr']['config']
    dump(result/'actual_training_config.json', config)
    check('actual configuration is 125 x 8 x 6', config['max_rollout_batches'] == 125 and config['prompts_per_rollout'] == 8 and config['group_size'] == 6)
    changed = []
    for rel, digest in identities['psr']['code_hashes'].items():
        p = repo/rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            changed.append(rel)
    check('local experiment source matches saved execution hashes', not changed, changed)

    artifacts, banks, raw_banks, metrics, eval_rows = {}, {}, {}, {}, []
    test_reference, promptmeta = None, {}
    manifest = load(repo/'artifacts/data/manifest.json')
    assets = load(repo/'artifacts/instruct-assets/assets.json')
    canonical_digest = lambda d: hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    check('manifest identity hash matches actual data manifest', canonical_digest(manifest) == identities['psr']['data_hash'])
    check('asset identity hash matches actual assets metadata', canonical_digest(assets) == identities['psr']['assets_hash'])
    check('dataset file hashes', all(hashlib.sha256((repo/'artifacts/data'/f'{rel}.jsonl').read_bytes()).hexdigest() == digest
                                   for rel,digest in manifest['file_hashes'].items()))
    copy(repo/'artifacts/instruct-assets/assets.json', evidence/'assets.json')
    copy(repo/'artifacts/data/manifest.json', evidence/'data_manifest.json')
    for n in NAMES:
        path = evalroot/n
        d = load(path/'metrics.json')
        artifacts[n], metrics[n] = d, d['metrics']
        i, m = d['identity'], d['metrics']
        check(f'{n}: evaluation completed', load(path/'status.json')['status'] == 'completed')
        check(f'{n}: correct evaluation identity', i['model'] == n and i['split'] == 'test')
        if n != 'base':
            for k in ['evaluation_contract', 'data_hash', 'assets_hash', 'code_hashes']:
                check(f'{n}: common evaluation {k}', i[k] == artifacts['base']['identity'][k])
            check(f'{n}: evaluated recorded final checkpoint', i['checkpoint'] == train[n]['checkpoint'])
            check(f'{n}: matching training identity', i['checkpoint_identity'] == identities[n])
        bank = sorted(load(path/'per_prompt.json'), key=lambda r:r['prompt_id'])
        raw = rows(path/'responses.jsonl')
        byprompt = defaultdict(list)
        for r in raw:
            source = source_test[r['prompt_id']]
            if any(r[k] != source[k] for k in ['question','gold','question_hash','source_index']):
                raise ValueError(f'{n}: test question or target differs from split file')
            byprompt[r['prompt_id']].append(r)
            promptmeta[r['prompt_id']] = {'question':r['question'], 'source_index':r['source_index'], 'gold':r['gold']}
            expected_input = '<|im_start|>system\n' + config['system_prompt'] + '<|im_end|>\n<|im_start|>user\n' + r['question'] + '<|im_end|>\n<|im_start|>assistant\n'
            if r['input_text'] != expected_input:
                raise ValueError(f'{n}: prompt serialization mismatch')
            if r['verifier_version'] != config['verifier_version'] or r['reward'] not in [0,1]:
                raise ValueError(f'{n}: verifier/reward mismatch')
            if bool(r['parse_failed']) != (r['parsed_answer'] is None):
                raise ValueError(f'{n}: parsing flag mismatch')
            if r['reward'] != int(r['parsed_answer'] is not None and r['parsed_answer'] == r['gold']):
                raise ValueError(f'{n}: reward disagrees with stored canonical answer')
        check(f'{n}: full test coverage', len(bank) == len(byprompt) == 1319 and len(raw) == 7914)
        check(f'{n}: same test IDs as manifest', {r['prompt_id'] for r in bank} == set(manifest['ids']['test']))
        bankids = [r['prompt_id'] for r in bank]
        if test_reference is None:
            test_reference = bankids
        else:
            check(f'{n}: paired prompt alignment', bankids == test_reference)
        for r in bank:
            group = byprompt[r['prompt_id']]
            check_samples = len(group) == 6 and {x['sample_index'] for x in group} == set(range(6))
            if not check_samples or sum(x['reward'] for x in group) != r['correct']:
                raise ValueError(f'{n}: incorrect question aggregation')
            for k in KS:
                c = r['correct']; pk = 1.0 if 6-c < k else 1-comb(6-c,k)/comb(6,k)
                if not np.isclose(pk, r[f'pass{k}'], atol=1e-14):
                    raise ValueError(f'{n}: incorrect saved pass@{k}')
        for k in KS:
            check(f'{n}: independently recomputed pass@{k}', np.isclose(np.mean([r[f'pass{k}'] for r in bank]), m[f'pass{k}'], atol=1e-14))
        correct = sum(r['reward'] for r in raw)
        parse = sum(r['parse_failed'] for r in raw)
        cap = sum(r['termination'] == 'cap' for r in raw)
        reasons = dict(Counter(r['parse_failure_reason'] for r in raw if r['parse_failed']))
        check(f'{n}: raw totals equal saved metrics', sum(r['completion_tokens'] for r in raw) == m['generated_tokens'] and
              np.isclose(parse/7914,m['parse_failure_rate']) and np.isclose(cap/7914,m['truncation_rate']) and
              reasons == m['parse_failure_reasons'])
        banks[n], raw_banks[n] = bank, byprompt
        ev = {'method': n, **{f'pass{k}_pct':100*m[f'pass{k}'] for k in KS}, 'prompts':1319, 'responses':7914,
              'correct_responses':correct, 'parsed_wrong_responses':7914-parse-correct, 'unparsed_responses':parse,
              'parse_failure_pct':100*parse/7914, 'truncation_pct':100*cap/7914,
              'mean_tokens':m['mean_tokens'], 'generation_hours':m['generation_seconds']/3600,
              'generated_tokens':m['generated_tokens'], 'peak_allocated_gib':m['peak_allocated_gib'],
              **{'failure_'+key:reasons.get(key,0) for key in ['nonterminal_answer','missing_final_marker','malformed_box','invalid_numeric_answer']}}
        eval_rows.append(ev)
        for f in ['metrics.json','per_prompt.json','identity.json','status.json','hardware.json','invocation-001.json','prompt_template.txt','prompt_messages.json']:
            copy(path/f, evidence/'evaluation'/n/f)
        register(path/'responses.jsonl')
    check('training sampled IDs exclude test IDs', not set(train_ids['psr']).intersection(test_reference))
    check('sampled training question hashes exclude test question hashes', not {source_train[p]['question_hash'] for p in train_ids['psr']}.intersection({r['question_hash'] for r in source_test.values()}))
    csvout(result/'evaluation_summary.csv', eval_rows)
    csvout(result/'per_prompt_scores.csv', [dict(method=n, **r) for n in NAMES for r in banks[n]])

    # Pair the entire question (all six outputs) as one sampling unit.
    # Common bootstrap indices are shared across comparisons and k values.
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, len(test_reference), size=(REPS, len(test_reference)))
    pairs = [('base','psr'),('base','nsr'),('base','mixed'),('psr','mixed'),('nsr','mixed'),('psr','nsr')]
    pair_rows = []
    for a,b in pairs:
        for k in KS:
            delta = 100*np.array([rb[f'pass{k}']-ra[f'pass{k}'] for ra,rb in zip(banks[a],banks[b])])
            sampled = delta[index].mean(axis=1)
            lower,upper = np.quantile(sampled,[.025,.975])
            pair_rows.append({'reference':a,'method':b,'metric':f'pass{k}','delta_pp':float(delta.mean()),
                              'ci_lower_pp':float(lower),'ci_upper_pp':float(upper),'prompts':1319,
                              'bootstrap_replicates':REPS,'seed':SEED,'interval':'pointwise percentile 95%',
                              'scope':'paired questions, conditional on fixed trained models and six-answer banks; no multiple-comparison correction'})
    csvout(result/'paired_comparisons.csv', pair_rows)
    def pair(a,b,k=1):
        return next(r for r in pair_rows if r['reference']==a and r['method']==b and r['metric']==f'pass{k}')
    transitions = []
    for n in ARMS:
        a = np.array([r['correct']>0 for r in banks['base']]); b=np.array([r['correct']>0 for r in banks[n]])
        transitions.append({'method':n,'retained_coverage':int((a&b).sum()),'gained_coverage':int((~a&b).sum()),
                            'lost_coverage':int((a&~b).sum()),'neither_covered':int((~a&~b).sum())})
    csvout(result/'coverage_transitions.csv', transitions)
    matrix = np.zeros((7,7),dtype=int)
    for a,b in zip(banks['base'],banks['mixed']):
        matrix[a['correct'],b['correct']] += 1
    csvout(result/'base_mixed_count_matrix.csv',[{'base_correct':i, **{f'mixed_correct_{j}':int(matrix[i,j]) for j in range(7)}} for i in range(7)])

    # Select two illustrative count-change extremes deterministically, never for inference.
    counts = {n:{r['prompt_id']:r['correct'] for r in banks[n]} for n in NAMES}
    diffs = {pid:counts['mixed'][pid]-counts['base'][pid] for pid in test_reference}
    gain = min(test_reference,key=lambda p:(-diffs[p],len(promptmeta[p]['question']),promptmeta[p]['source_index']))
    loss = min(test_reference,key=lambda p:(diffs[p],len(promptmeta[p]['question']),promptmeta[p]['source_index']))
    case_info = []
    selected = []
    for category,pid in [('largest_count_increase',gain),('largest_count_decrease',loss)]:
        c = {'selection':category,'prompt_id':pid,**promptmeta[pid], 'correct_of_6':{n:counts[n][pid] for n in NAMES}}
        case_info.append(c)
        for n in NAMES:
            selected.extend([dict(selection=category,method=n,**r) for r in raw_banks[n][pid]])
    with (result/'selected_examples.jsonl').open('w',encoding='utf-8') as f:
        for r in selected:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    dump(result/'selected_cases.json',case_info)

    # Consistent, publication-oriented vector plots plus 240-dpi PNG previews.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,
                         'axes.labelsize':10,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#D3D8DE','axes.labelcolor':'#273446','text.color':'#273446',
                         'xtick.color':'#465466','ytick.color':'#465466','grid.color':'#E6E9ED',
                         'figure.facecolor':'white','axes.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42})
    def save(fig,name):
        fig.savefig(figdir/f'{name}.pdf',bbox_inches='tight')
        fig.savefig(figdir/f'{name}.png',dpi=240,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.1,3.4),layout='constrained')
    for n in NAMES:
        ax.plot(KS,[100*metrics[n][f'pass{k}'] for k in KS],label=LABEL[n],color=COLOR[n],marker='o',lw=1.9,ms=4.5)
    ax.set(xticks=KS,xlabel='Number of sampled answers, k',ylabel='Estimated pass@k (%)',ylim=(72,95.5))
    ax.grid(axis='y');ax.legend(ncol=2,loc='lower right',frameon=False)
    ax.set_title('Full GSM8K test: 1,319 questions, six answers per model',loc='left',pad=10)
    save(fig,'test_pass_at_k')

    fig,ax=plt.subplots(figsize=(7.1,3.7),layout='constrained')
    for j,(a,b) in enumerate(pairs):
        r=pair(a,b); y=len(pairs)-1-j
        ax.errorbar(r['delta_pp'],y,xerr=[[r['delta_pp']-r['ci_lower_pp']],[r['ci_upper_pp']-r['delta_pp']]],fmt='o',
                    color=COLOR[b],capsize=3,ms=5,elinewidth=1.8)
        ax.text(2.25,y,f"{r['delta_pp']:+.2f} [{r['ci_lower_pp']:+.2f}, {r['ci_upper_pp']:+.2f}]",va='center',fontsize=8.8)
    ax.axvline(0,color='#667281',ls='--',lw=1)
    ax.set(yticks=list(reversed(range(6))),yticklabels=[f'{LABEL[b]} - {LABEL[a]}' for a,b in pairs],
           xlim=(-.9,4.1),xticks=[-.5,0,.5,1,1.5,2],xlabel='Change in pass@1 (percentage points)')
    ax.set_title('Paired question bootstrap: point estimates and 95% intervals',loc='left',pad=12)
    ax.grid(axis='x');save(fig,'paired_pass1_differences')

    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),layout='constrained')
    keys=[('reward_mean','Verifier reward (%)',100),('parse_failure_rate','Parse failures (%)',100),
          ('mean_tokens','Completion tokens per response',1),('lora_grad_norm_before_clip','LoRA gradient norm before clipping',1000)]
    for ax,(key,title,scale) in zip(axes.ravel(),keys):
        for n in ARMS:
            x=np.array([r['rollout_batch'] for r in logs[n]])
            y=np.array([np.nan if r[key] is None else r[key]*scale for r in logs[n]])
            ax.plot(x,y,color=COLOR[n],alpha=.13,lw=.7)
            smooth=np.array([np.nanmean(y[max(0,i-9):i+1]) if np.isfinite(y[max(0,i-9):i+1]).any() else np.nan for i in range(len(y))])
            ax.plot(x,smooth,color=COLOR[n],label=LABEL[n],lw=1.7)
        ax.set_title(title,loc='left');ax.set_xlabel('Rollout batch');ax.grid(axis='y')
        ax.set_xlim(1,125)
        if scale==1000:ax.set_ylabel('Norm x 1,000')
    axes[0,0].legend(ncol=3,frameon=False,fontsize=8)
    save(fig,'training_diagnostics')

    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained')
    catcolors=['#168577','#9FBCC9','#DDA56C']
    for ax,names,split in [(axes[0],ARMS,'Training (1,000 questions)'),(axes[1],NAMES,'Test (1,319 questions)')]:
        bottom=np.zeros(len(names))
        for label,key,col in zip(['All six correct','Mixed correctness','All six wrong'],['all_correct','mixed','all_wrong'],catcolors):
            values=np.array([100*train[n][key+'_groups']/1000 if split.startswith('Training') else 100*metrics[n][key+'_group'] for n in names])
            ax.bar(range(len(names)),values,bottom=bottom,label=label,color=col,width=.65)
            for j,v in enumerate(values):
                if v>=7:ax.text(j,bottom[j]+v/2,f'{v:.1f}',ha='center',va='center',fontsize=8,color='white' if key=='all_correct' else '#273446')
            bottom+=values
        ax.set(xticks=range(len(names)),xticklabels=['Initial' if n=='base' else LABEL[n] for n in names],ylim=(0,100),ylabel='Question groups (%)')
        ax.set_title(split,loc='left')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5,-.09), ncol=3, frameon=False, fontsize=8)
    save(fig,'group_composition')

    fig,axes=plt.subplots(1,2,figsize=(7.1,3.1),layout='constrained')
    # Failures are disjoint response categories; raw model reasoning is not graded.
    ax=axes[0]; bottom=np.zeros(4)
    for lab,key,c in [('Correct final answer','correct_responses','#168577'),('Parsed, wrong answer','parsed_wrong_responses','#DDA56C'),('Unparsed','unparsed_responses','#B47480')]:
        vals=np.array([100*r[key]/7914 for r in eval_rows]);ax.bar(range(4),vals,bottom=bottom,label=lab,color=c,width=.65);bottom+=vals
    ax.set(xticks=range(4),xticklabels=['Initial','PSR','NSR','Mixed'],ylim=(0,100),ylabel='Responses (%)');ax.set_title('Test response outcomes',loc='left')
    ax.legend(frameon=False,fontsize=7.7,loc='upper center',bbox_to_anchor=(.5,-.11))
    ax=axes[1]; bottom=np.zeros(4)
    for lab,key,c in [('Nonterminal answer','nonterminal_answer','#B47480'),('Missing marker','missing_final_marker','#DDA56C'),('Malformed / invalid',None,'#9FBCC9')]:
        vals=np.array([100*(r['failure_'+key] if key else r['failure_malformed_box']+r['failure_invalid_numeric_answer'])/7914 for r in eval_rows]);ax.bar(range(4),vals,bottom=bottom,label=lab,color=c,width=.65);bottom+=vals
    ax.set(xticks=range(4),xticklabels=['Initial','PSR','NSR','Mixed'],ylim=(0,9),ylabel='All test responses (%)');ax.set_title('Parse-failure breakdown',loc='left')
    ax.legend(frameon=False,fontsize=7.7,loc='upper center',bbox_to_anchor=(.5,-.11))
    save(fig,'test_error_breakdown')

    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained')
    ax=axes[0]
    for j,n in enumerate(ARMS):
        ax.bar(j,train[n]['training_seconds']/3600,color=COLOR[n],width=.65)
        ax.text(j,train[n]['training_seconds']/3600+.06,f"{train[n]['training_seconds']/3600:.2f} h",ha='center',fontsize=9)
    ax.set(xticks=range(3),xticklabels=[LABEL[n] for n in ARMS],ylim=(0,4.6),ylabel='Recorded training hours');ax.set_title('Training: equal question budget',loc='left');ax.grid(axis='y');ax.set_axisbelow(True)
    ax=axes[1]
    for j,n in enumerate(NAMES):
        h=metrics[n]['generation_seconds']/3600;ax.bar(j,h,color=COLOR[n],width=.65);ax.text(j,h+.06,f'{h:.2f} h',ha='center',fontsize=9)
    ax.set(xticks=range(4),xticklabels=['Initial','PSR','NSR','Mixed'],ylim=(0,4.8),ylabel='Recorded generation hours');ax.set_title('Test: equal answer budget',loc='left');ax.grid(axis='y');ax.set_axisbelow(True)
    save(fig,'recorded_compute_cost')

    fig,ax=plt.subplots(figsize=(4.4,3.8),layout='constrained')
    im=ax.imshow(matrix,origin='lower',cmap='Blues',vmin=0,vmax=100)
    for i in range(7):
        for j in range(7):
            ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=9,color='white' if matrix[i,j]>=60 else '#273446')
    ax.set(xticks=range(7),yticks=range(7),xlabel='Mixed: correct answers out of six',ylabel='Initial: correct answers out of six')
    ax.set_title('Per-question correct-count transitions',loc='left');fig.colorbar(im,ax=ax,label='Questions (color scale capped at 100)',shrink=.8)
    save(fig,'base_mixed_transitions')

    # TeX tables share their numeric source with the CSVs and figures.
    lines=[r'\begin{tabular}{lrrrrr}',r'\toprule',r'Model & pass@1 & pass@2 & pass@4 & pass@6 & $\Delta$ pass@1 \\',r'\midrule']
    for n in NAMES:
        values=[f'{100*metrics[n][f"pass{k}"]:.2f}' for k in KS]
        if n=='mixed': values=[r'\textbf{'+v+'}' for v in values]
        delta='---' if n=='base' else f'{pair("base",n)["delta_pp"]:+.2f}'
        lines.append(' & '.join([LABEL[n],*values,delta])+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    fragments['test_results'] = '\n'.join(lines)+'\n'
    lines=[r'\begin{tabular}{lrrrrrr}',r'\toprule',r'Method & All correct & All wrong & Mixed & Parse fail & Truncated & Updates \\',r'\midrule']
    for row in train_rows:
        vals=[f'{row[k]:.2f}' for k in ['all_correct_pct','all_wrong_pct','mixed_pct','parse_failure_pct','truncation_pct']]
        lines.append(' & '.join([LABEL[row['method']],*vals,str(row['optimizer_steps'])])+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}']);fragments['training_results'] = '\n'.join(lines)+'\n'
    lines=[r'\begin{tabular}{lrrrrr}',r'\toprule',r'Model & Correct & Wrong, parsed & Unparsed & Parse fail (\%) & Tokens/answer \\',r'\midrule']
    for row in eval_rows:
        lines.append(' & '.join([LABEL[row['method']],str(row['correct_responses']),str(row['parsed_wrong_responses']),str(row['unparsed_responses']),f"{row['parse_failure_pct']:.2f}",f"{row['mean_tokens']:.1f}"])+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}']);fragments['test_diagnostics'] = '\n'.join(lines)+'\n'
    lines=[r'\begin{tabular}{lrrrrr}',r'\toprule',r'Method & Train tokens & Train (h) & Eval tokens & Eval gen. (h) & Peak train GiB \\',r'\midrule']
    for n in NAMES:
        vals=['---','---'] if n=='base' else [f"{train[n]['generated_tokens']:,}",f"{train[n]['training_seconds']/3600:.2f}"]
        vals += [f"{metrics[n]['generated_tokens']:,}",f"{metrics[n]['generation_seconds']/3600:.2f}", '---' if n=='base' else f"{train[n]['peak_allocated_gib']:.2f}"]
        lines.append(' & '.join([LABEL[n],*vals])+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}']);fragments['compute_cost'] = '\n'.join(lines)+'\n'
    lines=[r'\begin{tabular}{lrrrr}',r'\toprule',r'Method & Retained & Gained & Lost & Neither \\',r'\midrule']
    for row in transitions:lines.append(' & '.join([LABEL[row['method']],*[str(row[k]) for k in ['retained_coverage','gained_coverage','lost_coverage','neither_covered']]])+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}']);fragments['coverage'] = '\n'.join(lines)+'\n'
    lines=[]
    for j,c in enumerate(case_info,1):
        lines.extend([r'\paragraph{Case '+str(j)+': test question '+str(c['source_index'])+'.}',tex(c['question']),
                      '\nGold final answer: '+tex(c['gold'])+'. Correct counts (out of six): '+
                      ', '.join(f"{LABEL[n]} {c['correct_of_6'][n]}" for n in NAMES)+'.\n'])
    fragments['cases'] = '\n'.join(lines)+'\n'

    total_training=sum(t['training_seconds'] for t in train.values())/3600
    total_evaluation=sum(m['generation_seconds'] for m in metrics.values())/3600
    audit={'status':'passed','checks_count':len(checks),'checks':checks,'warnings':warnings,
           'scope':'Saved-artifact consistency, coefficient algebra and metric recomputation. No model inference, training, project test execution, or verifier re-execution.',
           'bootstrap':{'replicates':REPS,'seed':SEED,'unit':'question, with its six outputs','interval':'pointwise percentile 95%','multiple_comparisons_adjusted':False},
           'model_sha':assets['model_sha'],'dataset_sha':manifest['dataset_sha'],
           'initial_adapter_hash':train['psr']['initial_adapter_hash'],
           'actual_training_config':config,'recorded_training_hours_total':total_training,
           'recorded_evaluation_generation_hours_total':total_evaluation,'combined_recorded_hours':total_training+total_evaluation,
           'timing_note':'Training committed rollout time plus evaluation generation time; excludes setup, idle time, checkpoint I/O and transfers.',
           'sources_sha256':files}
    dump(out/'analysis/artifact_audit.json',audit)
    fragments['audit_metadata'] = r'\newcommand{\AuditCheckCount}{' + f'{len(checks):,}' + '}\n'
    dump(out/'analysis/generated_fragments.json', fragments)
    dump(result/'results.json',{'evaluation':eval_rows,'training':train_rows,'paired_comparisons':pair_rows,'coverage_transitions':transitions,
                              'selected_cases':case_info,'cost_hours':{'training':total_training,'evaluation_generation':total_evaluation,'sum':total_training+total_evaluation}})
    print(json.dumps({'status':'passed','checks':len(checks),'test_pass1':{n:metrics[n]['pass1'] for n in NAMES},
                      'baseline_pass1_differences':[pair('base',n) for n in ARMS], 'selected_cases':case_info,
                      'recorded_total_hours':total_training+total_evaluation},indent=2))


if __name__ == '__main__':
    main()
