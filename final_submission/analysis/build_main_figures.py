#!/usr/bin/env python3
"""Build two compact paper figures from this experiment's saved answer banks.

No model execution, training, validation inference, or peer-report data is used.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import json
import re
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
NAMES=['base','psr','nsr','mixed']
ARMS=NAMES[1:]
LABEL={'base':'Initial','psr':'PSR','nsr':'NSR','mixed':'Mixed'}
COLOR={'base':'#737D8C','psr':'#277DA8','nsr':'#D08730','mixed':'#168577'}
BUDGETS=[512,1024,2048,4096,6144]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=ROOT.parent)
    args=ap.parse_args()
    run=args.repo.resolve()/'runs/instruct'
    data=json.loads((ROOT/'results/results.json').read_text())
    metrics={r['method']:r for r in data['evaluation']}
    logs={n:[json.loads(s) for s in (run/n/'train.jsonl').read_text().splitlines() if s] for n in ARMS}
    costs=[];source_hashes={};audit=[]
    for n in NAMES:
        p=run/'eval_test'/n/'responses.jsonl'
        source_hashes[str(p.relative_to(args.repo.resolve()))]=hashlib.sha256(p.read_bytes()).hexdigest()
        bank=defaultdict(list)
        with p.open() as stream:
            for line in stream:
                r=json.loads(line)
                bank[r['prompt_id']].append(r)
        assert len(bank)==1319 and all(len(g)==6 for g in bank.values())
        for pid,g in bank.items():
            g.sort(key=lambda r:r['sample_index'])
            assert [r['sample_index'] for r in g]==list(range(6))
            assert all(0<r['completion_tokens']<=1024 for r in g)
        rates=[]
        for budget in BUDGETS:
            solved=0
            for group in bank.values():
                remaining=budget
                for r in group:
                    if r['completion_tokens']>remaining:
                        # Charge the remainder to the incomplete attempt; it cannot be verified.
                        remaining=0
                        break
                    remaining-=r['completion_tokens']
                    if r['reward']==1:
                        solved+=1
                        break
            # Independent prefix-sum formulation checks the ordered-budget replay.
            replay = sum(any(r['reward'] == 1 and tokens <= budget
                             for r, tokens in zip(group, np.cumsum([v['completion_tokens'] for v in group])))
                         for group in bank.values())
            assert replay == solved
            rate=solved/1319
            rates.append(rate)
            costs.append({'method':n,'token_budget':budget,'max_attempts':6,'solved_questions':solved,
                          'questions':1319,'success_rate':rate,
                          'scope':'post-hoc ordered saved answers; complete verified response must fit; prompts excluded; EOS counted; at most six attempts'})
        assert all(a<=b for a,b in zip(rates,rates[1:]))
        assert np.isclose(rates[-1]*100,metrics[n]['pass6_pct'],atol=1e-12)
        audit.append({'model':n,'monotonic':True,'budget_6144_equals_pass6':True,'ordered_replay_matches_prefix_sums':True,'questions':len(bank)})
    with (ROOT/'results/token_budget_success.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(costs[0]));w.writeheader();w.writerows(costs)
    (ROOT/'analysis/compact_figure_audit.json').write_text(json.dumps({'status':'passed','checks':audit,'budgets':BUDGETS,
        'post_hoc':True,'maximum_answers_per_question':6,'source_hashes':source_hashes,
        'not_measured':'unlimited attempts, new generations at different caps, or actual online latency'},indent=2)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':10.5,'axes.labelsize':10,
                         'legend.fontsize':8.5,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#CCD3DC','grid.color':'#E6E9ED','text.color':'#273446',
                         'axes.labelcolor':'#273446','xtick.color':'#465466','ytick.color':'#465466',
                         'pdf.fonttype':42,'ps.fonttype':42})
    figdir=ROOT/'overleaf/figures';figdir.mkdir(exist_ok=True)
    preview=ROOT/'preview';preview.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(figdir/(name+'.pdf'),bbox_inches='tight')
        fig.savefig(preview/(name+'.png'),bbox_inches='tight',dpi=260)
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(9.5,2.85),layout='constrained')
    for ax,key,title,scale,ylabel in zip(axes,['reward_mean','parse_failure_rate','lora_grad_norm_before_clip'],
       ['(a) Training reward','(b) Parsing failures','(c) LoRA gradient norm'],[100,100,1000],
       ['Accepted responses (%)','Unparsed responses (%)','Pre-clip norm x 1,000']):
        for n in ARMS:
            x=np.array([r['rollout_batch'] for r in logs[n]])
            y=np.array([np.nan if r[key] is None else r[key]*scale for r in logs[n]])
            smooth=np.array([np.nanmean(y[max(0,i-9):i+1]) if np.isfinite(y[max(0,i-9):i+1]).any() else np.nan for i in range(len(y))])
            ax.plot(x,y,color=COLOR[n],alpha=.12,lw=.7)
            ax.plot(x,smooth,color=COLOR[n],lw=1.7,label=LABEL[n])
        ax.set(title=title,xlabel='Rollout batch',ylabel=ylabel,xlim=(1,125),xticks=[1,40,80,125])
        ax.grid(axis='y')
    axes[0].legend(ncol=3,frameon=False,loc='lower center',fontsize=7.7)
    save(fig,'fig1_training')
    fig,axes=plt.subplots(1,3,figsize=(9.5,2.9),layout='constrained')
    ax=axes[0]
    for n in NAMES:
        ax.plot([1,2,4,6],[metrics[n][f'pass{k}_pct'] for k in [1,2,4,6]],color=COLOR[n],label=LABEL[n],marker='o',ms=3,lw=1.6)
    ax.set(title='(a) Repeated-sampling accuracy',xlabel='Answers, k',ylabel='Estimated pass@k (%)',xticks=[1,2,4,6],ylim=(72,95))
    ax.grid(axis='y');ax.legend(ncol=2,frameon=False,loc='lower right')
    ax=axes[1]
    for j,n in enumerate(ARMS):
        d=next(r for r in data['paired_comparisons'] if r['reference']=='base' and r['method']==n and r['metric']=='pass1')
        ax.errorbar(d['delta_pp'],2-j,xerr=[[d['delta_pp']-d['ci_lower_pp']],[d['ci_upper_pp']-d['delta_pp']]],fmt='o',color=COLOR[n],capsize=3,ms=4,lw=1.5)
    ax.axvline(0,color='#737D8C',lw=1,ls='--');ax.set(title='(b) Gain over initial model',xlabel='Pass@1 change (pp)',yticks=[2,1,0],yticklabels=['PSR','NSR','Mixed'],ylim=(-.6,2.6),xlim=(-.2,2.1),xticks=[0,.5,1,1.5,2]);ax.grid(axis='x')
    ax=axes[2]
    for n in NAMES:
        ax.plot([b/1024 for b in BUDGETS],[100*r['success_rate'] for r in costs if r['method']==n],color=COLOR[n],marker='o',ms=3,lw=1.6)
    ax.set_xscale('log',base=2);ax.set(title='(c) Success within token budget',xlabel='Generated-token budget',ylabel='Questions solved (%)',xticks=[.5,1,2,4,6],xticklabels=['L/2','L','2L','4L','6L'],ylim=(68,95));ax.grid(axis='y')
    save(fig,'fig2_evaluation')
    lines=[r'\begin{tabular}{lrrrrl}',r'\toprule',r'Model & pass@1 & pass@2 & pass@4 & pass@6 & $\Delta$ pass@1 [95\% interval] \\',r'\midrule']
    for n in NAMES:
        values=[f'{metrics[n][f"pass{k}_pct"]:.2f}' for k in [1,2,4,6]]
        if n=='mixed':values=[r'\textbf{'+v+'}' for v in values]
        delta='---'
        if n!='base':
            r=next(r for r in data['paired_comparisons'] if r['reference']=='base' and r['method']==n and r['metric']=='pass1')
            delta=f"{r['delta_pp']:+.2f} [{r['ci_lower_pp']:.2f}, {r['ci_upper_pp']:.2f}]"
        lines.append(' & '.join(['Initial Instruct' if n=='base' else LABEL[n],*values,delta])+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    mainpath=ROOT/'overleaf/main.tex';text=mainpath.read_text()
    begin,end='% BEGIN GENERATED: main_results','% END GENERATED: main_results'
    text,count=re.subn(re.escape(begin)+r'.*?'+re.escape(end),lambda m:begin+'\n'+'\n'.join(lines)+'\n'+end,text,flags=re.S)
    assert count==1
    mainpath.write_text(text)
    print(json.dumps({'status':'passed','figures':['fig1_training.pdf','fig2_evaluation.pdf'],'token_budget_rows':len(costs),
                      'budget_1024_pct':{n:100*next(r['success_rate'] for r in costs if r['method']==n and r['token_budget']==1024) for n in NAMES}},indent=2))


if __name__=='__main__':main()
