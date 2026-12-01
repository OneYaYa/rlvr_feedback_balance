"""Exact calculations and sampled learning for raw feedback mixtures."""
import csv,json,platform
from pathlib import Path
import numpy as np
from .feedback_lab import (exact_moments,enumerate_groups,optimal_mixture,finite_difference,
                          softmax,trajectory,bernoulli_moments)

def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def run(config,output):
    c=json.loads(Path(config).read_text()) if isinstance(config,(str,Path)) else config
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    rows=[];arrays={};r=np.array(c['rewards']);moments=[]
    for i,p in enumerate(c['policies']):
        p=np.asarray(p);fd=finite_difference(lambda z:float(softmax(z)@r),np.log(p))
        for G in c['group_sizes']:
            for w in c['weights']:
                a=exact_moments(p,r,w,G);b=enumerate_groups(p,r,w,G)
                rows.append({'policy':i,'group_size':G,'weight':w,'success':float(p@r),
                    'variance_trace':a['trace'],'enumerated_trace':b['trace'],
                    'mean_error':float(np.linalg.norm(a['mean']-a['reward_gradient'])),
                    'enumeration_mean_error':float(np.linalg.norm(a['mean']-b['mean'])),
                    'enumeration_covariance_error':float(np.linalg.norm(a['covariance']-b['covariance'])),
                    'finite_difference_error':float(np.linalg.norm(fd-a['reward_gradient'])),
                    'optimal_weight':optimal_mixture(p,r)})
                key=f'p{i}_G{G}_w{w}';arrays[key+'_mean']=a['mean'];arrays[key+'_covariance']=a['covariance']
        moments.append({'policy':i,'optimal_weight':optimal_mixture(p,r)})
    curves=[];exact=[]
    p0=c['policies'][0];G=c['training_group_size']
    for w in c['weights']:
        exact.append(trajectory(p0,r,w,c['steps'],c['learning_rate'],G,seed=None))
        curves.append(np.array([trajectory(p0,r,w,c['steps'],c['learning_rate'],G,seed=s)
                                for s in c['training_seeds']]))
    curves=np.array(curves);exact=np.array(exact)
    arrays.update(sampled_trajectories=curves,exact_trajectories=exact,weights=np.array(c['weights']),
                  training_seeds=np.array(c['training_seeds']))
    write_csv(out/'moments.csv',rows)
    summary={'data_origin':'synthetic finite categorical policies','python':platform.python_version(),
        'numpy':np.__version__,'max_mean_error':max(x['enumeration_mean_error'] for x in rows),
        'max_covariance_error':max(x['enumeration_covariance_error'] for x in rows),
        'max_finite_difference_error':max(x['finite_difference_error'] for x in rows),
        'max_exact_trajectory_difference':float(np.max(np.abs(exact-exact[0]))),
        'optimal_weights':moments,'bands':'10th to 90th percentiles across toy training seeds; not confidence intervals'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'settings.json').write_text(json.dumps(c,indent=2)+'\n')
    np.savez_compressed(out/'arrays.npz',**arrays)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,3.5))
    grid=np.linspace(.01,.99,99);split=c['wrong_mass_split']
    for i,w in enumerate(c['weights']):
        axes[0].plot(grid,[bernoulli_moments(p,w,G)['variance'] for p in grid],label=f'weight={w}')
        axes[1].plot(grid,[exact_moments([p,(1-p)*split,(1-p)*(1-split)],r,w,G)['trace'] for p in grid])
        data=curves[i,:,:,2];x=curves[i,0,:,1]
        axes[2].plot(x,data.mean(0),label=f'weight={w}')
        axes[2].fill_between(x,*np.quantile(data,[.1,.9],axis=0),alpha=.15)
    axes[2].plot(exact[0,:,1],exact[0,:,2],color='black',linestyle='--',label='Exact mean')
    axes[0].set(title='One Bernoulli logit',xlabel='Success probability',ylabel='Variance');axes[0].legend(fontsize=8)
    axes[1].set(title='Three response logits',xlabel='Success probability',ylabel='Covariance trace')
    axes[2].set(title='Sampled learning',xlabel='Generated responses',ylabel='Success probability');axes[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'variance_and_learning.png',dpi=170);plt.close(fig)
    print(json.dumps(summary,indent=2));print('Saved',out)
    return summary
