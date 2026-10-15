"""Exact finite-policy calculations. These are examples, not language-model results."""
from itertools import product
import numpy as np
from .eval_metrics import probabilities


def softmax(z):
    z=np.asarray(z,dtype=float); w=np.exp(z-z.max()); return w/w.sum()


def coefficients(rewards, mixture_weight):
    r=np.asarray(rewards,dtype=float)
    if r.ndim!=1 or not np.all(np.isin(r,[0,1])): raise ValueError('Need binary rewards')
    if not 0<=mixture_weight<=1: raise ValueError('Need mixture_weight in [0,1]')
    return r-(1-mixture_weight)


def exact_moments(p,rewards,mixture_weight,G=1,lengths=None,decoder=None):
    """Logit-coordinate ascent gradient; optional controls intentionally break assumptions."""
    p=probabilities(p); r=np.asarray(rewards,dtype=float)
    if len(r)!=len(p) or G<1: raise ValueError('Invalid shapes or G')
    nu=p if decoder is None else probabilities(decoder)
    if len(nu)!=len(p): raise ValueError('Decoder shape differs')
    scores=np.eye(len(p))-p
    if lengths is not None:
        lengths=np.asarray(lengths,dtype=float)
        if lengths.shape!=p.shape or np.any(lengths<=0): raise ValueError('Invalid lengths')
        scores=scores/lengths[:,None]
    values=coefficients(r,mixture_weight)[:,None]*scores
    mean=nu@values; centered=values-mean
    covariance=np.einsum('i,ij,ik->jk',nu,centered,centered)/G
    return {'mean':mean,'covariance':covariance,'trace':float(np.trace(covariance)),
            'reward_gradient':p*(r-p@r),'values':values,'score_mean':nu@scores}


def enumerate_groups(p,rewards,mixture_weight,G=4,rule='raw'):
    """Independent group enumeration for validating closed-form moments and bad controls."""
    p=probabilities(p); r=np.asarray(rewards,dtype=float); mean=np.zeros(len(p))
    second=np.zeros((len(p),len(p)))
    if G<1 or len(p)**G>2_000_000: raise ValueError('Choose a small enumeration')
    for ids in product(range(len(p)),repeat=G):
        ids=np.asarray(ids); mass=np.prod(p[ids]); labels=r[ids]
        A=coefficients(labels,mixture_weight); scores=np.eye(len(p))[ids]-p
        if rule=='raw': update=(A[:,None]*scores).mean(0)
        elif rule=='centered': update=((A-A.mean())[:,None]*scores).mean(0)
        elif rule=='selected':
            active=A!=0
            update=(A[active,None]*scores[active]).mean(0) if active.any() else np.zeros(len(p))
        elif rule=='current_accuracy':
            # The oracle Bernoulli suggestion lambda=p is replaced by SAME-group accuracy.
            update=(coefficients(labels,labels.mean())[:,None]*scores).mean(0)
        else: raise ValueError('Unknown rule')
        mean+=mass*update; second+=mass*np.outer(update,update)
    cov=second-np.outer(mean,mean)
    return {'mean':mean,'covariance':cov,'trace':float(np.trace(cov))}


def bernoulli_moments(p,mixture_weight,G=1):
    """One scalar logit theta, p=sigmoid(theta); not the redundant two-logit coordinates."""
    if not 0<=p<=1 or not 0<=mixture_weight<=1 or G<1: raise ValueError('Invalid inputs')
    return {'mean':p*(1-p),'variance':p*(1-p)*(mixture_weight-p)**2/G}


def optimal_mixture(p,rewards):
    p=probabilities(p); r=np.asarray(rewards,dtype=float)
    coefficients(r,.5)  # Validate binary labels.
    norms=((np.eye(len(p))-p)**2).sum(1)
    denominator=float(p@norms)
    if denominator<=0: return None
    return float(1-(p@(r*norms))/denominator)


def finite_difference(f,z,epsilon=1e-6):
    z=np.asarray(z,dtype=float); basis=np.eye(len(z))*epsilon
    return np.array([(f(z+v)-f(z-v))/(2*epsilon) for v in basis])


def trajectory(p0,rewards,mixture_weight,steps=100,eta=.3,G=4,seed=None):
    p0=probabilities(p0)
    if np.any(p0<=0): raise ValueError('Use positive initial probabilities')
    z=np.log(p0); r=np.asarray(rewards,dtype=float); rng=np.random.default_rng(seed)
    result=[]
    for step in range(steps+1):
        p=softmax(z); result.append([step,step*G,float(p@r)])
        if step==steps: break
        if seed is None: g=exact_moments(p,r,mixture_weight)['mean']
        else:
            ids=rng.choice(len(p),G,p=p)
            g=(coefficients(r[ids],mixture_weight)[:,None]*(np.eye(len(p))[ids]-p)).mean(0)
        z+=eta*g
    return np.asarray(result)


def pass_curve(probabilities_by_prompt,ks=(1,4,16)):
    p=np.asarray(probabilities_by_prompt,dtype=float)
    if np.any((p<0)|(p>1)): raise ValueError('Invalid success probabilities')
    return {k:float(np.mean(1-(1-p)**k)) for k in ks}


def sample_variance_trace(vectors):
    x=np.asarray(vectors,dtype=float)
    if x.ndim!=2 or len(x)<2: raise ValueError('Need at least two vectors')
    return float(np.sum((x-x.mean(0))**2)/(len(x)-1))
