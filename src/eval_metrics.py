"""Response-bank metrics and strict GSM8K numeric verifier."""
from collections import Counter, defaultdict
from math import comb
from decimal import Decimal, InvalidOperation
import re
import numpy as np


def probabilities(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or len(p) == 0 or not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("A finite nonnegative probability vector is required")
    if not np.isclose(p.sum(), 1, atol=1e-12, rtol=1e-10):
        raise ValueError("Probabilities must sum to one")
    return p



def entropy(p):
    p = probabilities(p)
    positive = p > 0
    return float(-np.dot(p[positive], np.log(p[positive])))



def estimate_pass_at_k(n, c, k):
    """Unbiased over an iid bank of n draws, for 1 <= k <= n."""
    if any(not isinstance(v, (int, np.integer)) for v in [n,c,k]) or not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError("Need integer 0 <= c <= n and 1 <= k <= n")
    return 1.0 if n-c < k else 1.0 - comb(n-c, k)/comb(n, k)



def collision_diversity(labels):
    """U-statistic for Pr(two independent draws have different labels)."""
    n = len(labels)
    if n < 2: return None
    return 1 - sum(c*(c-1) for c in Counter(labels).values())/(n*(n-1))


# Strict numeric verifier. Parse failures remain a separate category in reports.
NUMBER = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)")
BOX = re.compile(r"\\boxed\s*\{([^{}]*)\}")


def canonical_number(text):
    s=str(text).strip()
    if NUMBER.fullmatch(s) is None: return None
    try: x=Decimal(s.replace(',',''))
    except InvalidOperation: return None
    if not x.is_finite(): return None
    if x == 0: return '0'
    out=format(x,'f')
    return out.rstrip('0').rstrip('.') if '.' in out else out


def parse_answer(text):
    # Require the final box occurrence to close and contain one complete decimal.
    starts=list(re.finditer(r"\\boxed\s*\{",text))
    if not starts: return None
    match=BOX.match(text,starts[-1].start())
    return canonical_number(match.group(1)) if match else None


def gold_answer(text):
    if '####' not in text: raise ValueError("Missing GSM8K gold delimiter")
    ans=canonical_number(text.rsplit('####',1)[1])
    if ans is None: raise ValueError("Gold answer is not a supported decimal")
    return ans


def normalize_text(text):
    return ' '.join(text.split())


def summarize_records(records, ks=(1,4,16)):
    """Macro averages over prompts; plugin entropies are descriptive only."""
    banks=defaultdict(list)
    for r in records: banks[str(r['prompt_id'])].append(r)
    if not banks: raise ValueError("No response records")
    sizes={len(v) for v in banks.values()}
    if len(sizes) != 1: raise ValueError("Use the same sample count for every prompt")
    n=sizes.pop()
    if any(k>n for k in ks): raise ValueError("pass@k requires k <= bank size")
    rows=[]
    for pid, bank in sorted(banks.items()):
        if len({r['sample_index'] for r in bank}) != n: raise ValueError("Duplicate samples")
        labels=[r['parsed_answer'] if r['parsed_answer'] is not None else '<UNPARSED>' for r in bank]
        texts=[normalize_text(r['text']) for r in bank]
        valid=[x for x in labels if x!='<UNPARSED>']
        counts=np.array(list(Counter(labels).values()),dtype=float)
        c=sum(int(r['reward']) for r in bank)
        row={'prompt_id':pid,'n':n,'correct':c,'pass1':c/n,
             'distinct_parsed_answers':len(set(valid)), 'distinct_texts':len(set(texts)),
             'answer_entropy_with_unparsed':entropy(counts/n),
             'answer_collision_diversity_with_unparsed':collision_diversity(labels),
             'unparsed_rate':1-len(valid)/n,
             'mean_tokens':float(np.mean([r['completion_tokens'] for r in bank])),
             'capped_rate':float(np.mean([r['termination']=='cap' for r in bank]))}
        for correct in [0,1]:
            lengths=[r['completion_tokens'] for r in bank if r['reward']==correct]
            row[f'mean_tokens_reward{correct}']=float(np.mean(lengths)) if lengths else None
        for k in ks: row[f'pass{k}']=estimate_pass_at_k(n,c,k)
        rows.append(row)
    keys=[k for k in rows[0] if k not in ['prompt_id','n','correct','mean_tokens_reward0','mean_tokens_reward1']]
    aggregate={k:float(np.mean([r[k] for r in rows])) for k in keys}
    aggregate.update(prompts=len(rows),responses=len(records),responses_per_prompt=n,
                     generated_tokens=sum(r['completion_tokens'] for r in records))
    for reward in [0,1]:
        lengths=[r['completion_tokens'] for r in records if r['reward']==reward]
        aggregate[f'mean_tokens_reward{reward}']=float(np.mean(lengths)) if lengths else None
    return rows,aggregate


def paired_prompt_bootstrap(rows_a, rows_b, metric='pass1', seed=2026, replicates=2000):
    a={str(r['prompt_id']):r[metric] for r in rows_a}
    b={str(r['prompt_id']):r[metric] for r in rows_b}
    if set(a)!=set(b) or not a: raise ValueError("The prompt sets must match")
    delta=np.array([b[k]-a[k] for k in sorted(a)])
    rng=np.random.default_rng(seed)
    values=np.mean(rng.choice(delta,size=(replicates,len(delta)),replace=True),axis=1)
    return {'mean_b_minus_a':float(delta.mean()),'lower':float(np.quantile(values,.025)),
            'upper':float(np.quantile(values,.975)), 'prompts':len(delta),
            'scope':'paired prompt resampling, conditional on these trained models and response banks'}
