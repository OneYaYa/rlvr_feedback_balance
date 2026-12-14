"""Response-bank metrics and GSM8K numeric verifiers."""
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
BOX = re.compile(r"(?:\\boxed|(?<![\w\\])boxed)\s*\{([^{}]*)\}")
ANSWER_MARKER = re.compile(r"\\boxed\s*\{|(?<![\w\\])boxed\s*\{|####")
ANSWER_TAIL = re.compile(r"[\s.,;:!?*`$\\()\[\]]*")
UNIT_SUFFIX = re.compile(r"[A-Za-z%°]+(?:[ -][A-Za-z%°]+){0,11}\.?")
SUFFIX_START_STOPWORDS = frozenset('a an the and or to for of on in at by from this that these those '
                                  'we i it how what why when where who which another new next then'.split())
SUFFIX_STOPWORDS = frozenset('answer question problem solve calculate compute python code print '
                           'however but instead actually wrong incorrect not is are was were be '
                           'being been has have had will would should could can must means '
                           'boxed unboxed nan inf infinity undefined'.split())
VERIFIER_VERSION = 'numeric_final_marker_v3'
LENIENT_VERIFIER = 'numeric_lenient_v1'
BOXED_VERIFIER = 'numeric_boxed_v1'
VERIFIER_MODES = {'lenient': LENIENT_VERIFIER, 'strict': BOXED_VERIFIER}

FINAL_CUE = re.compile(
    r"(?P<boxed>\\boxed\b\s*\{?)|(?P<boxed_literal>(?<![\w\\])boxed\s*\{)"
    r"|(?P<hash>####)|(?P<prose>\b(?:(?:final\s+)?(?:answer|result|total(?:\s+cost)?)"
    r"\s*(?::|=|\bis\b|\bwas\b)|final\s*:))",
    re.IGNORECASE,
)
NUMBER_TOKEN = re.compile(rf"(?<![\w./+\-])(?<!\d,){NUMBER.pattern}(?![\w/]|[.,]\d)")
VALUE_PREFIX = re.compile(r"[\s:*$£€`\\()\[\]{}]*")
VALUE_CLOSERS = re.compile(r"(?:[\s}$`\)\]]|\\[)\]]|\*\*)*")
ARITHMETIC_TAIL = re.compile(r"[+*/×÷=^<>\-]")
NON_SCALAR_PREFIX = re.compile(r"(?:[+*/×÷^<>-]\s*|\\[dt]?frac\s*\{[^{}]*\}\s*\{[^{}]*"
                               r"|\b(?:not|isn't|wasn't)\s+[\s*$`\\()\[\]{}]*)$")


def terminal_answer_tail(tail):
    """Allow a bounded same-line unit phrase, not another sentence or computation.

    E.g. closing math delimiters followed by 'dollars.' or 'clips in April and May.'.
    This is a transparent lexical guard, not semantic validation of the reasoning.
    """
    if ANSWER_TAIL.fullmatch(tail) is not None:
        return True
    if '\n' in tail.rstrip('\r\n \t') or '\r' in tail.rstrip('\r\n \t'):
        return False
    suffix = re.sub(r'^(?:\s|\\[)\]]|[)\]$*`])+', '', tail)
    suffix = re.sub(r'(?:\s|\\[)\]]|[)\]$*`])+$', '', suffix)
    if UNIT_SUFFIX.fullmatch(suffix) is None:
        return False  # rejects digits, operators, code, internal sentence punctuation and long text
    if suffix.rstrip('.') in ('%', '°'):
        return True
    words = re.findall(r'[A-Za-z]+', suffix.lower())
    return bool(words) and words[0] not in SUFFIX_START_STOPWORDS and not (set(words) & SUFFIX_STOPWORDS)


def canonical_number(text):
    s=str(text).strip()
    if NUMBER.fullmatch(s) is None: return None
    try: x=Decimal(s.replace(',',''))
    except InvalidOperation: return None
    if not x.is_finite(): return None
    if x == 0: return '0'
    out=format(x,'f')
    return out.rstrip('0').rstrip('.') if '.' in out else out


def parse_answer_details(text):
    """Take the last explicit answer marker, regardless of its type; never guess a number.

    Primary format is \\boxed{decimal}; #### decimal on its own final line is accepted.
    A later malformed/tampered marker cannot fall back to an earlier correct marker.
    Gold is intentionally absent from this function's inputs.
    """
    result = {'parsed_answer': None, 'answer_marker': None, 'parse_failure_reason': None,
              'verifier_version': VERIFIER_VERSION}
    markers = list(ANSWER_MARKER.finditer(text))
    if not markers:
        return {**result, 'parse_failure_reason': 'missing_final_marker'}
    marker = markers[-1]
    if marker.group() != '####':
        result['answer_marker'] = 'boxed' if marker.group().startswith('\\') else 'boxed_literal'
        match = BOX.match(text, marker.start())
        if match is None:
            return {**result, 'parse_failure_reason': 'malformed_box'}
        value, tail = match.group(1).strip(), text[match.end():]
    else:
        result['answer_marker'] = 'hash'
        content = text[marker.end():].lstrip()
        lines = content.splitlines(keepends=True)
        value = lines[0].strip() if lines else ''
        tail = '\n' + ''.join(lines[1:]) if len(lines) > 1 else ''
    # Accept simple wrappers around a marked scalar, never expressions/fractions/units.
    for left, right in (('\\(', '\\)'), ('\\[', '\\]'), ('$$', '$$'), ('$', '$'), ('**', '**')):
        if value.startswith(left) and value.endswith(right) and len(value) >= len(left) + len(right):
            value = value[len(left):-len(right)].strip()
            break
    number = canonical_number(value)
    if number is None and result['answer_marker'] == 'hash':
        # A scalar immediately after the explicit marker may have the same short unit suffix.
        # Never search arbitrary prose or consult gold to select a number.
        numeric_prefix = NUMBER.match(value)
        if numeric_prefix is not None:
            number = canonical_number(numeric_prefix.group())
            tail = value[numeric_prefix.end():] + tail
    if number is None:
        return {**result, 'parse_failure_reason': 'invalid_numeric_answer'}
    if not terminal_answer_tail(tail):
        return {**result, 'parse_failure_reason': 'nonterminal_answer'}
    return {**result, 'parsed_answer': number}


def parse_answer(text):
    return parse_answer_details(text)['parsed_answer']


def parse_numeric_output(text, version):
    """Read one final scalar from the completion without looking at the reference."""
    text = text.replace('−', '-')
    markers = list(FINAL_CUE.finditer(text))
    marker = markers[-1] if markers else None
    answer_start = marker.end() if marker else 0
    marker_name = marker.lastgroup if marker else None
    result = {'parsed_answer': None, 'answer_marker': marker_name, 'parse_failure_reason': None,
              'verifier_version': version}
    content = text[answer_start:]
    if version == BOXED_VERIFIER:
        box = BOX.match(text, marker.start()) if marker_name == 'boxed' else None
        if box is None:
            return {**result, 'parse_failure_reason': 'missing_complete_box'}
        if canonical_number(box[1]) is None:
            return {**result, 'parse_failure_reason': 'invalid_numeric_answer'}

    # Prefer a scalar directly after a final cue, including one with units or prose after it.
    direct = NUMBER_TOKEN.match(content, VALUE_PREFIX.match(content).end()) if marker else None
    if direct:
        after_wrappers = VALUE_CLOSERS.match(content, direct.end()).end()
        if not ARITHMETIC_TAIL.match(content, after_wrappers):
            return {**result, 'parsed_answer': canonical_number(direct[0])}
    if version == BOXED_VERIFIER:
        return {**result, 'parse_failure_reason': 'nonterminal_answer'}

    # For a plain conclusion or an equation ending in its result, use the last scalar.
    candidates = list(NUMBER_TOKEN.finditer(content))
    if not candidates:
        return {**result, 'parse_failure_reason': 'missing_numeric_answer'}
    candidate = candidates[-1]
    tail = content[candidate.end():].lstrip('}')
    if not terminal_answer_tail(tail) or NON_SCALAR_PREFIX.search(content[:candidate.start()]):
        return {**result, 'parse_failure_reason': 'nonterminal_answer'}
    return {**result, 'parsed_answer': canonical_number(candidate[0]),
            'answer_marker': marker_name or 'terminal_number'}


def verify_answer(text, gold, version=VERIFIER_VERSION):
    """Award one when the extracted final number equals the canonical gold number."""
    target = canonical_number(gold)
    if target is None:
        raise ValueError('Verifier gold must be a finite decimal number')
    if version == VERIFIER_VERSION:
        parsed = parse_answer_details(text)
    elif version in VERIFIER_MODES.values():
        parsed = parse_numeric_output(text, version)
    else:
        raise ValueError(f'Unknown verifier version: {version}')
    return {**parsed, 'parse_failed': parsed['parsed_answer'] is None,
            'reward': int(parsed['parsed_answer'] is not None and parsed['parsed_answer'] == target)}


def gold_answer(text):
    if '####' not in text: raise ValueError("Missing GSM8K gold delimiter")
    ans=canonical_number(text.rsplit('####',1)[1])
    if ans is None: raise ValueError("Gold answer is not a supported decimal")
    return ans


def normalize_text(text):
    return ' '.join(text.split())


def summarize_records(records, ks=(1,2,4,6)):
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
             'all_correct_group':int(c == n), 'all_wrong_group':int(c == 0),
             'mixed_group':int(0 < c < n),
             'exact_duplicate_response_rate':1-len(set(texts))/n,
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
