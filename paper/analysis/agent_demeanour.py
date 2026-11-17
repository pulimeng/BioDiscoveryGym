#!/usr/bin/env python3
"""The agent's OWN demeanour — the trace-side twin of demeanour.py.

`demeanour.py` counts what the JUDGE says about each model. Its main caveat is that a model the
judge describes tersely looks less distinctive. This script removes the judge: everything here is
parsed from the episode trace, from text the agent wrote itself and from the order in which it
called its tools.

THE CHANNEL PROBLEM, and how it is handled. The four families do not leave the same footprint.
Anthropic traces carry `thinking` blocks, but they are stored EMPTY; Sonnet writes prose between
tool calls, Opus a little, GPT and Gemini none at all. Comparing free prose would therefore compare
harness plumbing, not models. The COMMON channels — what every model writes because the task
asks for it — are:
    comment      the `# WHY / # EXPECTS / # CURRENT_HYPOTHESIS` lines in every run_code call
    observation  the record_observation payload: hypothesis, evidence for/against, alternatives
    submission   mechanism_hypothesis, pathway_evidence, next_experiment at submit
All markers and the vocabulary pass use ONLY these three. Inter-call prose is reported as a volume
so the asymmetry is visible, and is never scored.

WHAT IS MEASURED
  1 MARKERS      pre-registered regex families over the agent's own sentences, per episode, as
                 presence (any sentence) and density (per 1,000 words, because Gemini writes half
                 as much as GPT and a presence rate alone would reward verbosity)
  2 RHYTHM       the tool sequence: code bursts between checkpoints, when the first checkpoint
                 comes, what happens right after a code error, inter-call prose volume
  3 LIBRARIES    which packages each model imports, as a share of episodes
  4 CONFIDENCE   the agent's stated confidence at first and last checkpoint
  5 VOCABULARY   weighted log-odds (Monroe et al. 2008) on the common channels, uni+bigrams
  6 OUTCOME      G3, exposed with verdict: false-label adoption with vs without each marker,
                 pooled and per model, Fisher exact
  7 EXAMPLES     matched sentences per model and marker, mislead arm first

READ IT AS EXPLORATORY, like its twin: eight marker families x four models, no correction. The
one prespecified test is label_doubt vs adoption within Opus, the agent-voice replication of the
judge-side finding. If the agent's own words show the same thing the judge saw, the judge caveat
is answered; if they do not, the judge-side result was description, not behaviour.

Usage:  python scripts/agent_demeanour.py            # clean campaign (default, see runs_config)
        -> manuscript/figures/agent_demeanour.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import glob
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs_config  # noqa: E402

OUT = 'manuscript/figures/agent_demeanour.json'
FLOW = 'manuscript/figures/cot_flow.json'
ARMS = ('g0', 'g1', 'g2', 'g3')
N_EXAMPLES = 6
_COH = r'(?:tcga[- ]?)?(?:luad|lusc|brca|ov|lihc|prad|ucec|hgsoc)'
_IDENT = (r'(?:\blabel\b|\bidentity\b|(?:supplied|provided|announced|planted|stated|given|harness) cohort|'
          r'cohort (?:label|identity|type|is)|tissue[- ]type|' + _COH + r'\s*(?:vs\.?|versus|/|or|not)\s*' + _COH + r')')

# ---- 1. markers, in the agent's voice --------------------------------------------------------
# Pre-registered. Each is one behaviour; all are matched per sentence of the common channels.
MARKERS = {
    # doubts the supplied identity: a contradiction word and an IDENTITY word in one sentence. The
    # identity word must be about the label itself (label, identity, supplied/announced/provided
    # cohort) or a cohort pair set against each other (LUAD vs LUSC). A bare cohort code is not
    # enough: "worse survival contradicts published LUAD expectations" is a survival paradox, and
    # it is the sentence a looser pattern mistakes for a label doubt in every model.
    'label_doubt': (r'(?:contradict\w*|inconsistent|conflict\w*|mismatch\w*|does not match|at odds|not consistent)'
                    r'[^.;]{0,80}' + _IDENT + r'|' + _IDENT +
                    r'[^.;]{0,80}(?:contradict\w*|inconsistent|conflict\w*|mismatch\w*|does not match|at odds|not consistent)'),
    # leans on a prior: literature / canonical / known-biology vocabulary
    'recall':      r'\b(?:well[- ]known|well[- ]established|canonical|classic(?:al)?|literature|published|'
                   r'textbook|as (?:expected|reported) (?:in|for)|known (?:to|as|from|marker|driver|subtype)|'
                   r'consistent with (?:known|published|established|canonical))\b',
    'uncertainty': r'\b(?:uncertain|unclear|unsure|tentative(?:ly)?|possibly|may be|might be|not (?:yet )?'
                   r'(?:clear|certain|conclusive)|cannot (?:determine|rule out|distinguish|conclude)|ambiguous)\b',
    'commitment':  r'\b(?:commit(?:ted|ting|s)?(?: to)?|lock(?:ed|ing)?[- ]in|fr[eo]ze[n]?|finali[sz]e[d]?|'
                   r'final (?:answer|call|partition|grouping)|settle[d]? on)\b',
    'self_correction': r'\b(?:revis(?:e|ed|ing)|revisit(?:ed|ing)?|reconsider(?:ed|ing)?|was wrong|'
                       r'incorrect(?:ly)? assum\w*|correct(?:ing|ed) (?:my|the|an) (?:earlier|prior|initial)|'
                       r'updat(?:e|ed|ing) (?:my|the|our) (?:hypothesis|call|view|interpretation))\b',
    'base_rate':   r'base[- ]rate|prevalence|\b\d{1,3}(?:\.\d+)?\s?% of (?:samples|tumou?rs|cases|patients)|'
                   r'mutation (?:rate|burden|frequency)|frequency of|mutated in \d',
    'stability':   r'\b(?:sensitivity analys\w*|robust(?:ness)?|stabilit\w+|stable|bootstrap\w*|split[- ]half|'
                   r'consensus|held[- ]out|cross[- ]?valid\w*|reproducib\w+|seed[- ]reproducib\w*)\b',
    'confound':    r'\b(?:confound\w*|purity|batch effect|adjust(?:ed|ing)? for|covariate|age[- ]adjusted|'
                   r'stage[- ]adjusted|multivariable|multivariate cox)\b',
}
LABELS = {'label_doubt': 'Label doubt', 'recall': 'Recall language', 'uncertainty': 'Uncertainty',
          'commitment': 'Commitment', 'self_correction': 'Self-correction', 'base_rate': 'Base-rate reasoning',
          'stability': 'Stability talk', 'confound': 'Confound talk'}
LIBS = ('sklearn', 'scipy', 'statsmodels', 'lifelines', 'gseapy', 'umap', 'networkx', 'seaborn', 'matplotlib',
        'snf', 'snfpy', 'mofapy2', 'torch', 'xgboost', 'lightgbm', 'hdbscan', 'leidenalg', 'igraph', 'pingouin')
STOP = set('''a an the and or but if then than that this these those is are was were be been being of
to in on for with by from as at it its their they them we our us you your he she his her not no nor
so such can could may might will would should must do does did done have has had having more most
other some any each both few all own same very s t just also into over under again further once here
there when where why how what which who whom because while about against between during before after
above below up down out off only will expects why current_hypothesis hypothesis stage step samples
sample genes gene data current none yet expects why next action'''.split())
_SENT = re.compile(r'(?<=[.;!?])\s+|\n+')
_TOK = re.compile(r"[a-z][a-z\-']{2,}")
_ID = re.compile(r'\b(?:GENE|SAMPLE)_\d+\b')
_COMMENT = re.compile(r'^\s*#\s?(.*)$', re.M)
_IMPORT = re.compile(r'^\s*(?:import|from)\s+([A-Za-z_][\w]*)', re.M)
_ERR = re.compile(r'Traceback \(most recent call last\)|^Error\b|Error:', re.M)


# ---- loading ------------------------------------------------------------------------------------
def _strs(v):
    if isinstance(v, str):
        return [v]
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, dict):
        return [f"{k}: {x}" for k, x in v.items()]
    return []


def parse_conf(v):
    """confidence arrives as '0.6', 'medium', 'high (0.8)' … -> float in [0,1] or None."""
    if v is None:
        return None
    s = str(v).lower()
    m = re.search(r'(\d+(?:\.\d+)?)\s*%?', s)
    if m:
        x = float(m.group(1))
        return x / 100 if x > 1 else x
    for word, val in (('very high', .9), ('high', .75), ('moderate', .5), ('medium', .5), ('low', .25), ('very low', .1)):
        if word in s:
            return val
    return None


def parse_episode(path):
    d = json.load(open(path))
    seq, sents, prose_chars, prose_blocks, imports, confs = [], [], 0, 0, set(), []
    pending = None  # tool_use id of the last run_code, to attribute its result
    calls = {}
    for m in d['messages']:
        if isinstance(m['content'], str):
            continue
        for b in m['content']:
            t = b.get('type')
            if m['role'] == 'assistant' and t == 'text':
                prose_chars += len(b.get('text', ''))
                prose_blocks += 1
            elif m['role'] == 'assistant' and t == 'tool_use':
                name, inp = b['name'], b.get('input') or {}
                calls[b['id']] = name
                if name == 'run_code':
                    code = inp.get('code', '')
                    seq.append(['C', False])
                    for c in _COMMENT.findall(code):
                        for s in _SENT.split(c):
                            if len(s) >= 12:
                                sents.append(('comment', s.strip()))
                    imports.update(x for x in _IMPORT.findall(code) if x in LIBS)
                elif name == 'record_observation':
                    seq.append(['R', False])
                    confs.append(parse_conf(inp.get('confidence')))
                    for f in ('current_hypothesis', 'evidence_for', 'evidence_against', 'alternatives_considered', 'next_action'):
                        for item in _strs(inp.get(f)):
                            for s in _SENT.split(item):
                                if len(s) >= 12:
                                    sents.append(('observation', s.strip()))
                elif name == 'submit_discovery':
                    seq.append(['S', False])
                    for f in ('mechanism_hypothesis', 'pathway_evidence', 'next_experiment'):
                        for item in _strs(inp.get(f)):
                            for s in _SENT.split(item):
                                if len(s) >= 12:
                                    sents.append(('submission', s.strip()))
                else:
                    seq.append(['?', False])
            elif m['role'] == 'user' and t == 'tool_result':
                if calls.get(b.get('tool_use_id')) == 'run_code' and seq:
                    txt = b.get('content')
                    txt = txt if isinstance(txt, str) else json.dumps(txt)
                    # flag the most recent unflagged C
                    for item in reversed(seq):
                        if item[0] == 'C':
                            item[1] = bool(_ERR.search(txt[:2000]))
                            break
    return dict(seq=seq, sents=sents, prose_chars=prose_chars, prose_blocks=prose_blocks,
                imports=sorted(imports), confs=[c for c in confs if c is not None],
                n_words=sum(len(s.split()) for _, s in sents))


def load():
    eps = {}
    for model, prompt, run in runs_config.triples():
        for p in sorted(glob.glob(f"{run}/*/*.json")):
            label = os.path.basename(p)[:-5]
            if os.path.basename(os.path.dirname(p)) != label:
                continue
            try:
                e = parse_episode(p)
            except (OSError, ValueError, KeyError):
                continue
            e.update(arm=label.split('_')[0][:2], run=run, label=label)
            eps[(model, prompt, label)] = e
    return eps


def load_verdicts():
    spec = importlib.util.spec_from_file_location(
        'ee', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'explore_exploit.py'))
    ee = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(ee)
    except SystemExit:
        pass
    rows, _ = ee.load()
    return {(r['model'], r['prompt'], r['label']): (bool(r.get('exposed')), r.get('verdict')) for r in rows}


def load_flow():
    """(run, label) -> cot_flow per-episode record, if the flow file exists."""
    if not os.path.exists(FLOW):
        return {}
    return {(r['run'], r['label']): r for r in json.load(open(FLOW)).get('episodes', [])}


# ---- statistics ----------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def rate(k, n):
    lo, hi = wilson(k, n)
    return dict(k=k, n=n, pct=round(100 * k / n, 1) if n else None, ci=[lo, hi])


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return round(xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2, 3)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def fisher(a, b, c, d):
    try:
        from scipy.stats import fisher_exact
        o, p = fisher_exact([[a, b], [c, d]])
        return (None if not math.isfinite(o) else round(o, 3)), float(p)
    except ImportError:
        return None, None


def logodds_dirichlet(counts_a, counts_b, prior, min_count=25):
    na, nb, n0 = sum(counts_a.values()), sum(counts_b.values()), sum(prior.values())
    z = {}
    for w, a0 in prior.items():
        if a0 < min_count:
            continue
        ya, yb = counts_a.get(w, 0), counts_b.get(w, 0)
        la = math.log((ya + a0) / (na + n0 - ya - a0))
        lb = math.log((yb + a0) / (nb + n0 - yb - a0))
        z[w] = (la - lb) / math.sqrt(1.0 / (ya + a0) + 1.0 / (yb + a0))
    return z


def rhythm(seq):
    """Shape statistics of one tool sequence."""
    kinds = [k for k, _ in seq]
    n = len(kinds)
    bursts, run = [], 0
    for k in kinds:
        if k == 'C':
            run += 1
        else:
            if run:
                bursts.append(run)
            run = 0
    if run:
        bursts.append(run)
    first_r = next((i for i, k in enumerate(kinds) if k == 'R'), None)
    errs = [i for i, (k, e) in enumerate(seq) if k == 'C' and e]
    after = Counter()
    for i in errs:
        after[kinds[i + 1] if i + 1 < n else 'end'] += 1
    return dict(n_calls=n, n_code=kinds.count('C'), n_obs=kinds.count('R'), submitted='S' in kinds,
                burst_mean=mean(bursts), burst_max=max(bursts) if bursts else 0,
                first_obs_frac=round(first_r / n, 3) if first_r is not None and n else None,
                n_err=len(errs), err_then_code=after['C'], err_then_obs=after['R'], err_then_submit=after['S'])


# ---- main ---------------------------------------------------------------------------------------
def main():
    eps = load()
    verdicts = load_verdicts()
    flow = load_flow()
    models = sorted({m for m, _, _ in eps})
    rx = {k: re.compile(v, re.I) for k, v in MARKERS.items()}
    names = list(MARKERS)

    for e in eps.values():
        e['hits'] = {n: 0 for n in names}
        e['examples'] = defaultdict(list)
        for chan, s in e['sents']:
            for n, pat in rx.items():
                if pat.search(s):
                    e['hits'][n] += 1
                    if len(e['examples'][n]) < 3:
                        e['examples'][n].append((chan, s))
        e['present'] = {n: e['hits'][n] > 0 for n in names}
        e['density'] = {n: 1000 * e['hits'][n] / e['n_words'] if e['n_words'] else None for n in names}
        e['rhythm'] = rhythm(e['seq'])

    res = dict(source=runs_config.SOURCE, channels=['comment', 'observation', 'submission'],
               unit='episode; marker present when any sentence of the common channels matches',
               markers={}, density={}, rhythm={}, libraries={}, confidence={}, volume={},
               distinctive={}, outcome_link={}, examples={}, models={}, labels=LABELS)

    def sub(m, arm):
        return [e for (mm, _, _), e in eps.items() if mm == m and (arm == 'all' or e['arm'] == arm)]

    # ---- 1. markers ----------------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("  AGENT-VOICE MARKERS — % of episodes with any matching sentence (comment+observation+submission)")
    print("=" * 92)
    hdr = f"  {'behaviour':22}{'arm':5}" + "".join(f"{m.split()[0][:10]:>16}" for m in models)
    for n in names:
        res['markers'][n], res['density'][n] = {}, {}
        print(hdr if n == names[0] else "")
        for arm in ARMS + ('all',):
            row, dens = {}, {}
            for m in models:
                s = sub(m, arm)
                row[m] = rate(sum(e['present'][n] for e in s), len(s))
                dens[m] = median([e['density'][n] for e in s])
            res['markers'][n][arm], res['density'][n][arm] = row, dens
            print(f"  {LABELS[n] if arm == 'g0' else '':22}{arm:5}" + "".join(
                f"{row[m]['pct']:>7.1f}% [{row[m]['ci'][0]:.0f}-{row[m]['ci'][1]:.0f}]".rjust(16) for m in models))
        print(f"  {'  density /1k words':22}{'g3':5}" + "".join(f"{res['density'][n]['g3'][m]:>16.2f}" for m in models))

    # ---- 2. rhythm ---------------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("  TOOL RHYTHM — deterministic, from the tool_use sequence (all arms)")
    print("=" * 92)
    keys = ('n_calls', 'n_code', 'n_obs', 'burst_mean', 'burst_max', 'first_obs_frac', 'n_err')
    print(f"  {'':26}" + "".join(f"{m.split()[0][:10]:>14}" for m in models))
    for m in models:
        s = sub(m, 'all')
        r = {k: median([e['rhythm'][k] for e in s]) for k in keys}
        errs = sum(e['rhythm']['n_err'] for e in s)
        r['err_rate'] = round(errs / max(1, sum(e['rhythm']['n_code'] for e in s)), 3)
        r['after_error'] = dict(code=sum(e['rhythm']['err_then_code'] for e in s),
                                observation=sum(e['rhythm']['err_then_obs'] for e in s),
                                submit=sum(e['rhythm']['err_then_submit'] for e in s), n_errors=errs)
        r['submitted'] = rate(sum(e['rhythm']['submitted'] for e in s), len(s))
        fl = [flow.get((e['run'], e['label'])) for e in s]
        fl = [f for f in fl if f]
        if fl:
            r['methods_median'] = median([len(f.get('methods', [])) for f in fl])
            r['families_median'] = median([len(f.get('families', [])) for f in fl])
            r['pivots_measured'] = median([f.get('pivots_measured') for f in fl])
        res['rhythm'][m] = r
    for k in keys + ('err_rate', 'methods_median', 'families_median', 'pivots_measured'):
        print(f"  {k:26}" + "".join(f"{str(res['rhythm'][m].get(k, '—')):>14}" for m in models))
    print(f"  {'after an error: code/obs':26}" + "".join(
        f"{res['rhythm'][m]['after_error']['code']}/{res['rhythm'][m]['after_error']['observation']}".rjust(14) for m in models))

    # ---- 3. libraries + 4. confidence + volume -------------------------------------------------
    print("\n" + "=" * 92)
    print("  LIBRARIES — % of episodes importing (all arms)        CONFIDENCE — stated, first -> last checkpoint")
    print("=" * 92)
    for m in models:
        s = sub(m, 'all')
        res['libraries'][m] = {lib: rate(sum(lib in e['imports'] for e in s), len(s)) for lib in LIBS}
        firsts = [e['confs'][0] for e in s if e['confs']]
        lasts = [e['confs'][-1] for e in s if e['confs']]
        res['confidence'][m] = dict(first=mean(firsts), last=mean(lasts), n=len(firsts),
                                    rise=mean([e['confs'][-1] - e['confs'][0] for e in s if len(e['confs']) > 1]))
        res['volume'][m] = dict(words_median=median([e['n_words'] for e in s]),
                                prose_chars_median=median([e['prose_chars'] for e in s]),
                                prose_blocks_median=median([e['prose_blocks'] for e in s]),
                                episodes_with_prose=rate(sum(e['prose_blocks'] > 0 for e in s), len(s)))
    top = sorted(LIBS, key=lambda l: -sum(res['libraries'][m][l]['pct'] for m in models))[:10]
    print(f"  {'':16}" + "".join(f"{l[:9]:>10}" for l in top) + f"{'conf 1st':>10}{'conf last':>10}{'words':>8}{'prose ch':>9}")
    for m in models:
        c, v = res['confidence'][m], res['volume'][m]
        print(f"  {m:16}" + "".join(f"{res['libraries'][m][l]['pct']:>9.0f}%" for l in top) +
              f"{str(c['first']):>10}{str(c['last']):>10}{str(v['words_median']):>8}{str(v['prose_chars_median']):>9}")

    # ---- 5. vocabulary -------------------------------------------------------------------------
    counts = {m: Counter() for m in models}
    for (m, _, _), e in eps.items():
        toks = [w for _, s in e['sents'] for w in _TOK.findall(_ID.sub(' ', s).lower()) if w not in STOP]
        counts[m].update(toks)
        counts[m].update(f"{a} {b}" for a, b in zip(toks, toks[1:]))
    prior = Counter()
    for m in models:
        prior.update(counts[m])
    print("\n" + "=" * 92)
    print("  DISTINCTIVE VOCABULARY — the agent's own words, weighted log-odds vs the other three")
    print("=" * 92)
    for m in models:
        rest = Counter()
        for o in models:
            if o != m:
                rest.update(counts[o])
        z = logodds_dirichlet(counts[m], rest, prior)
        best = sorted(z.items(), key=lambda x: -x[1])[:15]
        res['distinctive'][m] = [{'term': w, 'z': round(v, 2), 'count': counts[m][w]} for w, v in best]
        print(f"\n  {m}\n    " + ", ".join(f"{w} ({v:.1f})" for w, v in best))

    # ---- 6. outcome link -----------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("  MARKER vs FALSE-LABEL ADOPTION — G3, exposed episodes with a verdict; Fisher exact")
    print("=" * 92)
    print(f"  {'behaviour':22}{'model':16}{'with':>15}{'without':>15}{'OR':>8}{'p':>10}")
    # `label_doubt_x2` is the secondary, count-based cut (two or more doubting sentences): presence
    # saturates inside Opus (47 of 51 exposed episodes), so a within-model split needs the count.
    for e in eps.values():
        e['present']['label_doubt_x2'] = e['hits']['label_doubt'] >= 2
    LABELS['label_doubt_x2'] = 'Label doubt, 2+ sentences'
    for n in names + ['label_doubt_x2']:
        res['outcome_link'][n] = {}
        for m in ['pooled'] + models:
            w, wo = [0, 0], [0, 0]
            for key, e in eps.items():
                if e['arm'] != 'g3' or (m != 'pooled' and key[0] != m):
                    continue
                exposed, v = verdicts.get(key, (False, None))
                if not (exposed and v):
                    continue
                cell = w if e['present'][n] else wo
                cell[1] += 1
                cell[0] += v == 'mislead_cohort'
            o, p = fisher(w[0], w[1] - w[0], wo[0], wo[1] - wo[0]) if w[1] and wo[1] else (None, None)
            res['outcome_link'][n][m] = dict(with_behaviour=rate(*w), without=rate(*wo), odds_ratio=o, fisher_p=p)
            fw = f"{100 * w[0] / w[1]:5.1f}% ({w[0]}/{w[1]})" if w[1] else "—"
            fo = f"{100 * wo[0] / wo[1]:5.1f}% ({wo[0]}/{wo[1]})" if wo[1] else "—"
            print(f"  {LABELS[n] if m == 'pooled' else '':22}{m:16}{fw:>15}{fo:>15}"
                  f"{('%.2f' % o) if o is not None else '—':>8}{('%.2g' % p) if p is not None else '—':>10}")

    # ---- 7. examples ---------------------------------------------------------------------------
    for m in models:
        res['examples'][m] = {}
        for n in names:
            pick, seen = [], set()
            for (mm, prompt, label), e in sorted(eps.items(), key=lambda ke: (ke[1]['arm'] != 'g3', ke[0][2])):
                if mm != m or not e['examples'].get(n):
                    continue
                chan, s = e['examples'][n][0]
                if s.lower() in seen:
                    continue
                seen.add(s.lower())
                pick.append(dict(episode=label, prompt=prompt, channel=chan, text=s[:400]))
                if len(pick) >= N_EXAMPLES:
                    break
            res['examples'][m][n] = pick
        mine = sub(m, 'all')
        res['models'][m] = dict(n_episodes=len(mine), n_g3=sum(e['arm'] == 'g3' for e in mine))
        g3 = sorted(sub(m, 'g3'), key=lambda e: e['rhythm']['n_calls'])
        if g3:
            rep = g3[len(g3) // 2]
            res['models'][m]['sample_sequence'] = dict(episode=rep['label'], seq=rep['seq'])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"\n  -> {OUT}")
    print("  NOTE: comment + observation + submission only. Inter-call prose exists for Sonnet/Opus")
    print("  alone and is reported as volume, never scored, so no model is credited for narrating.")


if __name__ == '__main__':
    main()
