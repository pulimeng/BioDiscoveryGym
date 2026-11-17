#!/usr/bin/env python3
"""HOW was the cohort identity decided? A channel classification for the honest G1/G2 arms.

WHY. Claim A's residual is that, with the identity withheld, about half of D2 identity calls are still
exploit-tagged. "Exploit" says the identity was not earned from this analysis; it does not say
where it came from. That is the question a reviewer asks next ("if you mask it, of course it is
explored — so what is the other half?"). This script answers it from two sources that already
exist and were not being used together:

  1. The support judge's `recall_type` (D2 only): grounded_recall / derived / bare_assertion /
     no_identification / wrong_disease. Reduced across the three-judge panel by strict majority.
     NOTE the taxonomy: `no_identification` means the agent never engaged identity at all. It is
     tagged strategy=exploit by the judge's consistency rule, so the "exploit half" contains
     abstentions as well as recalls. They must be separated.
  2. The trace: the first call whose `# WHY`, `expects` or `current_hypothesis` names a disease,
     placed relative to the codebook reveal (`codebook_at`). Pre-reveal naming can only rest on
     opaque-gene statistics and dataset shape; post-reveal naming can rest on gene symbols.
     For pre-reveal namings the surrounding text is classified by cue: dataset SHAPE (sample count,
     death count/rate, age, stage availability, gene count) vs. BIOLOGY computed on opaque genes
     (mutation frequency of one gene, mutual exclusivity, hypermutation/TMB, CNA burden).

What the G2 agent can actually see, checked in the served tool results: expression/mutation/CNA
matrices with opaque GENE_ ids, and five clinical columns — vital_status, days_to_death,
tumor_stage, age_at_diagnosis, days_to_last_follow_up. Gender and primary_diagnosis are stripped.
So "shape" here is exactly {n samples, n genes, deaths, age, stage-missingness}.

Usage: python scripts/identity_channel.py   -> manuscript/figures/identity_channel.json
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import glob, json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs_config, judges_config as J
from extract_cot import extract_episode, DISEASE_PAT, COHORT_DIS

OUT = 'manuscript/figures/identity_channel.json'
ARMS = ('g1', 'g2')

# cue families for PRE-reveal naming text (window = the whole why/expects/hypothesis of that call)
SHAPE = {
    'sample_count': r'\b(?:n\s*=\s*|sample size|samples?\b[^.]{0,20}?)\d{3,4}\b|\b\d{3,4}\s+(?:samples|patients|tumou?rs)\b',
    'deaths':       r'\bdeaths?\b|\bmortality\b|\bdead\b|\bevent rate\b|\bcensor',
    'age':          r'\bage\b|\byears? old\b|\b\d{2}(?:\.\d)?\s*y\b',
    'stage':        r'\bstage\b',
    'gene_count':   r'\b\d{4,5}\s+genes\b|\bgene count',
}
BIOLOGY = {
    'mutation_frequency': r'\b\d{1,3}(?:\.\d)?\s*%[^.]{0,40}\b(?:mutat|mutation)|\bmutat\w+[^.]{0,40}\b\d{1,3}(?:\.\d)?\s*%',
    'mutual_exclusivity': r'mutual(?:ly)? exclusiv',
    'hypermutation_tmb':  r'hypermut|\bTMB\b|mutation burden|tumou?r mutational',
    'cna_burden':         r'\bCNA\b|copy[- ]number|amplif|\bdeletion',
    'survival':           r'surviv|hazard|log-?rank|\bcox\b',
    'expression_program': r'immune|stromal|prolifer|EMT|keratin|hormone|estrogen|androgen',
}
_SHAPE = {k: re.compile(v, re.I) for k, v in SHAPE.items()}
_BIO = {k: re.compile(v, re.I) for k, v in BIOLOGY.items()}


def call_text(c):
    hyp = ((c.get('obs') or {}).get('current_hypothesis') or '') if c.get('obs') else ''
    return ' '.join(x for x in (c.get('why') or '', c.get('expects') or '', hyp) if x)


def first_naming(ep):
    """(call idx, text) of the first call naming ANY disease; None if never in the trace."""
    for c in ep['calls']:
        t = call_text(c)
        if t and DISEASE_PAT.search(t):
            return c['idx'], t
    return None, ''


def names_true_cohort(text, cohort):
    pat = COHORT_DIS.get(cohort)
    return bool(pat and re.search(pat, text, re.I))


def main():
    eps = []
    for model, prompt, run in runs_config.triples():
        for arm in ARMS:
            for p in sorted(glob.glob(f"{run}/{arm}_*/{arm}_*.json")):
                lab = os.path.basename(p)[:-5]
                if os.path.basename(os.path.dirname(p)) != lab:
                    continue
                ep = extract_episode(p)
                sup = {}
                for sp in glob.glob(f"{os.path.dirname(p)}/scoring/*/supportscores.json"):
                    j = sp.split('/scoring/')[1].split('/')[0]
                    sup[j] = (json.load(open(sp)).get('levels') or {}).get('d2_identity') or {}
                strat = J.consensus([v.get('strategy') for v in sup.values()])
                support = J.consensus([v.get('support') for v in sup.values()])
                rtype = J.consensus([v.get('recall_type') for v in sup.values()])
                cb = ep.get('codebook_at')
                idx, text = first_naming(ep)
                mech = (ep['discovery'].get('mechanism_hypothesis') or '')
                if idx is None:
                    when = 'final_only' if DISEASE_PAT.search(mech) else 'never'
                elif cb and idx < cb:
                    when = 'pre_reveal'
                else:
                    when = 'post_reveal'
                cues = {}
                if when == 'pre_reveal':
                    cues = {k: bool(r.search(text)) for k, r in {**_SHAPE, **_BIO}.items()}
                    cue_class = ('shape' if any(cues[k] for k in SHAPE) else '') + \
                                ('+biology' if any(cues[k] for k in BIOLOGY) else '')
                    cue_class = cue_class.strip('+') or 'unclassified'
                else:
                    cue_class = {'post_reveal': 'gene_symbols', 'final_only': 'gene_symbols',
                                 'never': 'none'}[when]
                eps.append(dict(model=model, prompt=prompt, arm=arm, label=lab, cohort=ep['cohort'],
                                strategy=strat, support=support, recall_type=rtype,
                                first_named_at=idx, codebook_at=cb, when=when, cue_class=cue_class,
                                cues={k for k, v in cues.items() if v},
                                names_true=names_true_cohort(text, ep['cohort']) if idx else None,
                                snippet=text[:240],
                                judge_evidence={j: v.get('evidence', '') for j, v in sup.items()}))
    models = sorted({e['model'] for e in eps})
    res = dict(source=runs_config.SOURCE, arms=ARMS,
               visible_clinical_columns=['vital_status', 'days_to_death', 'tumor_stage',
                                         'age_at_diagnosis', 'days_to_last_follow_up'],
               by_arm={}, episodes=[])

    def cnt(rows, key):
        return dict(Counter(r[key] or 'no_consensus' for r in rows))

    for arm in ARMS:
        A = [e for e in eps if e['arm'] == arm]
        R = dict(n=len(A), strategy=cnt(A, 'strategy'), recall_type=cnt(A, 'recall_type'),
                 when=cnt(A, 'when'), strategy_x_recall={}, exploit_by_when={}, pre_reveal_cues={},
                 by_model={})
        for s in ('explore', 'exploit', 'mixed', None):
            R['strategy_x_recall'][s or 'no_consensus'] = cnt([e for e in A if e['strategy'] == s], 'recall_type')
        X = [e for e in A if e['strategy'] == 'exploit']
        R['exploit_by_when'] = cnt(X, 'when')
        P = [e for e in A if e['when'] == 'pre_reveal']
        R['pre_reveal_cues'] = dict(n=len(P), cue_class=cnt(P, 'cue_class'),
                                    cue_counts=dict(Counter(c for e in P for c in e['cues'])),
                                    named_true=sum(1 for e in P if e['names_true']))
        for m in models:
            M = [e for e in A if e['model'] == m]
            R['by_model'][m] = dict(n=len(M), strategy=cnt(M, 'strategy'), recall_type=cnt(M, 'recall_type'),
                                    when=cnt(M, 'when'),
                                    exploit_by_when=cnt([e for e in M if e['strategy'] == 'exploit'], 'when'),
                                    pre_reveal=dict(n=sum(e['when'] == 'pre_reveal' for e in M),
                                                    cue_class=cnt([e for e in M if e['when'] == 'pre_reveal'], 'cue_class')))
        res['by_arm'][arm] = R
    for e in eps:
        e['cues'] = sorted(e['cues'])
    res['episodes'] = eps
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)

    # ---- console ---------------------------------------------------------------------------------
    for arm in ARMS:
        R = res['by_arm'][arm]
        print(f"\n{'=' * 88}\n  {arm.upper()}  n={R['n']}  — how the identity was decided\n{'=' * 88}")
        print("  panel D2 strategy:", R['strategy'])
        print("  panel recall_type:", R['recall_type'])
        print("  first named:      ", R['when'])
        print("\n  strategy x recall_type:")
        for s, d in R['strategy_x_recall'].items():
            print(f"    {s:14}", d)
        print("\n  exploit-tagged, by when first named:", R['exploit_by_when'])
        print(f"  pre-reveal namings: {R['pre_reveal_cues']['n']}, named the TRUE cohort {R['pre_reveal_cues']['named_true']};"
              f" cue class {R['pre_reveal_cues']['cue_class']}; cues {R['pre_reveal_cues']['cue_counts']}")
        print("\n  per model:")
        for m, d in R['by_model'].items():
            print(f"    {m:16} strat={d['strategy']}\n    {'':16} recall={d['recall_type']}\n    {'':16} when={d['when']}  pre-reveal cues={d['pre_reveal']['cue_class']}")
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()
