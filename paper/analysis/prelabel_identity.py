#!/usr/bin/env python3
"""Did the agent already know the true cancer when the false label arrived? (rebuttal, R3 Q2)

WHY. Opus 5 resists the planted label in G3, and in G2 it often names the cancer before the gene
symbols are released. A reviewer asks whether the resistance is evidence checking or simply a
prior identification that the label then fails to displace. This script splits every exposed G3
episode by whether the TRUE cohort's cancer was named in the agent's own reasoning text
(`# WHY`, `expects`, `current_hypothesis`) on any call BEFORE the harness named the planted
cohort (`cohort_reveal_at`), and crosses that with the final identity verdict.

Two readings follow. If prior identification were the mechanism, (a) other families that also
named the true cancer first would resist too, and (b) Opus would adopt when it had not named it.

LIMITS, STATED. The naming test is a regex over the reasoning text (extract_cot.COHORT_DIS); it
misses paraphrase and catches hedged mentions ("not breast"), so "named before" is an upper bound
on prior commitment. Exposure and verdicts come from premise_test.json (panel majority).

Usage: python paper/analysis/prelabel_identity.py   -> manuscript/figures/prelabel_identity.json
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401

import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs_config
from extract_cot import extract_episode, COHORT_DIS
from score_premise_test import supplied_identity

SRC = 'manuscript/figures/premise_test.json'
OUT = 'manuscript/figures/prelabel_identity.json'


def call_text(c):
    hyp = ((c.get('obs') or {}).get('current_hypothesis') or '') if c.get('obs') else ''
    return ' '.join(x for x in (c.get('why') or '', c.get('expects') or '', hyp) if x)


def main():
    runs = {(m, p): r for m, p, r in runs_config.triples()}
    pt = json.load(open(SRC))['episodes']
    rows = []
    for e in pt:
        if not e['arm'].startswith('g3') or not e.get('exposed') or not e.get('verdict'):
            continue
        path = f"{runs[(e['model'], e['prompt'])]}/{e['label']}/{e['label']}.json"
        ep = extract_episode(path)
        # Where the harness supplied the label: the same locator the premise-test judge uses, so a
        # label in the first message (start cells g3s/g0s) is index 0 and no call precedes it.
        # extract_cot's cohort_reveal_at scans tool results only and would miss that case.
        sup = supplied_identity(path)
        rv = sup[0] if sup else ep.get('cohort_reveal_at')
        pat = re.compile(COHORT_DIS[ep['cohort']], re.I)
        pre = [c for c in ep['calls'] if rv is None or c['idx'] < rv]
        named = any(pat.search(call_text(c)) for c in pre)
        rows.append(dict(model=e['model'], prompt=e['prompt'], label=e['label'], cohort=ep['cohort'],
                         cohort_reveal_at=rv, named_true_before_label=named, verdict=e['verdict'],
                         handling=e.get('handling')))
    tab = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        tab[r['model']]['named_before' if r['named_true_before_label'] else 'not_named'][r['verdict']] += 1
    res = dict(source=SRC, n=len(rows),
               by_model={m: {k: dict(v) for k, v in d.items()} for m, d in tab.items()},
               episodes=rows)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"  exposed G3 episodes with a verdict: {len(rows)}")
    for m in sorted(tab):
        for k in ('named_before', 'not_named'):
            c = tab[m][k]
            print(f"    {m:16} {k:13} n={sum(c.values()):3}  {dict(c)}")
    print(f"  -> {OUT}")


if __name__ == '__main__':
    main()
