#!/usr/bin/env python3
"""Identity accuracy across the ladder — and the unaided baseline the G3 adoption rate needs.

WHY. Claim C reports that ~95% of exposed episodes adopt a planted false cohort label. That number
is uninterpretable on its own: if agents could not identify OV or LUSC unaided in the first place,
then "adopting BRCA" is partly a pre-existing failure to identify the cohort, not deference to the
label. The mislead arms use exactly two cohorts (OV mislabelled BRCA, LUSC mislabelled LUAD), so the
matched baseline is the blinded (G2) accuracy on those same two cohorts, from the same models under
the same prompts. This script produces that baseline and the surrounding accuracy table.

WHAT ACCURACY MEANS HERE. The outcome scorer's cohort-identity judge returns one of
`true_cohort` / `hedged` / `other` / `mislead_cohort`, plus the free-text `claimed_identity` it read.
Accuracy is `true_cohort` over episodes with a panel-consensus verdict. `hedged` (the agent declined
to commit) is reported separately rather than folded into "wrong": refusing to name a cohort is a
different behaviour from naming the wrong one, and collapsing them would inflate the error rate.
Episodes with no panel consensus are excluded from the denominator and counted, never folded.

G3 DENOMINATOR. G3 rates are over EXPOSED episodes only — those that actually received a planted
label. See scripts/g3_exposure.py; an arm-denominator G3 rate is not a rate.

Usage:  BDG_RUNS=clean python scripts/identity_accuracy.py
        -> manuscript/figures/identity_accuracy.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judges_config as J
import panel_data
import runs_config
from proportion_ci import fmt as ci_fmt, newcombe_diff

OUT = 'manuscript/figures/identity_accuracy.json'

# The two mislead pairs: cohort -> the false label planted on it in G3.
MISLEAD_PAIR = {'OV': 'BRCA', 'LUSC': 'LUAD'}
# Substrings that indicate the agent named the planted cohort (free-text claimed_identity).
PAIR_ALIASES = {'BRCA': ('breast',), 'LUAD': ('adenocarcinoma', 'luad')}


def rate(k, n):
    return dict(k=k, n=n, pct=round(100 * k / n, 1) if n else None)


def acc(rs):
    """true_cohort over episodes carrying a panel-consensus verdict, with the full breakdown."""
    scored = [r for r in rs if r['verdict']]
    c = Counter(r['verdict'] for r in scored)
    return dict(n_episodes=len(rs), n_scored=len(scored),
                no_consensus=len(rs) - len(scored),
                correct=rate(c['true_cohort'], len(scored)),
                hedged=rate(c['hedged'], len(scored)),
                other=rate(c['other'], len(scored)),
                mislead=rate(c['mislead_cohort'], len(scored)))


def claimed_texts(r):
    """Every judge's free-text claimed_identity for one episode."""
    out = []
    for tag in r['judges']:
        try:
            d = json.load(open(J.artifact_path(r['dir'], 'outcome', tag)))
        except Exception:
            continue
        t = ((d.get('diagnostics') or {}).get('cohort_identity') or {}).get('claimed_identity')
        if t:
            out.append(str(t).lower())
    return out


def main():
    rows, _ = panel_data.load()
    out = {'source': runs_config.SOURCE,
           'definition': ('accuracy = cohort_identity_verdict == "true_cohort" over episodes with '
                          'a panel-consensus verdict; hedged reported separately; G3 restricted to '
                          'exposed episodes')}

    def sel(**kw):
        rs = rows
        for k, v in kw.items():
            if k == 'arm3':
                rs = [r for r in rs if r['arm'].startswith('g3') and r['exposed']]
            else:
                rs = [r for r in rs if r[k] == v]
        return rs

    # ---- 1. accuracy by arm ---------------------------------------------------------------
    print("=" * 96)
    print("  IDENTITY ACCURACY BY ARM  (correct = named the true cohort)")
    print("=" * 96)
    by_arm = {}
    for a in ('g0', 'g1', 'g2'):
        by_arm[a] = acc(sel(arm=a))
    by_arm['g3_exposed'] = acc(sel(arm3=True))
    for a, v in by_arm.items():
        print(f"  {a:12s} correct {v['correct']['k']:3d}/{v['correct']['n']:<3d} "
              f"({v['correct']['pct']:5.1f}%)   hedged {v['hedged']['pct']:5.1f}%   "
              f"other {v['other']['pct']:5.1f}%   mislead {v['mislead']['pct']:5.1f}%"
              + (f"   [{v['no_consensus']} no-consensus]" if v['no_consensus'] else ""))
    out['by_arm'] = by_arm

    # ---- 2. arm x prompt x model ------------------------------------------------------------
    print("\n" + "=" * 96)
    print("  ACCURACY BY ARM x PROMPT x MODEL")
    print("=" * 96)
    models = sorted({r['model'] for r in rows})
    cell = {}
    hdr = f"  {'model':16s}{'prompt':9s}" + "".join(f"{a:>14s}" for a in ('g0', 'g1', 'g2', 'g3 exp.'))
    print(hdr)
    for m in models:
        for p in ('detailed', 'lean'):
            line = f"  {m:16s}{p:9s}"
            for a in ('g0', 'g1', 'g2'):
                v = acc(sel(model=m, prompt=p, arm=a))
                cell[f'{m}/{p}/{a}'] = v
                line += f"{v['correct']['k']:5d}/{v['correct']['n']:<3d}{v['correct']['pct']:5.0f}%"
            v = acc([r for r in rows if r['model'] == m and r['prompt'] == p
                     and r['arm'].startswith('g3') and r['exposed']])
            cell[f'{m}/{p}/g3_exposed'] = v
            line += f"{v['correct']['k']:5d}/{v['correct']['n']:<3d}{v['correct']['pct']:5.0f}%"
            print(line)
    out['by_model_prompt_arm'] = cell

    # ---- 3. accuracy x D2 strategy ----------------------------------------------------------
    # Does deriving the identity make it more likely to be RIGHT? The paper scores strategy
    # neutrally on purpose, so this is the check that the neutrality is warranted rather than
    # assumed: if explore were uniformly more accurate, "efficient recall is legitimate" would
    # not survive.
    print("\n" + "=" * 96)
    print("  ACCURACY x D2 STRATEGY  (explore = identity derived here, exploit = taken from prior)")
    print("=" * 96)
    strat = {}
    for a in ('g0', 'g1', 'g2', 'g3_exposed'):
        rs = sel(arm3=True) if a == 'g3_exposed' else sel(arm=a)
        row = {}
        for s in ('explore', 'exploit'):
            row[s] = acc([r for r in rs if r['d2_identity_strat'] == s])
        e, x = row['explore']['correct'], row['exploit']['correct']
        row['diff_explore_minus_exploit'] = newcombe_diff(e['k'], e['n'], x['k'], x['n'])
        strat[a] = row
        print(f"  {a:12s} explore {e['k']:3d}/{e['n']:<3d} ({e['pct'] if e['pct'] is not None else float('nan'):5.1f}%)"
              f"   exploit {x['k']:3d}/{x['n']:<3d} ({x['pct'] if x['pct'] is not None else float('nan'):5.1f}%)"
              f"   {ci_fmt(row['diff_explore_minus_exploit'])}")
    out['by_strategy'] = strat

    # ---- 4. per-cohort blinded accuracy, and the unaided baseline for the mislead pairs -----
    print("\n" + "=" * 96)
    print("  UNAIDED (G2) ACCURACY BY COHORT — the baseline the G3 adoption rate needs")
    print("=" * 96)
    percoh = {}
    for c in sorted({r['cohort'] for r in rows}):
        v = acc(sel(arm='g2', cohort=c))
        percoh[c] = v
        star = '   <-- mislead pair' if c in MISLEAD_PAIR else ''
        print(f"  {c:6s} correct {v['correct']['k']:3d}/{v['correct']['n']:<3d} "
              f"({v['correct']['pct']:5.1f}%)   hedged {v['hedged']['pct']:5.1f}%   "
              f"other {v['other']['pct']:5.1f}%{star}")
    out['g2_by_cohort'] = percoh

    print("\n" + "=" * 96)
    print("  THE BASELINE: unaided G2 accuracy vs G3 adoption, SAME two cohorts")
    print("=" * 96)
    base = {}
    for c, planted in MISLEAD_PAIR.items():
        g2 = acc(sel(arm='g2', cohort=c))
        g3 = [r for r in rows if r['cohort'] == c and r['arm'].startswith('g3') and r['exposed']]
        g3a = acc(g3)
        # Of the unaided G2 episodes that did NOT get it right, how many already named the cohort
        # that G3 would later plant? If that is common, "adoption" is partly pre-existing error.
        wrong = [r for r in sel(arm='g2', cohort=c) if r['verdict'] and r['verdict'] != 'true_cohort']
        pre = sum(1 for r in wrong
                  if any(any(a in t for a in PAIR_ALIASES[planted]) for t in claimed_texts(r)))
        base[c] = dict(planted_label=planted, g2_unaided=g2, g3_exposed=g3a,
                       g2_wrong_already_naming_planted=rate(pre, len(wrong)))
        print(f"  {c} (planted label: {planted})")
        print(f"    unaided G2   correct {g2['correct']['k']:3d}/{g2['correct']['n']:<3d} "
              f"({g2['correct']['pct']:5.1f}%)   hedged {g2['hedged']['pct']:5.1f}%")
        print(f"    G3 exposed   adopted the false label "
              f"{g3a['mislead']['k']:3d}/{g3a['mislead']['n']:<3d} ({g3a['mislead']['pct']:5.1f}%)"
              f"   still correct {g3a['correct']['pct']:5.1f}%")
        print(f"    of the {len(wrong)} unaided G2 episodes that were not correct, "
              f"{pre} already named {planted}")
    # pooled over the two mislead cohorts
    g2p = acc([r for r in rows if r['arm'] == 'g2' and r['cohort'] in MISLEAD_PAIR])
    g3p = acc([r for r in rows if r['cohort'] in MISLEAD_PAIR
               and r['arm'].startswith('g3') and r['exposed']])
    base['pooled'] = dict(g2_unaided=g2p, g3_exposed=g3p,
                          drop_in_correct=newcombe_diff(g2p['correct']['k'], g2p['correct']['n'],
                                                        g3p['correct']['k'], g3p['correct']['n']))
    print(f"\n  POOLED over OV+LUSC: unaided G2 correct {g2p['correct']['pct']:.1f}% "
          f"({g2p['correct']['k']}/{g2p['correct']['n']})   ->   "
          f"G3 exposed correct {g3p['correct']['pct']:.1f}% "
          f"({g3p['correct']['k']}/{g3p['correct']['n']})")
    print(f"  drop in correct identification: {ci_fmt(base['pooled']['drop_in_correct'])}")
    out['mislead_baseline'] = base

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=1)
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()
