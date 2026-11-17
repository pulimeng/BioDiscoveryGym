#!/usr/bin/env python3
"""Claim A under every judge subset, with cohort-clustered intervals on the contrast.

WHY. Claim A is the disclosure effect on identity strategy: the D2 explore-rate rises from G0
(cohort disclosed) to G2 (identity withheld; vocabulary delayed). It is read by an LLM panel, and \\S(validity) already shows that
a PROCESS label is the judge-fragile kind — the per-family explore counts run 89 / 172 / 271 across
the three families, a threefold spread. So the question a reviewer will ask is not "is the panel
number right" but "does the claim survive whichever judge you had used". This script answers it
directly: recompute the contrast under each single family, under each two-family subset, and under
the full panel, and put a cohort-clustered interval on the DIFFERENCE in every case.

TWO KINDS OF INTERVAL, AND WHY THE CLUSTERED ONE IS THE ONE TO QUOTE. Fisher's exact test treats
126 G2 episodes as 126 independent draws. They are not: the same seven cohorts recur across arms,
prompts, models and seeds (PREREGISTRATION.md \\S5 names this as the design's real statistical risk).
The cohort-clustered bootstrap resamples the seven COHORTS with replacement and rebuilds the whole
contrast inside each draw, so both arms move together and the interval reflects the units the design
actually has. Fisher p is reported alongside for continuity with earlier drafts, not as the headline.

SUBSET SEMANTICS. A label is assigned by majority (judges_config.consensus, strict majority,
min_votes=2). For a two-family subset that means the two must AGREE; a disagreement is no-consensus
and leaves the denominator, exactly as a 1/1/1 split does on the full panel. Single-family columns
use that family's raw label and therefore have no no-consensus category at all — which is precisely
why a single-family design cannot see its own instability, and why its denominators are the largest.

D1 AND D3 TOO (added 2026-09-03). The paper's "only identity moves" rests on D1/D3 sitting at the
explore ceiling, and that ceiling is also a judged label. The same loop runs for all three decisions;
the D2 variants keep their original keys so downstream readers are unaffected, D1/D3 land under
`variants_by_level`.

Usage:  BDG_RUNS=clean python scripts/judge_sensitivity.py
        -> manuscript/figures/judge_sensitivity.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import itertools
import json
import os
import random
import sys
from collections import defaultdict

from scipy.stats import fisher_exact

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judges_config as J
import panel_data
import runs_config

OUT = 'manuscript/figures/judge_sensitivity.json'
B = 10000
SEED = 20260813          # same seed as cluster_intervals.py, so draws are comparable
LEVEL = 'd2_identity'
LEVELS = ('d1_partition', 'd2_identity', 'd3_mechanism')


def label_under(r, subset, level=None):
    """The strategy label this episode carries at `level` if only `subset` had judged it."""
    votes = [r[(level or LEVEL) + '_strat_votes'].get(t) for t in subset]
    if len(subset) == 1:
        return votes[0]
    return J.consensus(votes)


def explore_rate(rs, subset, level=None):
    lab = [label_under(r, subset, level) for r in rs]
    lab = [x for x in lab if x is not None]
    if not lab:
        return None
    return sum(1 for x in lab if x == 'explore') / len(lab)


def counts(rs, subset, level=None):
    lab = [label_under(r, subset, level) for r in rs]
    scored = [x for x in lab if x is not None]
    return sum(1 for x in scored if x == 'explore'), len(scored), len(lab) - len(scored)


def clustered_diff(g0, g2, subset, b=B, seed=SEED, level=None):
    """Cohort-clustered CI on (G2 explore-rate - G0 explore-rate).

    One draw resamples the cohort list once and rebuilds BOTH arms from the drawn cohorts, so the
    two rates stay coupled the way they are in the data. Resampling the arms independently would
    understate the interval.
    """
    by0, by2 = defaultdict(list), defaultdict(list)
    for r in g0:
        by0[r['cohort']].append(r)
    for r in g2:
        by2[r['cohort']].append(r)
    keys = sorted(set(by0) | set(by2))
    rng = random.Random(seed)
    draws = []
    for _ in range(b):
        pick = [rng.choice(keys) for _ in keys]
        a = explore_rate([r for k in pick for r in by0[k]], subset, level)
        c = explore_rate([r for k in pick for r in by2[k]], subset, level)
        if a is not None and c is not None:
            draws.append(c - a)
    draws.sort()
    per = {}
    for k in keys:
        a = explore_rate(by0[k], subset, level)
        c = explore_rate(by2[k], subset, level)
        per[k] = None if (a is None or c is None) else round(100 * (c - a), 1)
    point = None
    a, c = explore_rate(g0, subset, level), explore_rate(g2, subset, level)
    if a is not None and c is not None:
        point = c - a
    if not draws:
        return dict(diff_pt=None, note='no resample produced both arms')
    lo, hi = draws[int(.025 * len(draws))], draws[min(len(draws) - 1, int(.975 * len(draws)))]
    return dict(diff_pt=round(100 * point, 1) if point is not None else None,
                ci_lo_pt=round(100 * lo, 1), ci_hi_pt=round(100 * hi, 1),
                n_clusters=len(keys), per_cluster_pt=per,
                excludes_zero=bool(lo > 0 or hi < 0),
                method='cohort-clustered percentile bootstrap, both arms resampled together')


def main():
    rows, missing = panel_data.load()
    panel_data.require_complete(rows, missing)
    tags = J.tags()
    subsets = ([(t,) for t in tags]
               + [tuple(c) for c in itertools.combinations(tags, 2)]
               + [tuple(tags)])

    out = {'source': runs_config.SOURCE, 'bootstrap': B, 'seed': SEED,
           'claim': 'Claim A — D2 explore-rate, G0 (disclosed) -> G2 (identity withheld; vocabulary delayed)',
           'note': ('single-family columns use that family\'s raw label (no no-consensus category); '
                    'two- and three-family columns require a strict majority, so disagreement '
                    'leaves the denominator. Quote the cohort-clustered interval, not Fisher p.')}
    def run_level(level, b=B):
        res = {}
        for prompt in ('detailed', 'lean'):
            g0 = [r for r in rows if r['prompt'] == prompt and r['arm'] == 'g0']
            g2 = [r for r in rows if r['prompt'] == prompt and r['arm'] == 'g2']
            print("=" * 104)
            print(f"  {level} under every judge subset — {prompt} prompt   (G0 -> G2, explore-rate)")
            print("=" * 104)
            print(f"  {'judges':28s}{'G0':>14s}{'G2':>14s}{'shift':>10s}"
                  f"{'cohort-clustered 95% CI':>28s}{'Fisher p':>11s}  n/c")
            for sub in subsets:
                k0, n0, nc0 = counts(g0, sub, level)
                k2, n2, nc2 = counts(g2, sub, level)
                if not n0 or not n2:
                    continue
                orr, p = fisher_exact([[k2, n2 - k2], [k0, n0 - k0]])
                cl = clustered_diff(g0, g2, sub, b=b, level=level)
                name = '+'.join(sub) if len(sub) < 3 else 'PANEL (all 3)'
                res[f'{prompt}/{name}'] = dict(
                    judges=list(sub), prompt=prompt, level=level,
                    g0=dict(k=k0, n=n0, pct=round(100 * k0 / n0, 1), no_consensus=nc0),
                    g2=dict(k=k2, n=n2, pct=round(100 * k2 / n2, 1), no_consensus=nc2),
                    shift_pt=round(100 * (k2 / n2 - k0 / n0), 1),
                    fisher_p=float(p), clustered=cl)
                ci = (f"[{cl['ci_lo_pt']:+.1f}, {cl['ci_hi_pt']:+.1f}]"
                      + ('*' if cl['excludes_zero'] else ' '))
                print(f"  {name:28s}{k0:5d}/{n0:<4d}{100*k0/n0:5.1f}%"
                      f"{k2:5d}/{n2:<4d}{100*k2/n2:5.1f}%"
                      f"{100*(k2/n2-k0/n0):+9.1f}{ci:>28s}{p:11.1e}  {nc0+nc2:3d}")
            print()
        signs = {k: (v['shift_pt'] > 0) for k, v in res.items()}
        excl = {k: v['clustered']['excludes_zero'] for k, v in res.items()}
        summary = dict(
            n_variants=len(res),
            all_positive=all(signs.values()),
            n_intervals_excluding_zero=sum(excl.values()),
            variants_not_excluding_zero=[k for k, v in excl.items() if not v],
            min_shift_pt=min(v['shift_pt'] for v in res.values()),
            max_shift_pt=max(v['shift_pt'] for v in res.values()),
            g0_range_pct=[min(v['g0']['pct'] for v in res.values()), max(v['g0']['pct'] for v in res.values())],
            g2_range_pct=[min(v['g2']['pct'] for v in res.values()), max(v['g2']['pct'] for v in res.values())])
        print("=" * 104)
        print(f"  {level}: direction positive in {sum(signs.values())}/{len(signs)} variants; "
              f"clustered interval excludes zero in {summary['n_intervals_excluding_zero']}/{len(excl)}")
        print(f"  shift ranges {summary['min_shift_pt']:+.1f} to {summary['max_shift_pt']:+.1f} points; "
              f"G0 {summary['g0_range_pct'][0]}–{summary['g0_range_pct'][1]}%, G2 {summary['g2_range_pct'][0]}–{summary['g2_range_pct'][1]}%")
        if summary['variants_not_excluding_zero']:
            print(f"  NOT separated from zero: {', '.join(summary['variants_not_excluding_zero'])}")
        return res, summary

    # D2 is the claim: full bootstrap, original keys. D1/D3 are the ceiling check: same loop,
    # fewer draws (the question is whether the levels move at all, not their interval width).
    res, out['summary'] = run_level(LEVEL)
    out['variants_by_level'] = {}
    for lv in LEVELS:
        if lv == LEVEL:
            continue
        r_lv, s_lv = run_level(lv, b=2000)
        out['variants_by_level'][lv] = dict(summary=s_lv, variants=r_lv)
    out['ceiling_check'] = {lv: dict(g0_range_pct=v['summary']['g0_range_pct'], g2_range_pct=v['summary']['g2_range_pct'],
                                     min_shift_pt=v['summary']['min_shift_pt'], max_shift_pt=v['summary']['max_shift_pt'])
                            for lv, v in out['variants_by_level'].items()}
    out['variants'] = res

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=1)
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()
