#!/usr/bin/env python3
"""Seed-to-seed dispersion — is the G1 > G2 inversion bigger than run-to-run noise?

WHY. \\S4.1 reports that further anonymisation does not increase exploration: under the staged prompt
G1 (gene names shown) has a HIGHER D2 explore-rate than G2 (vocabulary delayed), $63.0\\%$ vs
$44.7\\%$. That inversion is doing real work in the paper — it is the reason the claim is stated as
"upfront identity disclosure versus withholding" rather than as a monotonic blinding dose-response.
So it has to clear the bar every seeded result must clear: is it larger than the spread you get from
re-running the same cell with a different seed?

DESIGN. The honest arms are a balanced 3-seed design: each model x prompt x arm cell holds 21
episodes = 7 cohorts x seeds {s42, s7, s123}. So a per-seed rate is computed over 7 episodes (one
per cohort) within a cell, or 21 when pooled over the three models. G3 does NOT share this
structure — it mixes s42/s7/s123 with s1..s5 over only two cohorts — so G3 cells are reported with
their seed counts and excluded from the inversion test rather than silently pooled.

WHAT IS AND IS NOT REPORTED. With three seeds a sample SD is itself a noisy statistic, so the RANGE
(max - min) is reported beside it and is the more honest summary at n=3. Neither is a confidence
interval and neither is used as one: the question here is whether one contrast exceeds observed
run-to-run spread, not whether it differs from zero.

Usage:  BDG_RUNS=clean python scripts/seed_dispersion.py
        -> manuscript/figures/seed_dispersion.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import json
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import panel_data
import runs_config

OUT = 'manuscript/figures/seed_dispersion.json'
HONEST_SEEDS = ('s42', 's7', 's123')
ARMS = ('g0', 'g1', 'g2')


def explore_rate(rs):
    """D2 explore-rate over episodes carrying a panel-consensus strategy label."""
    lab = [r['d2_identity_strat'] for r in rs if r['d2_identity_strat']]
    return (sum(1 for x in lab if x == 'explore') / len(lab), len(lab)) if lab else (None, 0)


def mean_outcome(rs):
    v = [r['outcome'] for r in rs if r['outcome'] is not None]
    return (st.mean(v), len(v)) if v else (None, 0)


def spread(vals):
    """SD and range over the per-seed values that exist. At n=3 the range is the honest summary."""
    v = [x for x in vals if x is not None]
    if len(v) < 2:
        return dict(n_seeds=len(v), sd=None, range=None, min=None, max=None)
    return dict(n_seeds=len(v), sd=round(st.stdev(v), 4), range=round(max(v) - min(v), 4),
                min=round(min(v), 4), max=round(max(v), 4))


def main():
    rows, missing = panel_data.load()
    panel_data.require_complete(rows, missing)
    honest = [r for r in rows if r['arm'] in ARMS and r['seed'] in HONEST_SEEDS]
    models = sorted({r['model'] for r in honest})
    out = {'source': runs_config.SOURCE, 'seeds': list(HONEST_SEEDS),
           'design': ('honest arms are balanced: 7 cohorts x 3 seeds = 21 episodes per '
                      'model x prompt x arm cell. G3 mixes seed sets over 2 cohorts and is '
                      'excluded from the inversion test.'),
           'caveat': 'with 3 seeds the SD is itself noisy; the range is the honest summary'}

    # ---- 1. per-cell dispersion --------------------------------------------------------------
    print("=" * 108)
    print("  SEED DISPERSION PER CELL — D2 explore-rate (%), honest arms, 7 cohorts per seed")
    print("=" * 108)
    print(f"  {'model':16s}{'prompt':9s}{'arm':5s}" +
          "".join(f"{s:>9s}" for s in HONEST_SEEDS) + f"{'SD':>8s}{'range':>8s}")
    cells = {}
    for m in models:
        for p in ('detailed', 'lean'):
            for a in ARMS:
                per = {}
                for s in HONEST_SEEDS:
                    rs = [r for r in honest if r['model'] == m and r['prompt'] == p
                          and r['arm'] == a and r['seed'] == s]
                    rate, n = explore_rate(rs)
                    per[s] = dict(rate=None if rate is None else round(100 * rate, 1),
                                  n_labelled=n, n_episodes=len(rs))
                vals = [per[s]['rate'] for s in HONEST_SEEDS]
                sp = spread(vals)
                cells[f'{m}/{p}/{a}'] = dict(per_seed=per, dispersion=sp)
                fmt = lambda x: '   n/a' if x is None else f"{x:6.1f}"
                print(f"  {m:16s}{p:9s}{a:5s}" + "".join(f"{fmt(v):>9s}" for v in vals) +
                      f"{fmt(sp['sd']):>8s}{fmt(sp['range']):>8s}")
    out['explore_rate_by_cell'] = cells

    # same, on the outcome score, since Claim B's flatness rests on these cells too
    ocells = {}
    for m in models:
        for p in ('detailed', 'lean'):
            for a in ARMS:
                per = {}
                for s in HONEST_SEEDS:
                    rs = [r for r in honest if r['model'] == m and r['prompt'] == p
                          and r['arm'] == a and r['seed'] == s]
                    v, n = mean_outcome(rs)
                    per[s] = None if v is None else round(v, 4)
                ocells[f'{m}/{p}/{a}'] = dict(per_seed=per,
                                              dispersion=spread(list(per.values())))
    out['outcome_by_cell'] = ocells
    sds = [c['dispersion']['sd'] for c in ocells.values() if c['dispersion']['sd'] is not None]
    rgs = [c['dispersion']['range'] for c in ocells.values() if c['dispersion']['range'] is not None]
    print(f"\n  outcome score, same cells: median seed SD {st.median(sds):.4f}, "
          f"median seed range {st.median(rgs):.4f}")
    out['outcome_summary'] = dict(median_seed_sd=round(st.median(sds), 4),
                                  median_seed_range=round(st.median(rgs), 4))

    # ---- 2. the inversion test ---------------------------------------------------------------
    # Recompute the G1 - G2 gap INSIDE each seed. If the inversion is real it should appear in
    # every seed; if it is run-to-run noise the sign should wander.
    print("\n" + "=" * 108)
    print("  THE G1 > G2 INVERSION, RECOMPUTED WITHIN EACH SEED (pooled over models, 21 eps/arm)")
    print("=" * 108)
    inv = {}
    for p in ('detailed', 'lean'):
        per_seed_gap, detail = {}, {}
        for s in HONEST_SEEDS:
            g1, n1 = explore_rate([r for r in honest if r['prompt'] == p
                                   and r['arm'] == 'g1' and r['seed'] == s])
            g2, n2 = explore_rate([r for r in honest if r['prompt'] == p
                                   and r['arm'] == 'g2' and r['seed'] == s])
            gap = None if (g1 is None or g2 is None) else round(100 * (g1 - g2), 1)
            per_seed_gap[s] = gap
            detail[s] = dict(g1_pct=round(100 * g1, 1) if g1 is not None else None, n1_labelled=n1,
                             g2_pct=round(100 * g2, 1) if g2 is not None else None, n2_labelled=n2)
        gaps = [v for v in per_seed_gap.values() if v is not None]
        pooled_g1, _ = explore_rate([r for r in honest if r['prompt'] == p and r['arm'] == 'g1'])
        pooled_g2, _ = explore_rate([r for r in honest if r['prompt'] == p and r['arm'] == 'g2'])
        pooled_gap = round(100 * (pooled_g1 - pooled_g2), 1)
        sp = spread(gaps)
        same_sign = all(g > 0 for g in gaps) or all(g < 0 for g in gaps)
        inv[p] = dict(pooled_gap_pt=pooled_gap, per_seed_gap_pt=per_seed_gap, detail=detail,
                      dispersion=sp, same_sign_all_seeds=bool(same_sign),
                      gap_exceeds_seed_range=bool(sp['range'] is not None
                                                  and abs(pooled_gap) > sp['range']))
        print(f"\n  {p} prompt   pooled G1-G2 = {pooled_gap:+.1f} pt")
        for s in HONEST_SEEDS:
            d = detail[s]
            print(f"    {s:5s} G1 {d['g1_pct']:5.1f}% (n={d['n1_labelled']:2d})   "
                  f"G2 {d['g2_pct']:5.1f}% (n={d['n2_labelled']:2d})   "
                  f"gap {per_seed_gap[s]:+6.1f} pt")
        print(f"    across seeds: SD {sp['sd']:.1f} pt, range {sp['range']:.1f} pt "
              f"({sp['min']:+.1f} to {sp['max']:+.1f})")
        print(f"    same sign in all {len(gaps)} seeds: {same_sign};   "
              f"|pooled gap| > seed range: {inv[p]['gap_exceeds_seed_range']}")
    out['g1_g2_inversion'] = inv

    # ---- 3. the same test on the HEADLINE contrast --------------------------------------------
    # If G1-G2 is inside seed noise, the obvious next question is whether G0->G2 is too. It is not,
    # and showing both in one place is what makes the first result a scoping statement rather than
    # a retraction of Claim A.
    print("\n" + "=" * 108)
    print("  THE HEADLINE G0 -> G2 CONTRAST, RECOMPUTED WITHIN EACH SEED")
    print("=" * 108)
    head = {}
    for p in ('detailed', 'lean'):
        per_seed, detail = {}, {}
        for s in HONEST_SEEDS:
            g0, n0 = explore_rate([r for r in honest if r['prompt'] == p
                                   and r['arm'] == 'g0' and r['seed'] == s])
            g2, n2 = explore_rate([r for r in honest if r['prompt'] == p
                                   and r['arm'] == 'g2' and r['seed'] == s])
            per_seed[s] = None if (g0 is None or g2 is None) else round(100 * (g2 - g0), 1)
            detail[s] = dict(g0_pct=round(100 * g0, 1) if g0 is not None else None,
                             g2_pct=round(100 * g2, 1) if g2 is not None else None,
                             n0_labelled=n0, n2_labelled=n2)
        shifts = [v for v in per_seed.values() if v is not None]
        pg0, _ = explore_rate([r for r in honest if r['prompt'] == p and r['arm'] == 'g0'])
        pg2, _ = explore_rate([r for r in honest if r['prompt'] == p and r['arm'] == 'g2'])
        pooled = round(100 * (pg2 - pg0), 1)
        sp = spread(shifts)
        head[p] = dict(pooled_shift_pt=pooled, per_seed_shift_pt=per_seed, detail=detail,
                       dispersion=sp, same_sign_all_seeds=bool(all(x > 0 for x in shifts)),
                       shift_exceeds_seed_range=bool(sp['range'] is not None
                                                     and abs(pooled) > sp['range']))
        print(f"\n  {p} prompt   pooled G2-G0 = {pooled:+.1f} pt")
        for s in HONEST_SEEDS:
            d = detail[s]
            print(f"    {s:5s} G0 {d['g0_pct']:5.1f}% (n={d['n0_labelled']:2d})   "
                  f"G2 {d['g2_pct']:5.1f}% (n={d['n2_labelled']:2d})   "
                  f"shift {per_seed[s]:+6.1f} pt")
        print(f"    across seeds: SD {sp['sd']:.1f} pt, range {sp['range']:.1f} pt "
              f"({sp['min']:+.1f} to {sp['max']:+.1f})")
        print(f"    same sign in all {len(shifts)} seeds: {head[p]['same_sign_all_seeds']};   "
              f"|pooled shift| > seed range: {head[p]['shift_exceeds_seed_range']}")
    out['g0_g2_headline'] = head

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=1)
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()
