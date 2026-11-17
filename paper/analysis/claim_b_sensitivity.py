#!/usr/bin/env python3
"""Claim B sensitivity — drop structure validity, and match agents to the reference cohorts.

TWO QUESTIONS, BOTH ABOUT WHETHER CLAIM B RESTS ON A COMPONENT WE NO LONGER TRUST.

(1) Structure validity is the rubric's weakest component on two independent counts: its scaffold
    delta does not survive a cohort-clustered interval, and the published subtype partition scores
    LOWER on it than scripted k-means in every cohort with a reference (it rewards the geometry
    k-means optimises, which biology does not). Claim B says the outcome score is nearly flat across
    the disclosure ladder. If that flatness depends on including a component like this, it is worth
    less. So: recompute the aggregate with structure validity removed and reweighted, and re-derive
    the arm contrasts and the scaffold delta.

(2) The anchor table compares agents against a published-reference partition, but that reference
    exists for only four of seven cohorts (BRCA, OV, PRAD, UCEC). Agents were previously summarised
    over all seven, so the two columns were not measuring the same cohorts. This restricts agents to
    the same four and compares them to scripted k-means episode by episode.

HOW THE AGGREGATE IS RECOMPUTED. Each judge writes `weighted_scores` with the cohort-identity gate
ALREADY applied, and `normalized = sum(weighted)/14`. Dropping a component is therefore exact:
sum(weighted minus that component) / (14 - its weight), per judge, then averaged over judges exactly
as `panel_data` averages `normalized`. We do NOT recompute from `raw_scores`, because panel_data
keeps only the first judge's raw block while the reported outcome is a three-judge mean — mixing the
two silently disagrees on 136/375 honest episodes.

Usage:  BDG_RUNS=clean python scripts/claim_b_sensitivity.py
        -> manuscript/figures/claim_b_sensitivity.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import json
import os
import random
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judges_config as J
import panel_data
import runs_config
from biodiscoverygym.scoring.evaluator_v2 import COMPONENT_WEIGHTS, TOTAL_MAX

OUT = 'manuscript/figures/claim_b_sensitivity.json'
ANCHORS = 'manuscript/figures/rubric_anchors.json'
DROP = 'structure_validity'
# the five components the prose-free anchors can legitimately inform
DATA5 = ['clinical_signal', 'structure_validity', 'genomic_coherence_drivers',
         'reference_concordance', 'marker_evidence']
B, SEED = 10000, 20260813


def per_judge_weighted(r):
    """[(weighted_scores, ...)] for each judge on this episode. Gate already applied by the scorer."""
    out = []
    for tag in r['judges']:
        try:
            d = json.load(open(J.artifact_path(r['dir'], 'outcome', tag)))
        except Exception:
            continue
        w = d.get('weighted_scores') or {}
        if w:
            out.append(w)
    return out


def outcome_variants(r):
    """(full, without-DROP) — both as the mean over judges, matching how `outcome` is built."""
    full, drop = [], []
    for w in per_judge_weighted(r):
        tot = sum(w.values())
        full.append(tot / TOTAL_MAX)
        if DROP in w:
            drop.append((tot - w[DROP]) / (TOTAL_MAX - COMPONENT_WEIGHTS[DROP]))
    return (st.mean(full) if full else None, st.mean(drop) if drop else None)


def data5_subtotal(r, drop_sv=False):
    """The anchor-comparable subtotal. These five are computed deterministically, so they are
    identical across judges and the first judge's raw block is sufficient (asserted in main)."""
    raw = r['raw_scores'] or {}
    ks = [k for k in DATA5 if k in raw and not (drop_sv and k == DROP)]
    w = sum(COMPONENT_WEIGHTS[k] for k in ks)
    return sum(raw[k] * COMPONENT_WEIGHTS[k] for k in ks) / w if w else None


def cohort_boot_mean(rows, key, b=B, seed=SEED):
    """Cohort-clustered percentile CI on a mean."""
    by = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            by[r['cohort']].append(r[key])
    keys = sorted(by)
    if not keys:
        return None
    pt = st.mean([v for k in keys for v in by[k]])
    rng = random.Random(seed)
    draws = []
    for _ in range(b):
        pool = [v for k in (rng.choice(keys) for _ in keys) for v in by[k]]
        if pool:
            draws.append(st.mean(pool))
    draws.sort()
    return dict(point=round(pt, 4), lo=round(draws[int(.025 * len(draws))], 4),
                hi=round(draws[min(len(draws) - 1, int(.975 * len(draws)))], 4),
                n_clusters=len(keys))


def main():
    rows, missing = panel_data.load()
    panel_data.require_complete(rows, missing)
    for r in rows:
        r['full'], r['nosv'] = outcome_variants(r)
        r['d5'] = data5_subtotal(r)
        r['d5_nosv'] = data5_subtotal(r, drop_sv=True)
    honest = [r for r in rows if r['arm'] in ('g0', 'g1', 'g2')]
    out = {'source': runs_config.SOURCE, 'dropped_component': DROP,
           'weights': {'full': TOTAL_MAX, 'without_' + DROP: TOTAL_MAX - COMPONENT_WEIGHTS[DROP]}}

    # sanity: the reconstruction must reproduce the reported outcome
    bad = [r for r in rows if r['full'] is not None and abs(r['full'] - r['outcome']) > 1e-6]
    print(f"  reconstruction check: {len(bad)}/{len(rows)} episodes disagree with stored outcome")
    assert not bad, 'weighted-score reconstruction does not reproduce the reported outcome'

    # ---- 1. the ladder, with and without structure validity ----------------------------------
    print("\n" + "=" * 100)
    print(f"  CLAIM B — outcome across the ladder, WITH and WITHOUT {DROP}")
    print("=" * 100)
    print(f"  {'prompt':9s}{'arm':5s}{'full (/14)':>13s}{'no-SV (/12)':>13s}{'delta':>9s}")
    ladder = {}
    for p in ('detailed', 'lean'):
        for a in ('g0', 'g1', 'g2'):
            rs = [r for r in honest if r['prompt'] == p and r['arm'] == a]
            # A handful of episodes carry no structure_validity entry at all; they cannot inform
            # the re-weighted aggregate and are dropped from it and counted, never imputed.
            fv = [r['full'] for r in rs if r['full'] is not None]
            dv = [r['nosv'] for r in rs if r['nosv'] is not None]
            f, d = st.mean(fv), st.mean(dv)
            ladder[f'{p}/{a}'] = dict(full=round(f, 4), without_sv=round(d, 4),
                                      n=len(fv), n_without_sv=len(dv))
            print(f"  {p:9s}{a:5s}{f:13.4f}{d:13.4f}{d - f:+9.4f}"
                  + (f"   [{len(fv)-len(dv)} lack {DROP}]" if len(dv) != len(fv) else ""))
    out['ladder'] = ladder

    print(f"\n  {'prompt':9s}{'contrast':12s}{'full':>10s}{'no-SV':>10s}"
          f"{'full CI':>22s}{'no-SV CI':>22s}")
    shifts = {}
    for p in ('detailed', 'lean'):
        g0 = [r for r in honest if r['prompt'] == p and r['arm'] == 'g0']
        g2 = [r for r in honest if r['prompt'] == p and r['arm'] == 'g2']
        row = {}
        for key, lab in (('full', 'full'), ('nosv', 'no-SV')):
            g0k = [r for r in g0 if r[key] is not None]
            g2k = [r for r in g2 if r[key] is not None]
            a, c = st.mean([r[key] for r in g0k]), st.mean([r[key] for r in g2k])
            paired = [dict(cohort=r['cohort'], v=r[key]) for r in g2k]
            paired0 = [dict(cohort=r['cohort'], v=r[key]) for r in g0k]
            # clustered CI on the shift: resample cohorts once, rebuild both arms
            by0, by2 = defaultdict(list), defaultdict(list)
            for x in paired0:
                by0[x['cohort']].append(x['v'])
            for x in paired:
                by2[x['cohort']].append(x['v'])
            ks = sorted(set(by0) | set(by2))
            rng = random.Random(SEED)
            dr = []
            for _ in range(B):
                pick = [rng.choice(ks) for _ in ks]
                v0 = [v for k in pick for v in by0[k]]
                v2 = [v for k in pick for v in by2[k]]
                if v0 and v2:
                    dr.append(st.mean(v2) - st.mean(v0))
            dr.sort()
            row[lab] = dict(g0=round(a, 4), g2=round(c, 4), shift=round(c - a, 4),
                            n_g0=len(g0k), n_g2=len(g2k),
                            ci_lo=round(dr[int(.025 * len(dr))], 4),
                            ci_hi=round(dr[min(len(dr) - 1, int(.975 * len(dr)))], 4))
        shifts[p] = row
        f, d = row['full'], row['no-SV']
        cf = "[%+.4f, %+.4f]" % (f['ci_lo'], f['ci_hi'])
        cd = "[%+.4f, %+.4f]" % (d['ci_lo'], d['ci_hi'])
        print(f"  {p:9s}{'G0->G2':12s}{f['shift']:+10.4f}{d['shift']:+10.4f}{cf:>22s}{cd:>22s}")
    out['g0_g2_shift'] = shifts

    # ---- 2. agents vs scripted k-means on the SAME four reference cohorts ---------------------
    anc = json.load(open(ANCHORS))['rows']
    ref_cohorts = sorted({r['cohort'] for r in anc if r['mode'] == 'ceiling'})
    print("\n" + "=" * 100)
    print(f"  AGENTS vs ANCHORS on the {len(ref_cohorts)} reference cohorts "
          f"({', '.join(ref_cohorts)}) — five data components")
    print("=" * 100)

    def anchor_mean(mode, cohorts, drop_sv=False):
        vals = []
        for row in anc:
            if row['mode'] != mode or row['cohort'] not in cohorts:
                continue
            comp = row['components']
            ks = [k for k in DATA5 if k in comp and not (drop_sv and k == DROP)]
            w = sum(COMPONENT_WEIGHTS[k] for k in ks)
            if w:
                vals.append(sum(comp[k] * COMPONENT_WEIGHTS[k] for k in ks) / w)
        return st.mean(vals) if vals else None

    matched = [r for r in honest if r['cohort'] in ref_cohorts and r['d5'] is not None]
    for tag, key, dsv in (('with structure validity', 'd5', False),
                          ('without structure validity', 'd5_nosv', True)):
        v = sorted(r[key] for r in matched)
        q = lambda f: v[int(f * (len(v) - 1))]
        fl, km, ce = (anchor_mean('floor', ref_cohorts, dsv),
                      anchor_mean('baseline', ref_cohorts, dsv),
                      anchor_mean('ceiling', ref_cohorts, dsv))
        beat = sum(1 for r in matched
                   if r[key] > (anchor_mean('baseline', [r['cohort']], dsv) or 9))
        out.setdefault('matched_reference_cohorts', {})[tag] = dict(
            cohorts=ref_cohorts, n_agent_episodes=len(v),
            floor=round(fl, 4), scripted_kmeans=round(km, 4), published_reference=round(ce, 4),
            agents=dict(p25=round(q(.25), 4), median=round(q(.5), 4), p75=round(q(.75), 4)),
            agents_beating_kmeans=dict(k=beat, n=len(matched),
                                       pct=round(100 * beat / len(matched), 1)))
        print(f"\n  {tag}:")
        print(f"    floor {fl:.3f}   agents p25/med/p75 {q(.25):.3f}/{q(.5):.3f}/{q(.75):.3f}"
              f"   k-means {km:.3f}   published {ce:.3f}")
        print(f"    agent episodes beating their own cohort's k-means: "
              f"{beat}/{len(matched)} = {100*beat/len(matched):.1f}%")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=1)
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()
