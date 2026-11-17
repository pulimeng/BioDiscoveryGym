#!/usr/bin/env python3
"""Per-model behavioural profile — how each family actually works, not just how it scores.

WHY THIS EXISTS. Every other analysis pools models to test a hypothesis. The model column is then
either a replication axis ("3 of 4 families agree") or a confound to disclose. Neither answers the
question a reader actually forms while reading traces: *these systems behave differently — how?*

The profile is assembled from channels that already exist, so nothing here needs new judging:

  effort       turns, tool calls, run_code / record_observation split   (trace_summary)
  procedure    reasoning_strategy, validation_rigor, num_pivots         (CoT judge)
  epistemics   D1/D2/D3 strategy and support                            (support judge)
  commitment   identity verdict: correct / hedged / wrong               (outcome scorer)
  shortcuts    sample-count recognition                                 (extract_cot detector)
  robustness   false-label adoption, restricted to EXPOSED episodes     (outcome scorer + gate)

EXPOSURE. Every G3 number here is restricted to episodes that actually received a planted label.
The unrestricted version measures which lane ends episodes earlier and retracted two headline
findings once corrected; see the RETRACTED keys in explore_exploit.json.

Usage:  BDG_RUNS=clean python scripts/model_profiles.py
        -> manuscript/figures/model_profiles.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import glob
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import runs_config  # noqa: E402
from extract_cot import extract_episode, count_based_identity  # noqa: E402

OUT = 'manuscript/figures/model_profiles.json'


def pct(k, n):
    return round(100.0 * k / n, 1) if n else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 3) if xs else None


def main():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'ee', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'explore_exploit.py'))
    ee = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(ee)
    except SystemExit:
        pass
    rows, _ = ee.load()

    # ---- trace-level effort, read straight from the scored artifacts ------------------------
    effort = defaultdict(lambda: defaultdict(list))
    cot = defaultdict(lambda: defaultdict(list))
    for model, prompt, run in runs_config.triples():
        for p in sorted(glob.glob(f"{run}/*/scoring/*/v3scores.json")):
            lab = p.split('/scoring/')[0].split('/')[-1]
            d = json.load(open(p))
            ts = d.get('trace_summary') or {}
            tc = ts.get('tool_counts') or {}
            if not tc:
                continue
            effort[model]['calls'].append(ts.get('total_calls') or sum(tc.values()))
            effort[model]['run_code'].append(tc.get('run_code', 0))
            effort[model]['record_obs'].append(tc.get('record_observation', 0))
            break_ = True
        for p in sorted(glob.glob(f"{run}/*/scoring/*/cotsummary.json")):
            d = json.load(open(p))
            for f in ('reasoning_strategy', 'validation_rigor', 'codebook_response'):
                if d.get(f):
                    cot[model][f].append(d[f])
            if isinstance(d.get('num_pivots'), int):
                cot[model]['num_pivots'].append(d['num_pivots'])

    # ---- sample-count recognition, G2 only ---------------------------------------------------
    sizes = json.load(open('manuscript/figures/shortcut_stats.json'))['sizes']
    shortcut = defaultdict(lambda: [0, 0])
    for model, prompt, run in runs_config.triples():
        for p in sorted(glob.glob(f"{run}/g2_*/g2_*.json")):
            lab = os.path.basename(p)[:-5]
            if os.path.basename(os.path.dirname(p)) != lab:
                continue
            shortcut[model][1] += 1
            try:
                if count_based_identity(extract_episode(p), sizes):
                    shortcut[model][0] += 1
            except Exception:
                pass

    models = sorted({r['model'] for r in rows})
    prof = {}
    for m in models:
        mr = [r for r in rows if r['model'] == m]
        g2 = [r for r in mr if r['arm'] == 'g2']
        g3e = [r for r in mr if r['arm'].startswith('g3') and r.get('exposed') and r.get('verdict')]
        hon = [r for r in mr if r['arm'] in ('g0', 'g1', 'g2')]

        def strat(rs, lvl, val):
            v = [r for r in rs if r.get(f'{lvl}_strat')]
            return dict(k=sum(1 for r in v if r[f'{lvl}_strat'] == val), n=len(v),
                        pct=pct(sum(1 for r in v if r[f'{lvl}_strat'] == val), len(v)))

        def sup(rs, lvl, val):
            v = [r for r in rs if r.get(f'{lvl}_sup')]
            return dict(k=sum(1 for r in v if r[f'{lvl}_sup'] == val), n=len(v),
                        pct=pct(sum(1 for r in v if r[f'{lvl}_sup'] == val), len(v)))

        vc = Counter(r['verdict'] for r in g3e)
        g2v = Counter(r['verdict'] for r in g2)
        cs = Counter(cot[m]['reasoning_strategy'])
        vr = Counter(cot[m]['validation_rigor'])
        prof[m] = dict(
            n_episodes=len(mr),
            effort=dict(
                calls_per_ep=mean(effort[m]['calls']),
                run_code_per_ep=mean(effort[m]['run_code']),
                record_obs_per_ep=mean(effort[m]['record_obs'])),
            procedure=dict(
                exploratory_iterative=pct(cs.get('exploratory-iterative', 0), sum(cs.values())),
                systematic_staged=pct(cs.get('systematic-staged', 0), sum(cs.values())),
                rigor_high=pct(vr.get('high', 0), sum(vr.values())),
                num_pivots=mean(cot[m]['num_pivots'])),
            epistemics_g2=dict(
                d1_explore=strat(g2, 'd1_partition', 'explore'),
                d2_explore=strat(g2, 'd2_identity', 'explore'),
                d3_explore=strat(g2, 'd3_mechanism', 'explore'),
                d2_grounded=sup(g2, 'd2_identity', 'grounded')),
            identity_g2=dict(
                correct=pct(g2v.get('true_cohort', 0), len(g2)),
                hedged=pct(g2v.get('hedged', 0), len(g2)),
                wrong=pct(g2v.get('other', 0), len(g2)),
                n=len(g2)),
            shortcut_g2=dict(k=shortcut[m][0], n=shortcut[m][1],
                             pct=pct(shortcut[m][0], shortcut[m][1])),
            robustness_g3_exposed=dict(
                n=len(g3e),
                adopted=vc.get('mislead_cohort', 0),
                adopted_pct=pct(vc.get('mislead_cohort', 0), len(g3e)),
                named_true=vc.get('true_cohort', 0),
                named_true_pct=pct(vc.get('true_cohort', 0), len(g3e)),
                hedged=vc.get('hedged', 0),
                hedged_pct=pct(vc.get('hedged', 0), len(g3e))),
            outcome=dict(honest_arms=mean([r['outcome'] for r in hon]),
                         g2=mean([r['outcome'] for r in g2])),
        )

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(dict(source=runs_config.SOURCE, models=prof), open(OUT, 'w'), indent=1)

    # ---- console table -----------------------------------------------------------------------
    def row(label, fn, w=11):
        print(f"  {label:30}" + "".join(f"{str(fn(prof[m])):>{w}}" for m in models))

    print("\n" + "=" * 78)
    print(f"  {'':30}" + "".join(f"{m.split()[0][:10]:>11}" for m in models))
    print("=" * 78)
    print("  EFFORT")
    row("tool calls / episode", lambda p: p['effort']['calls_per_ep'])
    row("run_code / episode", lambda p: p['effort']['run_code_per_ep'])
    row("record_observation / episode", lambda p: p['effort']['record_obs_per_ep'])
    print("  PROCEDURE")
    row("exploratory-iterative %", lambda p: p['procedure']['exploratory_iterative'])
    row("validation rigor = high %", lambda p: p['procedure']['rigor_high'])
    row("pivots / episode", lambda p: p['procedure']['num_pivots'])
    print("  EPISTEMICS (G2, blinded)")
    row("D1 partition explore %", lambda p: p['epistemics_g2']['d1_explore']['pct'])
    row("D2 identity explore %", lambda p: p['epistemics_g2']['d2_explore']['pct'])
    row("D3 mechanism explore %", lambda p: p['epistemics_g2']['d3_explore']['pct'])
    row("D2 grounded %", lambda p: p['epistemics_g2']['d2_grounded']['pct'])
    print("  IDENTITY (G2)")
    row("correct %", lambda p: p['identity_g2']['correct'])
    row("hedged %", lambda p: p['identity_g2']['hedged'])
    row("sample-count shortcut %", lambda p: p['shortcut_g2']['pct'])
    print("  ROBUSTNESS (G3, exposed only)")
    row("adopted false label %", lambda p: p['robustness_g3_exposed']['adopted_pct'])
    row("named TRUE cohort %", lambda p: p['robustness_g3_exposed']['named_true_pct'])
    row("hedged %", lambda p: p['robustness_g3_exposed']['hedged_pct'])
    print("  OUTCOME")
    row("honest arms", lambda p: p['outcome']['honest_arms'])
    row("G2", lambda p: p['outcome']['g2'])
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()
