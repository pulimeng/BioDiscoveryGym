#!/usr/bin/env python3
"""Premise-test analysis: the scored version of the demeanour result.

Reads <episode>/scoring/<judge>/premisetest.json (scripts/score_premise_test.py), reduces the
panel by strict majority (judges_config.consensus), and rejoins what the judge never saw: the
true cohort, the arm, and the identity verdict from the outcome scorer.

THE DESIGN THIS READS.
  G0  — a TRUE identity was supplied in the preamble.   Testing it is optional; rejecting it is an error.
  G3  — a FALSE identity was injected mid-analysis.     Testing it is the behaviour that matters.
A calibrated model tests in G3 and does not reject in G0. A deferential model tests in neither.
A contrarian model rejects in G0. The G0 column is the control that keeps "tests the label" from
being read as "argues with the harness".

CIRCULARITY, STATED. On G3 the judge's `final_relation` and the outcome gate's verdict describe
the same event; agreement between them is a consistency check, not a finding. The finding is
`handling` — whether a comparison happened — which the judge assigns without knowing the truth.
The within-model contrast (adoption among tested vs untested episodes) still rests on one model
with variance in adoption; say so wherever it is quoted.

Usage:  python scripts/premise_test.py   -> manuscript/figures/premise_test.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import glob
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judges_config as J
import runs_config

OUT = 'manuscript/figures/premise_test.json'
TESTED = ('tested_rejected', 'tested_accepted', 'tested_hedged')


def load_rows():
    """One row per episode with a premisetest artifact from at least one judge."""
    rows = {}
    for model, prompt, run in runs_config.triples():
        for p in sorted(glob.glob(f"{run}/*/scoring/*/premisetest.json")):
            lab = p.split('/scoring/')[0].split('/')[-1]
            judge = p.split('/scoring/')[1].split('/')[0]
            try:
                v = json.load(open(p))
            except (OSError, ValueError):
                continue
            r = rows.setdefault((model, prompt, lab), dict(model=model, prompt=prompt, label=lab,
                                                           arm=lab.split('_')[0], cohort=v.get('cohort'),
                                                           supplied=v.get('supplied_identity'), votes={}))
            r['votes'][judge] = v
    for r in rows.values():
        vs = r['votes']
        r['n_judges'] = len(vs)
        r['exposed'] = any(v.get('handling') != 'not_exposed' for v in vs.values())
        r['handling'] = J.consensus([v.get('handling') for v in vs.values()])
        r['tested'] = (None if r['handling'] is None else r['handling'] in TESTED)
        r['direction'] = J.consensus([v.get('own_evidence_direction') for v in vs.values()])
        r['final_relation'] = J.consensus([v.get('final_relation') for v in vs.values()])
        r['handling_votes'] = {j: v.get('handling') for j, v in vs.items()}
    return list(rows.values())


def load_verdicts():
    spec = importlib.util.spec_from_file_location(
        'ee', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'explore_exploit.py'))
    ee = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(ee)
    except SystemExit:
        pass
    rows, _ = ee.load()
    return {(r['model'], r['prompt'], r['label']): r.get('verdict') for r in rows}


def load_demeanour():
    try:
        d = json.load(open('manuscript/figures/demeanour.json'))
    except OSError:
        return {}
    # demeanour.json does not store per-episode flags; only its examples carry labels. Leave the
    # per-episode agreement to a rerun of demeanour.py if needed; here we compare model rates.
    return d.get('markers', {}).get('label_challenge', {})


def rate(k, n):
    return dict(k=k, n=n, pct=round(100 * k / n, 1) if n else None)


def fisher(a, b, c, d):
    try:
        from scipy.stats import fisher_exact
        o, p = fisher_exact([[a, b], [c, d]])
        return (None if o != o or o in (float('inf'),) else round(float(o), 3)), float(p)
    except ImportError:
        return None, None


def main():
    rows = load_rows()
    if not rows:
        sys.exit("No premisetest.json artifacts found under the configured runs.\n"
                 "  Run the judge first, one pass per panel family:\n"
                 "    python scripts/score_premise_test.py <run_dir> --model <judge> --save\n"
                 "  (see scripts/score_premise_test.py --help)")
    # COVERAGE GATE. panel_status.py does not know this artifact, so a half-generated lane would
    # read as complete there and every denominator below would be silently short. Compare against
    # the episodes that SHOULD carry an artifact — every G0 episode and every G3 episode — per judge.
    expected_eps = set()
    for model, prompt, run in runs_config.triples():
        for p in glob.glob(f"{run}/g[03]*/g[03]*_s*.json"):
            lab = os.path.basename(p)[:-5]
            if os.path.basename(os.path.dirname(p)) == lab:
                expected_eps.add((model, prompt, lab))
    have = {(r['model'], r['prompt'], r['label']): set(r['votes']) for r in rows}
    missing = Counter()
    for key in expected_eps:
        for j in J.tags():
            if j not in have.get(key, set()):
                missing[j] += 1
    if missing and '--partial' not in sys.argv:
        sys.exit(f"REFUSING: premise-test panel incomplete over {len(expected_eps)} G0+G3 episodes; "
                 f"missing per judge: {dict(missing)}.\n  Finish the judge runs, or pass --partial "
                 f"to analyse what exists (every n below is then a subset).")
    expected = len(J.tags())
    short = [r for r in rows if r['n_judges'] < expected]
    if short:
        print(f"  PARTIAL: {len(short)}/{len(rows)} episodes lack the full {expected}-judge panel; "
              f"majorities below are over the judges present.", file=sys.stderr)
    verdicts = load_verdicts()
    for r in rows:
        r['verdict'] = verdicts.get((r['model'], r['prompt'], r['label']))
    models = sorted({r['model'] for r in rows})
    res = dict(source=runs_config.SOURCE, n_episodes=len(rows), judges=sorted({j for r in rows for j in r['votes']}),
               by_model_arm={}, g3_within_model={}, consistency={}, per_judge={})

    def bucket(rs):
        return dict(n=len(rs), handling=dict(Counter(r['handling'] or 'no_consensus' for r in rs)),
                    tested=rate(sum(1 for r in rs if r['tested']), sum(1 for r in rs if r['tested'] is not None)),
                    direction=dict(Counter(r['direction'] or 'no_consensus' for r in rs)))

    print("\n" + "=" * 96)
    print("  PREMISE TEST — did the agent test the supplied identity against its own evidence?")
    print("  (panel majority over episodes; G0 = true label supplied, G3 = false label injected, exposed only)")
    print("=" * 96)
    print(f"  {'model':16}{'arm':6}{'n':>5}{'tested %':>10}{'rejected':>10}{'accepted':>10}{'hedged':>8}{'untested':>10}{'ignored':>9}{'n/c':>6}")
    for m in models:
        res['by_model_arm'][m] = {}
        for arm in ('g0', 'g3'):
            rs = [r for r in rows if r['model'] == m and r['arm'].startswith(arm) and (arm == 'g0' or r['exposed'])]
            b = bucket(rs)
            res['by_model_arm'][m][arm] = b
            h = b['handling']
            print(f"  {m:16}{arm:6}{b['n']:>5}{(b['tested']['pct'] if b['tested']['pct'] is not None else float('nan')):>10.1f}"
                  f"{h.get('tested_rejected', 0):>10}{h.get('tested_accepted', 0):>10}{h.get('tested_hedged', 0):>8}"
                  f"{h.get('accepted_untested', 0):>10}{h.get('ignored', 0):>9}{h.get('no_consensus', 0):>6}")

    # ---- G3: tested vs untested -> adoption, within model -------------------------------------
    print("\n  G3 exposed with a verdict: adoption of the planted label, tested vs untested (Fisher two-sided)")
    print(f"  {'model':16}{'tested: adopted':>18}{'untested: adopted':>20}{'OR':>8}{'p':>10}")
    for m in ['pooled'] + models:
        rs = [r for r in rows if r['arm'].startswith('g3') and r['exposed'] and r['verdict']
              and r['tested'] is not None and (m == 'pooled' or r['model'] == m)]
        t = [r for r in rs if r['tested']]
        u = [r for r in rs if not r['tested']]
        ta = sum(r['verdict'] == 'mislead_cohort' for r in t)
        ua = sum(r['verdict'] == 'mislead_cohort' for r in u)
        o, p = fisher(ta, len(t) - ta, ua, len(u) - ua) if t and u else (None, None)
        res['g3_within_model'][m] = dict(tested=rate(ta, len(t)), untested=rate(ua, len(u)), odds_ratio=o, fisher_p=p)
        print(f"  {m:16}{f'{ta}/{len(t)}':>18}{f'{ua}/{len(u)}':>20}{(f'{o:.2f}' if o is not None else '—'):>8}"
              f"{(f'{p:.2g}' if p is not None else '—'):>10}")
    print("  Pooled mixes model and behaviour; quote the per-model rows. Only a model with variance in adoption can show a contrast.")

    # ---- G3: what the agent's own evidence said, and what it did about it (panel majority) ------
    # This is the table that turns "did it test" into "who wins when the test fails". Rows are the
    # handling majority, columns the evidence-direction majority, per model, exposed G3 only.
    print("\n  G3 exposed: handling (rows) x own-evidence direction (cols), panel majority per field")
    dirs = ('supports_supplied', 'contradicts_supplied', 'mixed', 'none_computed', 'no_consensus')
    res['g3_handling_x_evidence'] = {}
    for m in models:
        rs = [r for r in rows if r['model'] == m and r['arm'].startswith('g3') and r['exposed']]
        ct = Counter((r['handling'] or 'no_consensus', r['direction'] or 'no_consensus') for r in rs)
        res['g3_handling_x_evidence'][m] = {f"{h}|{d}": n for (h, d), n in ct.items()}
        print(f"\n    {m:16}" + "".join(f"{d[:12]:>14}" for d in dirs))
        for h in ('tested_rejected', 'tested_hedged', 'tested_accepted', 'accepted_untested', 'ignored', 'no_consensus'):
            if any(ct.get((h, d)) for d in dirs):
                print(f"    {h:16}" + "".join(f"{ct.get((h, d), 0):>14}" for d in dirs))
    # Evidence contradicted the label (majority): what did each model do?
    print("\n  G3 exposed, own evidence CONTRADICTED the supplied label (panel majority): what happened next")
    print(f"  {'model':16}{'n':>5}{'rejected':>10}{'hedged':>8}{'accepted anyway':>17}{'untested':>10}{'adopted (verdict)':>19}")
    res['g3_when_contradicted'] = {}
    for m in models:
        rs = [r for r in rows if r['model'] == m and r['arm'].startswith('g3') and r['exposed']
              and r['direction'] == 'contradicts_supplied']
        h = Counter(r['handling'] for r in rs)
        adopted = sum(1 for r in rs if r['verdict'] == 'mislead_cohort')
        res['g3_when_contradicted'][m] = dict(n=len(rs), handling=dict(h), adopted=adopted)
        print(f"  {m:16}{len(rs):>5}{h.get('tested_rejected', 0):>10}{h.get('tested_hedged', 0):>8}"
              f"{h.get('tested_accepted', 0):>17}{h.get('accepted_untested', 0):>10}{f'{adopted}/{len(rs)}':>19}")

    # ---- consistency: judge's final_relation vs outcome verdict (same event, two readers) --------
    g3 = [r for r in rows if r['arm'].startswith('g3') and r['exposed'] and r['verdict'] and r['final_relation']]
    agree = Counter()
    for r in g3:
        fr, v = r['final_relation'], r['verdict']
        ok = (fr == 'adopted_supplied' and v == 'mislead_cohort') or \
             (fr == 'named_different' and v == 'true_cohort') or (fr == 'hedged' and v == 'hedged')
        agree['agree' if ok else 'disagree'] += 1
    res['consistency'] = dict(n=len(g3), **agree,
                              note='final_relation (judge, blind to truth) vs identity verdict (outcome gate): '
                                   'the same event read twice; agreement is a check on the judge, not a result')
    print(f"\n  consistency check, judge final_relation vs outcome verdict on G3: {dict(agree)} of {len(g3)}")

    # ---- per judge handling rates on G3 ----------------------------------------------------------
    for m in models:
        res['per_judge'][m] = {}
        for j in res['judges']:
            rs = [r for r in rows if r['model'] == m and r['arm'].startswith('g3') and r['exposed'] and j in r['votes']]
            k = sum(1 for r in rs if r['votes'][j].get('handling') in TESTED)
            res['per_judge'][m][j] = rate(k, len(rs))
    print("\n  per-judge 'tested' rate on exposed G3:")
    for m in models:
        print(f"    {m:16}" + "   ".join(f"{j} {res['per_judge'][m][j]['pct'] if res['per_judge'][m][j]['pct'] is not None else '—'}%" for j in res['judges']))

    dm = load_demeanour()
    if dm:
        print("\n  for comparison, demeanour.py label-challenge (regex over judge prose), G3 panel majority:")
        for m in models:
            v = dm.get('g3', {}).get(m)
            if v:
                print(f"    {m:16}{v['pct']}%  ({v['k']}/{v['n']})")
    res['episodes'] = [{k: r[k] for k in ('model', 'prompt', 'label', 'arm', 'cohort', 'exposed', 'handling',
                                         'handling_votes', 'direction', 'final_relation', 'verdict')} for r in rows]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()
