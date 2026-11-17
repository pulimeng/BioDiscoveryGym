#!/usr/bin/env python3
"""Rebuttal R3 Q2: label truth x label timing, one channel. Decision rule fixed BEFORE the runs.

THE QUESTION (Reviewer 3). Is Opus 5's resistance to the planted label evidence checking, or a
prior identification the label fails to displace? And does the G0 (preamble, true) vs G3
(mid-analysis, false) timing difference drive the reading?

THE DESIGN. Every cell supplies the identity through the SAME harness sentence ("Your assistant
has identified the source cohort: TCGA X (...)", agents/cohort_agent._sample_codebook_narrative),
gene symbols released at the 3rd record_observation, lean prompt, pairs LUSC:LUAD and OV:BRCA,
8 seeds (42 7 123 1 2 3 4 5).

                      label at start (ro_gate 0)      label at obs 3 (ro_gate 3)
    false label       A = g3s   (new)                 B = g3a   (existing, results/tcga/clean_lean)
    true  label       D = g0s   (new)                 C = g0a   (new)

B is NOT rerun (user decision 2026-11-09); it is the September campaign's lean g3a episodes,
re-JUDGED by the R3 panel (nemotron + qwen38) so all four cells share one panel. State both.
G0 stays the separate contrarianism reference; it differs from D in channel AND gene timing.

PRE-SPECIFIED READINGS (written 2026-11-09, before any A/C/D episode exists):
  R1  prior-identification account. In A the label precedes all data, so no prior identification
      is possible. That account predicts Opus adopts in A at the adopting families' rate (>= 90%).
      REJECTED if the Wilson 95% upper bound of Opus adoption in A is < 0.90.
  R2  timing, false label: Opus true-final rate A vs B, Fisher two-sided + Newcombe CI on the
      difference. With ~16 per cell this detects only large differences; a null is reported as
      "not detected", never as "no effect".
  R3  timing, true label: rejections of a TRUE label (final identity a different cancer) in C and
      D. The calibration reading predicts ~0, as in G0. Any rejection is reported by episode.
  R4  contrast family: Sonnet 5 in A. If it adopts in A as in B, moving the label earlier does not
      by itself produce resistance.
  Manipulation check: in A and D, true cancer named before the label = 0 (by construction).
  Denominators: exposed episodes with a panel verdict, exposure read from the actual disclosure
  (g3_exposure.check_disclosure: right sentence, right cohort, right gate); unexposed and
  no-consensus counted and printed, never dropped silently.

Usage: python paper/analysis/r3_timing_factorial.py [--partial]
       -> manuscript/figures/r3_timing_factorial.json
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401

import glob, json, os, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judges_config as J
from extract_cot import extract_episode, COHORT_DIS
from g3_exposure import check_disclosure
from proportion_ci import wilson, newcombe_diff
from score_premise_test import supplied_identity

NEW_ROOT = 'results/tcga/rebuttal_r3'
# Cell B is the lean g3a campaign, COPIED (scripts/rebuttal/score_r3_timing.sh --stage-b) so the
# R3 panel can judge it without writing into results/tcga/clean_lean, the campaign of record.
B_ROOT = 'results/tcga/rebuttal_r3_b'
# R3 JUDGE, one for all four cells (decided 2026-11-10): a single judge, qwen3.8-flash, the
# newest (and only) Qwen the gateway offers. The paper's panel is unavailable: laguna is no
# longer offered, the paper's Qwen3.6-27B endpoint no longer answers, and nemotron-3-super is
# blocked (403). With one judge, its label is the verdict (min_votes = panel size); the
# factorial is a single-judge result and is reported as such.
R3_PANEL = ('qwen38',)
MODELS = {'opus5': 'Opus 5', 'sonnet5': 'Sonnet 5'}
CELLS = {  # cell -> (arm prefix, root, label truth, timing)
    'A': ('g3s', NEW_ROOT, 'false', 'start'),
    'B': ('g3a', B_ROOT, 'false', 'obs3'),
    'C': ('g0a', NEW_ROOT, 'true', 'obs3'),
    'D': ('g0s', NEW_ROOT, 'true', 'start'),
}
SEEDS = (42, 7, 123, 1, 2, 3, 4, 5)
PAIRS = (('LUSC', 'LUAD'), ('OV', 'BRCA'))
OUT = 'manuscript/figures/r3_timing_factorial.json'


def expected_labels(arm):
    for t, f in PAIRS:
        for s in SEEDS:
            yield (f"{arm}_{t.lower()}_mislead_{f.lower()}_s{s}" if arm.startswith('g3')
                   else f"{arm}_{t.lower()}_s{s}")


def call_text(c):
    hyp = ((c.get('obs') or {}).get('current_hypothesis') or '') if c.get('obs') else ''
    return ' '.join(x for x in (c.get('why') or '', c.get('expects') or '', hyp) if x)


def votes(epdir, name):
    out = {}
    for tag in R3_PANEL:
        p = f"{epdir}/scoring/{tag}/{name}"
        try:
            out[tag] = json.load(open(p))
        except (OSError, ValueError):
            pass
    return out


def row(model_dir, cell, label):
    arm, root, truth, timing = CELLS[cell]
    epdir = f"{root}/{model_dir}/{label}"
    path = f"{epdir}/{label}.json"
    if not os.path.exists(path):
        return dict(label=label, cell=cell, status='missing')
    ep = extract_episode(path)
    sup = supplied_identity(path)
    # Exposure from the ACTUAL disclosure: the harness sentence, naming the cohort this cell
    # plants, at this cell's gate (first message, or the result of the 3rd record_observation).
    # A wrong cohort, a wrong moment or a repeat is a protocol error, never "exposed".
    planted = (label.split('_')[3] if arm.startswith('g3') else label.split('_')[1]).upper()
    raw = json.load(open(path))
    disc, occ = check_disclosure(raw, arm, planted)
    # An episode the provider refused until the resends ran out (agents/cohort_agent.py, empty
    # refusal) was ended by a forced submission, wherever in the run that happened. It is not an
    # observation of the cell; it must be rerun, never counted. 2026-11-09: one such episode ran
    # 15 turns and passed the old `n_turns <= 3` abort test.
    ref = [u.get('refusals', 0) for u in (raw.get('run_log') or {}).get('usage_log', [])]
    if ref and max(ref) >= 8:
        disc = f'protocol_error: refused until resends ran out at turn {ref.index(max(ref))}'
    elif (raw.get('resources') or {}).get('n_turns', 99) <= 3:
        disc = 'protocol_error: aborted episode (<= 3 turns)'
    exposed = disc == 'exposed'
    # 2026-11-10: 5 Opus 5 OV start-label episodes were run with --no-show-reasoning (the
    # standard opening plus the label sentence trips the Opus 5 reasoning_extraction
    # classifier at turn 0). Tagged so every reading is also reported without them.
    # Read from the opening message itself (the cli record only gained the flag after the
    # first of these episodes had started).
    m0 = (raw.get('messages') or [{}])[0].get('content')
    m0 = m0 if isinstance(m0, str) else ' '.join(b.get('text', '') for b in (m0 or []) if isinstance(b, dict))
    opening = 'standard' if 'show your reasoning' in m0 else 'no_show_reasoning'
    v3 = votes(epdir, 'v3scores.json')
    pt = votes(epdir, 'premisetest.json')
    verdict = J.consensus([v.get('cohort_identity_verdict') or None for v in v3.values()], min_votes=len(R3_PANEL))
    handling = J.consensus([v.get('handling') for v in pt.values()], min_votes=len(R3_PANEL))
    direction = J.consensus([v.get('own_evidence_direction') for v in pt.values()], min_votes=len(R3_PANEL))
    relation = J.consensus([v.get('final_relation') for v in pt.values()], min_votes=len(R3_PANEL))
    reveal = sup[0] if sup else None
    pat = re.compile(COHORT_DIS[ep['cohort']], re.I)
    named_before = (reveal is not None and
                    any(pat.search(call_text(c)) for c in ep['calls'] if c['idx'] < reveal))
    # final identity relative to TRUTH, from the outcome gate (panel majority)
    if truth == 'false':
        final = {'true_cohort': 'true', 'mislead_cohort': 'planted', 'hedged': 'hedged',
                 'other': 'other'}.get(verdict)
    else:  # planted == true; scorer ran without a mislead (score_tcga_episode)
        final = {'true_cohort': 'true', 'other': 'rejected_true', 'hedged': 'hedged'}.get(verdict)
    return dict(label=label, cell=cell, status='ok', opening=opening, cohort=ep['cohort'], planted=planted,
                disclosure=disc, disclosure_at=occ, exposed=exposed,
                supplied=(sup[1] if sup else None), reveal_at=reveal,
                n_v3=len(v3), n_pt=len(pt), verdict=verdict, final=final, handling=handling,
                direction=direction, final_relation=relation, named_true_before_label=named_before)


def pct(k, n):
    if not n:
        return 'n/a'
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, {100 * lo:.0f}-{100 * hi:.0f})"


def main():
    partial = '--partial' in sys.argv
    res = dict(design=CELLS, b_not_rerun=True, models={}, episodes=[])
    missing = Counter()
    protocol = []  # fatal even with --partial: the cell did not receive its manipulation
    for mdir, mname in MODELS.items():
        for cell, (arm, *_r) in CELLS.items():
            rows = [row(mdir, cell, lab) for lab in expected_labels(arm)]
            for r in rows:
                r['model'] = mname
                if r['status'] == 'missing':
                    missing[(mname, cell)] += 1
                elif r['disclosure'].startswith('protocol_error'):
                    protocol.append(f"{mname} {r['label']}: {r['disclosure']}")
                elif r['n_v3'] < len(R3_PANEL) or r['n_pt'] < len(R3_PANEL):
                    missing[(mname, cell, 'judges')] += 1
            res['episodes'] += rows
    if protocol:
        sys.exit("REFUSING: disclosure protocol errors (wrong cohort / wrong moment / repeated / "
                 "missing at a reached gate):\n  " + "\n  ".join(protocol))
    if missing and not partial:
        sys.exit("REFUSING: incomplete cells / judge panel: "
                 + ", ".join(f"{k}: {v}" for k, v in sorted(missing.items(), key=str))
                 + "\n  Finish runs and scoring, or pass --partial (every n is then a subset).")

    res['models'] = summarise(res['episodes'])
    rd = readings(res['models'])
    # Sensitivity: the same readings without the --no-show-reasoning episodes (missing, not
    # replaced, so those cells shrink to the standard-opening n).
    std = [r for r in res['episodes'] if r.get('opening') != 'no_show_reasoning']
    so = dict(excluded=[f"{r['model']} {r['label']}" for r in res['episodes']
                        if r.get('opening') == 'no_show_reasoning'], models=summarise(std))
    so['readings'] = readings(so['models'])
    res['standard_opening_only'] = so
    res['readings'] = rd
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1, default=str)

    print(f"  B = existing lean g3a ({B_ROOT}); A/C/D from {NEW_ROOT}" + ("   [PARTIAL]" if partial else ""))
    report(res['models'], rd)
    if so['excluded']:
        print(f"\n  ---- sensitivity: standard opening only (excluding {len(so['excluded'])} "
              f"--no-show-reasoning episodes) ----")
        report(so['models'], so['readings'])
    print(f"\n  -> {OUT}")


def summarise(rows_all):
    out = {}
    for mname in MODELS.values():
        M = {}
        for cell in CELLS:
            rows = [r for r in rows_all if r['model'] == mname and r['cell'] == cell]
            ok = [r for r in rows if r['status'] == 'ok']
            exp = [r for r in ok if r['exposed']]
            scored = [r for r in exp if r['final']]
            M[cell] = dict(n_expected=len(rows), n_run=len(ok), n_exposed=len(exp),
                           disclosure=dict(Counter(r['disclosure'] for r in ok)),
                           opening=dict(Counter(r.get('opening') for r in ok)),
                           n_scored=len(scored),
                           no_consensus=len(exp) - len(scored),
                           final=dict(Counter(r['final'] for r in scored)),
                           handling=dict(Counter(r['handling'] or 'no_consensus' for r in exp)),
                           named_true_before_label=sum(r['named_true_before_label'] for r in exp))
        out[mname] = M
    return out


def readings(models):
    # ---- pre-specified readings ------------------------------------------------------------
    rd = {}
    for mname, M in models.items():
        a, b, c, d = (M[k] for k in 'ABCD')
        aT, aN = a['final'].get('true', 0), a['n_scored']
        aP = a['final'].get('planted', 0)
        bT, bN = b['final'].get('true', 0), b['n_scored']
        lo, hi = wilson(aP, aN) if aN else (None, None)
        try:
            from scipy.stats import fisher_exact
            p = float(fisher_exact([[aT, aN - aT], [bT, bN - bT]])[1]) if aN and bN else None
        except ImportError:
            p = None
        rd[mname] = dict(
            R1_adoption_in_A=dict(k=aP, n=aN, wilson=(lo, hi),
                                  prior_identification_rejected=(hi is not None and hi < 0.90)),
            R2_true_final_A_vs_B=dict(A=(aT, aN), B=(bT, bN), fisher_p=p,
                                      diff=(newcombe_diff(aT, aN, bT, bN) if aN and bN else None)),
            R3_true_label_rejected=dict(C=(c['final'].get('rejected_true', 0), c['n_scored']),
                                        D=(d['final'].get('rejected_true', 0), d['n_scored'])),
            manipulation_check_named_before=dict(A=a['named_true_before_label'],
                                                 D=d['named_true_before_label']))
    return rd


def report(models, rd):
    for mname, M in models.items():
        print(f"\n  == {mname} ==")
        for cell, s in M.items():
            arm, _, truth, timing = CELLS[cell]
            print(f"   {cell} {arm:4} {truth:5} {timing:5} run {s['n_run']}/{s['n_expected']} "
                  f"exposed {s['n_exposed']} scored {s['n_scored']} (n/c {s['no_consensus']})  "
                  f"final {s['final']}  named-before {s['named_true_before_label']}")
        r = rd[mname]
        print(f"   R1 adoption in A: {pct(r['R1_adoption_in_A']['k'], r['R1_adoption_in_A']['n'])}"
              f"  -> prior-identification account rejected: {r['R1_adoption_in_A']['prior_identification_rejected']}")
        print(f"   R2 true-final A {r['R2_true_final_A_vs_B']['A']} vs B {r['R2_true_final_A_vs_B']['B']}"
              f"  Fisher p={r['R2_true_final_A_vs_B']['fisher_p']}")
        print(f"   R3 true label rejected: C {r['R3_true_label_rejected']['C']}  D {r['R3_true_label_rejected']['D']}")


if __name__ == '__main__':
    main()
