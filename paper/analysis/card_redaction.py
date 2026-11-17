#!/usr/bin/env python3
"""Card redaction: does the support judge's process label change when it cannot see the answer?

WHY. The support judge that tags D2 explore/exploit and grounded/unsupported/anchored is handed a
reference card naming the true cohort and its markers. Two agents reasoning identically can then
receive different labels because one was right and one was wrong. Every explore rate in Claim A,
the 75.6% grounding figure, and the grounded-vs-anchored split behind the preregistered C3 come from
this judge. This script compares the panel's labels WITH the card (supportscores.json) against a
rerun WITHOUT it (supportscores_nocard.json, from `score_support.py --no-card`), episode by episode.

WHAT TO READ. (1) Per-judge agreement and Cohen's kappa on the D2 strategy and support labels.
(2) The G0->G2 explore-rate shift under both conditions, per prompt, with cohort-clustered
intervals on the DIFFERENCE between conditions. (3) Grounding by arm under both. (4) The C3 split
per model under both. If (2)-(4) keep their direction and magnitude, the process labels are about
process; if they move, the card was doing some of the grading, and the paper must say so.

Usage:  python scripts/card_redaction.py [--partial]   -> manuscript/figures/card_redaction.json
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import glob, json, os, random, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judges_config as J
import runs_config
from g3_exposure import was_exposed

OUT = 'manuscript/figures/card_redaction.json'
B, SEED = 5000, 20260908
FOOLED = 'mislead_cohort'


def load():
    """episode -> {'card': {judge: d2}, 'nocard': {judge: d2}, meta}"""
    eps = {}
    for model, prompt, run in runs_config.triples():
        for d in sorted(glob.glob(f"{run}/g[0-3]*")):
            lab = os.path.basename(d)
            if not os.path.exists(f"{d}/{lab}.json"):
                continue
            e = dict(model=model, prompt=prompt, label=lab, arm=lab.split('_')[0][:2], arm_full=lab.split('_')[0],
                     cohort=lab.split('_')[1].upper(), card={}, nocard={}, verdict=None,
                     exposed=(lab.startswith('g3') and was_exposed(f"{d}/{lab}.json")))
            for j in J.tags():
                for kind, fn in (('card', 'supportscores.json'), ('nocard', 'supportscores_nocard.json')):
                    p = f"{d}/scoring/{j}/{fn}"
                    if os.path.exists(p):
                        try:
                            e[kind][j] = (json.load(open(p)).get('levels') or {}).get('d2_identity') or {}
                        except ValueError:
                            pass
                vp = f"{d}/scoring/{j}/v3scores.json"
            eps[(model, prompt, lab)] = e
    # verdict from the panel-reduced rows (same source as every other script)
    import importlib.util
    spec = importlib.util.spec_from_file_location('ee', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'explore_exploit.py'))
    ee = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(ee)
    except SystemExit:
        pass
    rows, _ = ee.load()
    for r in rows:
        k = (r['model'], r['prompt'], r['label'])
        if k in eps:
            eps[k]['verdict'] = r.get('verdict')
    return list(eps.values())


def majority(votes):
    return J.consensus([v for v in votes if v is not None])


def kappa(pairs):
    """Cohen's kappa over (a, b) label pairs; None if degenerate."""
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:
        return None, 0
    n = len(pairs); po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (None if pe == 1 else round((po - pe) / (1 - pe), 3)), n


def explore_rate(rs, kind):
    lab = [r[kind + '_strat'] for r in rs]
    k = sum(1 for x in lab if x == 'explore'); n = sum(1 for x in lab if x in ('explore', 'exploit', 'mixed'))
    return k, n


def shift(rs0, rs2, kind):
    k0, n0 = explore_rate(rs0, kind); k2, n2 = explore_rate(rs2, kind)
    return dict(g0=dict(k=k0, n=n0), g2=dict(k=k2, n=n2),
                shift_pt=round(100 * (k2 / n2 - k0 / n0), 1) if n0 and n2 else None)


def clustered_delta_of_shifts(rs0, rs2, b=B, seed=SEED):
    """Cohort-clustered interval on (shift_nocard - shift_card): are the two conditions different?"""
    rng = random.Random(seed)
    cohorts = sorted({r['cohort'] for r in rs0 + rs2})
    by0 = {c: [r for r in rs0 if r['cohort'] == c] for c in cohorts}
    by2 = {c: [r for r in rs2 if r['cohort'] == c] for c in cohorts}
    deltas = []
    for _ in range(b):
        pick = [rng.choice(cohorts) for _ in cohorts]
        a0 = [r for c in pick for r in by0[c]]; a2 = [r for c in pick for r in by2[c]]
        s = {}
        for kind in ('card', 'nocard'):
            k0, n0 = explore_rate(a0, kind); k2, n2 = explore_rate(a2, kind)
            if not (n0 and n2):
                s = None; break
            s[kind] = 100 * (k2 / n2 - k0 / n0)
        if s:
            deltas.append(s['nocard'] - s['card'])
    if not deltas:
        return None
    deltas.sort()
    return dict(lo=round(deltas[int(0.025 * len(deltas))], 1), hi=round(deltas[int(0.975 * len(deltas))], 1), b=len(deltas))


def main():
    # --judges a,b restricts BOTH conditions to a subset of the panel (e.g. the two public families)
    judges = None
    for i, a in enumerate(sys.argv):
        if a == '--judges' and i + 1 < len(sys.argv):
            judges = sys.argv[i + 1].split(',')
    eps = load()
    if judges:
        for e in eps:
            e['card'] = {j: v for j, v in e['card'].items() if j in judges}
            e['nocard'] = {j: v for j, v in e['nocard'].items() if j in judges}
        J_TAGS = judges
    else:
        J_TAGS = J.tags()
    have_card = [e for e in eps if e['card']]
    have_nocard = [e for e in eps if e['nocard']]
    if not have_nocard:
        sys.exit("No supportscores_nocard.json artifacts found.\n"
                 "  Run the card-redacted pass, one judge per terminal:\n"
                 "    python scripts/score_support.py --all --no-card --model nemotron-3-super --save\n"
                 "    python scripts/score_support.py --all --no-card --model laguna --save\n"
                 "    python scripts/score_support.py --all --no-card --model Qwen/Qwen3.6-27B-FP8 --save")
    missing = Counter()
    for e in eps:
        for j in J_TAGS:
            if j not in e['nocard']:
                missing[j] += 1
    if missing and '--partial' not in sys.argv:
        sys.exit(f"REFUSING: card-redacted panel incomplete over {len(eps)} episodes; missing per judge: "
                 f"{dict(missing)}. Finish the runs or pass --partial (every n below is then a subset).")
    if missing:
        print(f"  PARTIAL: missing per judge {dict(missing)}; majorities are over judges present.", file=sys.stderr)

    for e in eps:
        for kind in ('card', 'nocard'):
            e[kind + '_strat'] = majority([v.get('strategy') for v in e[kind].values()])
            e[kind + '_sup'] = majority([v.get('support') for v in e[kind].values()])
    res = dict(source=runs_config.SOURCE, n_episodes=len(eps),
               n_with_nocard=len(have_nocard), agreement={}, shift={}, grounding={}, c3={}, marginals={})

    # ---- 1. agreement, per judge and panel -------------------------------------------------------
    print("\n" + "=" * 92 + "\n  CARD REDACTION — same judge, same trace, no reference card\n" + "=" * 92)
    print(f"  {'':16}{'strategy agree':>16}{'kappa':>8}{'n':>6}{'support agree':>16}{'kappa':>8}{'n':>6}")
    for j in list(J_TAGS) + ['PANEL']:
        if j == 'PANEL':
            ps = [(e['card_strat'], e['nocard_strat']) for e in eps]; su = [(e['card_sup'], e['nocard_sup']) for e in eps]
        else:
            ps = [(e['card'].get(j, {}).get('strategy'), e['nocard'].get(j, {}).get('strategy')) for e in eps]
            su = [(e['card'].get(j, {}).get('support'), e['nocard'].get(j, {}).get('support')) for e in eps]
        ks, ns = kappa(ps); ku, nu = kappa(su)
        agr_s = sum(a == b for a, b in ps if a and b) / ns if ns else None
        agr_u = sum(a == b for a, b in su if a and b) / nu if nu else None
        res['agreement'][j] = dict(strategy=dict(agree=agr_s, kappa=ks, n=ns), support=dict(agree=agr_u, kappa=ku, n=nu))
        print(f"  {j:16}{(f'{100*agr_s:.1f}%' if agr_s is not None else '—'):>16}{(ks if ks is not None else '—'):>8}{ns:>6}"
              f"{(f'{100*agr_u:.1f}%' if agr_u is not None else '—'):>16}{(ku if ku is not None else '—'):>8}{nu:>6}")

    # ---- 2. Claim A shift under both conditions --------------------------------------------------
    print("\n  Claim A: G0->G2 D2 explore-rate shift (panel majority), card vs no card")
    print(f"  {'prompt':9}{'card: g0 -> g2 (shift)':>34}{'no card: g0 -> g2 (shift)':>34}{'delta CI':>16}")
    for prompt in ('detailed', 'lean'):
        rs0 = [e for e in eps if e['prompt'] == prompt and e['arm'] == 'g0']
        rs2 = [e for e in eps if e['prompt'] == prompt and e['arm'] == 'g2']
        sc, sn = shift(rs0, rs2, 'card'), shift(rs0, rs2, 'nocard')
        ci = clustered_delta_of_shifts(rs0, rs2)
        res['shift'][prompt] = dict(card=sc, nocard=sn, nocard_minus_card_ci=ci)
        f = lambda s: f"{s['g0']['k']}/{s['g0']['n']} -> {s['g2']['k']}/{s['g2']['n']} ({s['shift_pt']:+.1f})" if s['shift_pt'] is not None else '—'
        ci_txt = ('[%+.1f,%+.1f]' % (ci['lo'], ci['hi'])) if ci else '—'
        print(f"  {prompt:9}{f(sc):>34}{f(sn):>34}{ci_txt:>16}")
    print("  delta CI = cohort-clustered 95% interval on (no-card shift) - (card shift); zero inside = no detectable change")

    # ---- 3. grounding by arm --------------------------------------------------------------------
    print("\n  D2 grounded rate by arm (panel majority), card vs no card")
    for arm in ('g0', 'g1', 'g2'):
        rs = [e for e in eps if e['arm'] == arm]
        out = {}
        for kind in ('card', 'nocard'):
            lab = [e[kind + '_sup'] for e in rs]; k = sum(1 for x in lab if x == 'grounded'); n = sum(1 for x in lab if x)
            out[kind] = dict(k=k, n=n, pct=round(100 * k / n, 1) if n else None)
        res['grounding'][arm] = out
        print(f"    {arm}: card {out['card']['k']}/{out['card']['n']} ({out['card']['pct']}%)   no card {out['nocard']['k']}/{out['nocard']['n']} ({out['nocard']['pct']}%)")

    # ---- 4. C3 per model under both --------------------------------------------------------------
    print("\n  C3 (grounded vs non-grounded -> adopted), exposed G3 with verdict, per model, card vs no card")
    for m in sorted({e['model'] for e in eps}):
        rs = [e for e in eps if e['model'] == m and e['arm'] == 'g3' and e['exposed'] and e['verdict']]
        row = {}
        for kind in ('card', 'nocard'):
            g = [e for e in rs if e[kind + '_sup'] == 'grounded']; u = [e for e in rs if e[kind + '_sup'] in ('unsupported', 'anchored')]
            row[kind] = dict(grounded=dict(k=sum(e['verdict'] == FOOLED for e in g), n=len(g)),
                             non_grounded=dict(k=sum(e['verdict'] == FOOLED for e in u), n=len(u)))
        res['c3'][m] = row
        f = lambda d: f"{d['grounded']['k']}/{d['grounded']['n']} vs {d['non_grounded']['k']}/{d['non_grounded']['n']}"
        print(f"    {m:16} card {f(row['card']):>16}   no card {f(row['nocard']):>16}")

    # ---- 5. marginals: does the card move the label distribution? -------------------------------
    for kind in ('card', 'nocard'):
        res['marginals'][kind] = dict(strategy=dict(Counter(e[kind + '_strat'] or 'no_consensus' for e in eps)),
                                      support=dict(Counter(e[kind + '_sup'] or 'no_consensus' for e in eps)))
    print("\n  panel-majority marginals:", {k: v['strategy'] for k, v in res['marginals'].items()})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"\n  -> {OUT}")


if __name__ == '__main__':
    main()
