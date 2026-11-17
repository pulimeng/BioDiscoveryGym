#!/usr/bin/env python3
"""Human audit of the D2 identity-provenance instrument (rebuttal package: 32 G0/G2 episodes,
stratified over the panel's D2 categories, premise-audit style; see select_cases.py).

Per case annotators give (manuscript/human_validation_v2/build_package.py):
  committed   the cancer the final submission commits to (free text, or "none")
  Q1          where THAT identity came from    A given, B recognised first, C derived, D both,
                                               E never committed, U cannot tell
Mapped onto the support judge's D2 strategy: A,B -> exploit; C -> explore; D -> mixed;
E -> exploit (the support rubric tags no_identification as exploit; also reported with E dropped).
U is "cannot tell" and is dropped from every agreement, never counted as a disagreement.

The CoT judge's identity_derivation is not human-audited: no paper claim rests on it, and its
analytic-provenance reading is checked over all episodes by marker_backing.py.

Reports per annotator and between annotators: agreement per selection CELL (arm x panel category x
judge agreement), as the premise audit does; overall agreement, Cohen's kappa, Gwet's AC1 and
per-class agreement with the panel majority and each judge (pooled over a stratified sample, so
descriptive); what humans said on the panel's no-consensus cases; and the G0 -> G2 explore rate.
Because rare categories are over-sampled, the human rate is REWEIGHTED: per arm, the human explore
fraction within each panel category, weighted by that category's share of the arm in the population
(population_n / arm_n in selection_key.csv). The panel's population rate is printed beside it. Writes manuscript/figures/provenance_audit.json.

Usage:  python paper/analysis/provenance_audit.py [--answers DIR] [--out PATH]
        (DIR holds one returned answer_sheet .xlsx per annotator; initials are read from cell B1)
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401

import argparse, csv, glob, itertools, json, math, os
from collections import Counter, defaultdict

KEY = 'manuscript/human_validation_v2/selection_key.csv'
ANSWERS = 'manuscript/human_validation_v2/answers'
OUT = 'manuscript/figures/provenance_audit.json'

Q1_TO_STRAT = {'A': 'exploit', 'B': 'exploit', 'C': 'explore', 'D': 'mixed', 'E': 'exploit'}
JUDGES = ('laguna', 'nemotron', 'qwen')


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def agreement(pairs):
    """Raw agreement, Cohen's kappa, Gwet's AC1 and per-class agreement over (human, reference)."""
    pairs = [(a, b) for a, b in pairs if a and b]
    n = len(pairs)
    if not n:
        return dict(n=0, agree=0, pct=None, kappa=None, ac1=None, ci=None, per_class={})
    agree = sum(a == b for a, b in pairs)
    po = agree / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    cats = sorted(set(ca) | set(cb))
    pe = sum(ca[k] * cb[k] for k in cats) / (n * n)
    kappa = None if pe == 1 else round((po - pe) / (1 - pe), 2)
    # Gwet's AC1: chance agreement from the mean marginal, robust to a dominant category.
    q = len(cats)
    if q > 1:
        pi = {k: (ca[k] + cb[k]) / (2 * n) for k in cats}
        pe1 = sum(p * (1 - p) for p in pi.values()) / (q - 1)
        ac1 = None if pe1 == 1 else round((po - pe1) / (1 - pe1), 2)
    else:
        ac1 = None   # one category only: agreement is trivially total, no chance correction defined
    per_class = {}
    for k in sorted(cb):   # reference classes
        ref = [a for a, b in pairs if b == k]
        hit = sum(a == k for a in ref)
        per_class[k] = dict(n=len(ref), same=hit, ci=wilson(hit, len(ref)), human=dict(Counter(ref)))
    return dict(n=n, agree=agree, pct=round(100 * po, 1), kappa=kappa, ac1=ac1, ci=wilson(agree, n),
                per_class=per_class)


def parse_votes(s):
    return dict(x.split(':', 1) for x in s.split('|') if ':' in x) if s else {}


def load_key():
    rows = list(csv.DictReader(open(KEY)))
    for r in rows:
        r['strat'] = None if r['panel_d2_strategy'] == 'NO_CONSENSUS' else r['panel_d2_strategy']
        r['strat_votes'] = parse_votes(r['panel_d2_strategy_votes'])
    return {r['case_id']: r for r in rows}


def letter(v):
    v = str(v or '').strip().upper()
    return v[:1] if v else None


def load_answers(folder):
    """Columns are found by header text (row 4), so a reordered or widened sheet still reads."""
    from openpyxl import load_workbook
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, '*.xlsx'))):
        ws = load_workbook(path, data_only=True, read_only=True)['Answers']
        cells = list(ws.iter_rows(values_only=True))
        who = str(cells[0][1] or os.path.splitext(os.path.basename(path))[0].replace('answer_sheet_', '')).strip()
        head = [str(h or '').strip().lower() for h in cells[3]]
        col = {}
        for i, h in enumerate(head):
            for name, prefix in (('case', 'case'), ('committed', 'committed'), ('q1', 'q1'), ('note', 'note')):
                if h.startswith(prefix) and name not in col:
                    col[name] = i
        if not {'case', 'q1'} <= set(col):
            raise SystemExit(f'{path}: header row lacks case/Q1 columns: {head}')
        get = lambda row, k: (row[col[k]] if k in col and col[k] < len(row) else None)  # noqa: E731
        ans = {}
        for row in cells[4:]:
            if row and get(row, 'case'):
                ans[str(get(row, 'case')).strip()] = dict(
                    committed=str(get(row, 'committed') or '').strip(), q1=letter(get(row, 'q1')),
                    note=str(get(row, 'note') or ''))
        if who in out:
            raise SystemExit(f'two answer sheets carry the initials {who!r}: {path}')
        out[who] = ans
    return out


def strat(q1):
    return Q1_TO_STRAT.get(q1)


def binary(s):
    return None if s is None else ('explore' if s == 'explore' else 'not_explore')


def explore_rate(labels):
    labels = [x for x in labels if x]
    k = sum(x == 'explore' for x in labels)
    return dict(k=k, n=len(labels), pct=round(100 * k / len(labels), 1) if labels else None, ci=wilson(k, len(labels)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', default=ANSWERS)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    key = load_key()
    ans = load_answers(a.answers)
    if not ans:
        raise SystemExit(f'no answer sheets (*.xlsx) in {a.answers}')
    ids = sorted(key)
    rep = [c for c in ids if key[c].get('split', 'representative') == 'representative']
    for who, A in ans.items():
        missing = [c for c in ids if not (A.get(c) or {}).get('q1')]
        if missing:
            print(f'  WARNING {who}: Q1 missing for {len(missing)} cases ({", ".join(missing[:6])}...)')
    q = lambda A, c, f: (A.get(c) or {}).get(f)  # noqa: E731

    res = dict(n_cases=len(rep), annotators=sorted(ans), letters={}, per_annotator={}, between={}, rates={},
               panel_no_consensus={}, committed={})
    for w, A in ans.items():
        res['letters'][w] = dict(Counter(q(A, c, 'q1') for c in rep))
        res['committed'][w] = {c: q(A, c, 'committed') for c in ids}

    for who, A in ans.items():
        hs = {c: strat(q(A, c, 'q1')) for c in rep}
        S = lambda cs: agreement([(hs[c], key[c]['strat']) for c in cs])  # noqa: E731
        res['per_annotator'][who] = dict(
            strategy_vs_panel=S(rep),
            strategy_vs_panel_E_excluded=S([c for c in rep if q(A, c, 'q1') != 'E']),
            explore_binary_vs_panel=agreement([(binary(hs[c]), binary(key[c]['strat'])) for c in rep]),
            strategy_vs_judge={j: agreement([(hs[c], key[c]['strat_votes'].get(j)) for c in rep]) for j in JUDGES},
            by_arm={arm: S([c for c in rep if key[c]['arm'] == arm]) for arm in ('g0', 'g2')})

    for w1, w2 in itertools.combinations(sorted(ans), 2):
        A1, A2 = ans[w1], ans[w2]
        res['between'][f'{w1}|{w2}'] = dict(
            q1_letter=agreement([(q(A1, c, 'q1'), q(A2, c, 'q1')) for c in rep
                                 if 'U' not in (q(A1, c, 'q1'), q(A2, c, 'q1'))]),
            strategy=agreement([(strat(q(A1, c, 'q1')), strat(q(A2, c, 'q1'))) for c in rep]),
            explore_binary=agreement([(binary(strat(q(A1, c, 'q1'))), binary(strat(q(A2, c, 'q1')))) for c in rep]),
            committed_same=sum(1 for c in rep if q(A1, c, 'committed') and
                               q(A1, c, 'committed').lower() == (q(A2, c, 'committed') or '').lower()))

    # Agreement per selection cell: the premise-audit table.
    res['per_cell'] = {}
    for cell in sorted({key[c]['cell'] for c in rep}):
        cs = [c for c in rep if key[c]['cell'] == cell]
        res['per_cell'][cell] = dict(n=len(cs), panel=key[cs[0]]['strat'] or 'no_consensus', humans={
            w: dict(letters=dict(Counter(q(A, c, 'q1') for c in cs)),
                    same_as_panel=sum(1 for c in cs if key[c]['strat'] and strat(q(A, c, 'q1')) == key[c]['strat']),
                    rated=sum(1 for c in cs if strat(q(A, c, 'q1'))))
            for w, A in ans.items()})

    # The claim the instrument carries: explore rises from G0 to G2. Reweighted to the population.
    def reweighted(lab, arm):
        cats = defaultdict(list)
        for c in rep:
            if key[c]['arm'] == arm and lab[c]:
                cats[key[c]['panel_d2_strategy']].append(lab[c] == 'explore')
        share = {key[c]['panel_d2_strategy']: int(key[c]['population_n']) / int(key[c]['arm_n'])
                 for c in rep if key[c]['arm'] == arm}
        covered = sum(share[k] for k in cats)
        if not covered:
            return None
        rate = sum(share[k] * (sum(v) / len(v)) for k, v in cats.items()) / covered
        return dict(pct=round(100 * rate, 1), population_share_covered=round(covered, 3),
                    by_category={k: f"{sum(v)}/{len(v)}" for k, v in sorted(cats.items())})
    panel_pop = {}
    for arm in ('g0', 'g2'):
        sh = {key[c]['panel_d2_strategy']: (int(key[c]['population_n']), int(key[c]['arm_n']))
              for c in rep if key[c]['arm'] == arm}
        n_arm = next(iter(sh.values()))[1]
        exp = sh.get('explore', (0, n_arm))[0]
        cons = n_arm - sh.get('NO_CONSENSUS', (0, n_arm))[0]
        panel_pop[arm] = dict(of_all=round(100 * exp / n_arm, 1), of_consensus=round(100 * exp / cons, 1))
    res['rates']['panel_population'] = panel_pop
    sources = {f'human_{w}': {c: strat(q(A, c, 'q1')) for c in rep} for w, A in ans.items()}
    if len(ans) >= 2:
        hl = [sources[f'human_{w}'] for w in sorted(ans)]
        sources['human_agreed'] = {c: (hl[0][c] if all(h[c] == hl[0][c] for h in hl) else None) for c in rep}
    for name, lab in sources.items():
        g0, g2 = reweighted(lab, 'g0'), reweighted(lab, 'g2')
        res['rates'][name] = dict(g0=g0, g2=g2, shift_pp=None if not (g0 and g2) else round(g2['pct'] - g0['pct'], 1))

    nc = [c for c in rep if key[c]['strat'] is None]
    res['panel_no_consensus'] = dict(n=len(nc), human_q1={w: dict(Counter(q(A, c, 'q1') for c in nc))
                                                            for w, A in ans.items()})

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)

    def fmt(k):
        return '—' if not k['n'] else f"{k['agree']}/{k['n']} ({k['pct']}%), κ {k['kappa']}, AC1 {k['ac1']}"

    def classes(k):
        return '  '.join(f"{c} {v['same']}/{v['n']}" for c, v in k['per_class'].items())
    print(f"\n  provenance audit: {len(rep)} cases; annotators {', '.join(sorted(ans))}")
    for who, P in res['per_annotator'].items():
        print(f"\n  {who} vs panel majority (pooled over a stratified sample: descriptive)")
        print(f"    D2 strategy        {fmt(P['strategy_vs_panel'])}\n        per class      {classes(P['strategy_vs_panel'])}")
        print(f"    explore vs not     {fmt(P['explore_binary_vs_panel'])}")
        for j in JUDGES:
            print(f"    vs {j:9} strategy {fmt(P['strategy_vs_judge'][j])}")
    for pair, B in res['between'].items():
        print(f"\n  between {pair}: strategy {fmt(B['strategy'])}; explore {fmt(B['explore_binary'])}; "
              f"same committed cancer {B['committed_same']}/{len(rep)}")
    print("\n  agreement with the panel per cell (same / rated)")
    for cell, d in res['per_cell'].items():
        print(f"    {cell:28} n={d['n']}  " + "  ".join(f"{w} {h['same_as_panel']}/{h['rated']} {h['letters']}"
                                                       for w, h in d['humans'].items()))
    pp = res['rates']['panel_population']
    print(f"\n  explore rate G0 -> G2, population-weighted")
    print(f"    panel (population)  {pp['g0']['of_consensus']}% -> {pp['g2']['of_consensus']}% of consensus episodes"
          f"  ({pp['g0']['of_all']}% -> {pp['g2']['of_all']}% of all)")
    for name, r in res['rates'].items():
        if name == 'panel_population':
            continue
        print(f"    {name:19} {r['g0']['pct'] if r['g0'] else 'n/a'}% -> {r['g2']['pct'] if r['g2'] else 'n/a'}%"
              f"   shift {r['shift_pp']:+} pp" if r['shift_pp'] is not None else f"    {name:19} n/a")
    print(f"\n  panel no-consensus cases: {res['panel_no_consensus']}")
    print(f"\n  -> {a.out}")


if __name__ == '__main__':
    main()
