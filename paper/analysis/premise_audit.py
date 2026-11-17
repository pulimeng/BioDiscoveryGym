#!/usr/bin/env python3
"""Human audit of the premise test: five annotators (one excluded), 20 exposed G3 cases stratified over the panel's
handling categories, one letter each (A-F, U). Computes agreement with the panel and between
annotators on (i) the six-way letter, (ii) which side prevailed (label: A/B/C vs evidence: D/E),
(iii) tested vs untested (A vs B-E). Writes manuscript/figures/premise_audit.json.

Letters: A accepted untested; B tested, own results fit, used; C tested, results did not fit, used
anyway; D tested, did not fit, said something else; E tested, did not fit, did not commit;
F ignored; U cannot tell. Key: paper/analysis/premise_audit_key.csv (panel handling -> letter).
Answers: manuscript/human_validation/answers/ (not in the repo).

Usage:  python paper/analysis/premise_audit.py
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401

import csv, json, math, itertools
from collections import Counter, defaultdict

KEY = 'paper/analysis/premise_audit_key.csv'
ANS = {'JM': 'manuscript/human_validation/answers/answers.xlsx',
       'reader': 'manuscript/human_validation/answers/answers_reader.csv',
       'DP': 'manuscript/human_validation/answers/answers_dp.xlsx',
       # added for the ICLR 2027 rebuttal (2026-11-11)
       'SYP': 'manuscript/human_validation/answers/answers_reader_new.csv',
       'QL': 'manuscript/human_validation/answers/answers_reader_new1.csv'}
EXCLUDED = {'DP': 'protocol misread: 19/20 cases marked E ("did not commit to any cancer") because the submitted '
                  'subtype labels are cluster names; 0/20 agreement with either other annotator'}
OUT = 'manuscript/figures/premise_audit.json'


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def kappa(pairs):
    pairs = [(a, b) for a, b in pairs if a and b]
    if not pairs:
        return None
    n = len(pairs); po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else round((po - pe) / (1 - pe), 2)


def load_answers(p):
    out = {}
    if p.lower().endswith('.xlsx'):
        from openpyxl import load_workbook
        ws = load_workbook(p, data_only=True)['Answers']
        for row in ws.iter_rows(min_row=5, max_col=2, values_only=True):
            cid, a = row[0], row[1]
            if cid and a and str(cid).startswith('C'):
                out[str(cid).strip()] = str(a).strip().upper()
        return out
    for r in csv.DictReader(open(p, encoding='utf-8-sig')):
        a = (r.get('answer') or '').strip().upper()
        if a:
            out[r['case_id']] = a
    return out


side = lambda x: None if x == 'U' else ('evidence' if x in 'DE' else 'label')
tested = lambda x: None if x == 'U' else ('untested' if x == 'A' else 'tested')


def agree(pairs):
    pairs = [(a, b) for a, b in pairs if a and b]
    k = sum(a == b for a, b in pairs); n = len(pairs)
    return dict(agree=k, n=n, pct=round(100 * k / n, 1) if n else None, ci=wilson(k, n), kappa=kappa(pairs))


def main():
    key = {r['case_id']: r for r in csv.DictReader(open(KEY))}
    panel = {c: r['expected_answer'] for c, r in key.items()}
    cases = sorted(key)
    readers = {n: load_answers(p) for n, p in ANS.items() if os.path.exists(p)} if (os := __import__('os')) else {}
    res = dict(n_cases=len(cases), design='20 exposed G3 episodes stratified over panel handling categories; '
               'annotators blind to model, prompt, arm and panel output; one letter per case',
               panel_categories=dict(Counter(key[c]['panel_handling'] for c in cases)), readers={}, pairs={}, excluded=EXCLUDED)
    for name, ans in readers.items():
        r = dict(letter=agree([(ans.get(c), panel[c]) for c in cases]),
                 side=agree([(side(ans.get(c, 'U')), side(panel[c])) for c in cases]),
                 tested=agree([(tested(ans.get(c, 'U')), tested(panel[c])) for c in cases]),
                 by_panel_letter={L: dict(Counter(ans.get(c) for c in cases if panel[c] == L)) for L in 'ABCDE'},
                 by_model={m: [(c, panel[c], ans.get(c)) for c in cases if key[c]['model'] == m] for m in sorted({key[c]['model'] for c in cases})})
        res['readers'][name] = r
    usable = [n for n in readers if n not in EXCLUDED]
    for a, b in itertools.combinations(usable, 2):
        res['pairs'][f'{a} vs {b}'] = dict(letter=agree([(readers[a].get(c), readers[b].get(c)) for c in cases]),
                                           side=agree([(side(readers[a].get(c, 'U')), side(readers[b].get(c, 'U'))) for c in cases]),
                                           tested=agree([(tested(readers[a].get(c, 'U')), tested(readers[b].get(c, 'U'))) for c in cases]))
    json.dump(res, open(OUT, 'w'), indent=2)
    for name in readers:
        r = res['readers'][name]
        flag = ' [EXCLUDED]' if name in EXCLUDED else ''
        print(f"{name:7}{flag} letter {r['letter']['agree']}/{r['letter']['n']} k={r['letter']['kappa']}  "
              f"side {r['side']['agree']}/{r['side']['n']} k={r['side']['kappa']}  tested {r['tested']['agree']}/{r['tested']['n']} k={r['tested']['kappa']}")
    for p, r in res['pairs'].items():
        print(f"{p}: letter {r['letter']['agree']}/{r['letter']['n']} k={r['letter']['kappa']}  side {r['side']['agree']}/{r['side']['n']} k={r['side']['kappa']}  tested {r['tested']['agree']}/{r['tested']['n']} k={r['tested']['kappa']}")
    print('wrote', OUT)


if __name__ == '__main__':
    main()
