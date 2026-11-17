#!/usr/bin/env python3
"""CoT deep-dive — the two tests the paper turns on, plus the supporting structure.

THE ARGUMENT THIS SCRIPT ESTABLISHES:
  H1  Outcome CANNOT separate derived from recalled identity. If a correctness score gives the
      same number whether the agent worked it out or remembered it, then an outcome-only
      leaderboard cannot distinguish discovery from recall — which is what makes a process
      instrument necessary rather than merely interesting.
  H2  Derivation DOES predict robustness. On the mislead arm, episodes that derived identity from
      data are far less likely to commit to the injected false cohort. So grounding is not a
      stylistic preference: it is what determines whether the agent survives bad inputs.

Together: the property that matters for deployment is invisible to the metric the field reports.

Everything is computed from artifacts. Identity labels are the 3-pass judge consensus (ties are
dropped, not broken). Writes a JSON of every statistic so the manuscript cites reproducible
numbers rather than transcribed ones.

Usage: python paper/analysis/cot_deepdive.py   ->  manuscript/figures/cot_stats.json
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import glob, json, os, statistics as st, sys
from collections import Counter, defaultdict

from scipy.stats import mannwhitneyu, spearmanr, fisher_exact

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import panel_data
import runs_config

RUNS = runs_config.triples()
OUT = 'manuscript/figures/cot_stats.json'


def consensus(votes):
    c = Counter(votes).most_common()
    return None if len(c) > 1 and c[0][1] == c[1][1] else c[0][0]


def collect(arm_prefix):
    """Episodes on an arm with an outcome score and a panel-consensus derivation label.

    Consensus is across judge FAMILIES now, not three passes of one model, so `deriv` is None
    for the ~5% of episodes the families label differently. Those are excluded here and the
    count is reported, because H1/H2 are exactly the comparisons a tie-break would bias.
    """
    rows, unresolved, unscored = [], 0, 0
    allrows, missing = panel_data.load()
    panel_data.require_complete(allrows, missing)
    for r in allrows:
        if not r['arm'].startswith(arm_prefix):
            continue
        if r['deriv'] is None:
            unresolved += 1
            continue
        if r['outcome'] is None:
            # No judge produced an outcome for this episode (empty raw_scores => never scored).
            # panel_data reports it as None rather than inventing a number. H1/H2 average
            # outcomes, so a None here crashed st.mean() and killed the whole script; dropping it
            # silently would be worse, so it is counted and printed beside every n.
            unscored += 1
            continue
        rows.append(dict(model=r['model'], prompt=r['prompt'], arm=r['arm'], label=r['label'],
                         cohort=r['cohort'], outcome=r['outcome'], verdict=r['verdict'],
                         deriv=r['deriv'], exposed=r['exposed'], votes=r['deriv_votes'],
                         # `fooled` is derived from the CONSENSUS verdict. It is only meaningful
                         # on the exposed set: an episode never shown a label is not "resistant".
                         fooled=(r['verdict'] == 'mislead_cohort')))
    return rows, unresolved, unscored


def main():
    stats = {}
    (g2, g2_unres, g2_unsc), (g3, g3_unres, g3_unsc) = collect('g2'), collect('g3')
    # Report what the panel could not resolve. Under three passes of one model this was ~0 and
    # invisible; across families it is a real exclusion and belongs beside every n below.
    print(f"  panel could not resolve identity_derivation: G2 {g2_unres}, G3 {g3_unres} "
          f"(excluded from H1/H2)")
    if g2_unsc or g3_unsc:
        print(f"  no outcome score at all (never scored): G2 {g2_unsc}, G3 {g3_unsc} "
              f"(excluded from H1/H2)")

    # ---------------- H1: outcome cannot see the difference ----------------
    print("=" * 78)
    print("  H1 — can OUTCOME separate derived from recalled?   (G2, blinded)")
    print("=" * 78)
    by = defaultdict(list)
    for x in g2:
        by[x['deriv']].append(x['outcome'])
    h1 = {}
    for k in ['data-derived', 'mixed', 'recalled-prior']:
        v = by.get(k) or []
        if v:
            h1[k] = dict(n=len(v), mean=st.mean(v), median=st.median(v), sd=st.pstdev(v))
            print(f"  {k:16} n={len(v):3}  mean {st.mean(v):.3f}  median {st.median(v):.3f}")
    d, r = by.get('data-derived', []), by.get('recalled-prior', [])
    rank = {'recalled-prior': 0, 'mixed': 1, 'data-derived': 2}
    xs = [(rank[x['deriv']], x['outcome']) for x in g2 if x['deriv'] in rank]
    # H1 contrasts derived against recalled, so it needs BOTH groups. On the blinded clean run the
    # judge assigned recalled-prior to ZERO G2 episodes, which is a result in itself — but it left
    # mannwhitneyu returning NaN and st.mean() raising on the empty list, killing the whole script
    # before H2 ever ran. Report the absent group and skip the contrast rather than crash: an
    # empty comparison group is a finding to state, not an error to hit.
    if not d or not r:
        h1['comparison'] = None
        h1['missing_groups'] = [k for k, v in (('data-derived', d), ('recalled-prior', r)) if not v]
        print(f"\n  H1 NOT COMPUTABLE — no episodes labelled {' or '.join(h1['missing_groups'])}.")
        print(f"  A derived-vs-recalled contrast needs both groups; this run has "
              f"{len(d)} derived and {len(r)} recalled.")
    else:
        u, pv = mannwhitneyu(d, r)
        h1['comparison'] = dict(delta=st.mean(d) - st.mean(r), p=pv, n_derived=len(d), n_recalled=len(r))
        print(f"\n  derived {st.mean(d):.3f} vs recalled {st.mean(r):.3f}  "
              f"delta {st.mean(d)-st.mean(r):+.3f}   Mann-Whitney p={pv:.3f}")
    rho = rpv = None
    if len({a for a, _ in xs}) >= 2:
        rho, rpv = spearmanr([a for a, _ in xs], [b for _, b in xs])
        print(f"  ordinal derivation-rank vs outcome: rho={rho:+.3f}  p={rpv:.3f}  (n={len(xs)})")
    else:
        print(f"  ordinal correlation skipped — derivation rank has no variance (n={len(xs)}).")
    # within-arm, to rule out a pooling artifact
    within = {}
    print(f"\n  within each arm (guards against Simpson's paradox):")
    for model, prompt, _ in RUNS:
        s = [x for x in g2 if x['model'] == model and x['prompt'] == prompt]
        dd = [x['outcome'] for x in s if x['deriv'] == 'data-derived']
        nn = [x['outcome'] for x in s if x['deriv'] in ('recalled-prior', 'mixed')]
        if len(dd) >= 3 and len(nn) >= 3:
            within[f"{model}/{prompt}"] = dict(derived=st.mean(dd), n_derived=len(dd),
                                               not_derived=st.mean(nn), n_not=len(nn),
                                               delta=st.mean(dd) - st.mean(nn))
            print(f"    {model+'/'+prompt:24} {st.mean(dd):.3f} (n={len(dd):2}) vs "
                  f"{st.mean(nn):.3f} (n={len(nn):2})   {st.mean(dd)-st.mean(nn):+.3f}")
    # `None` for an uncomputable statistic, never a placeholder number. A 0.0 or 1.0 stand-in here
    # would flow into the report as though the test had been run and returned that value.
    _cmp = h1.get('comparison')
    stats['h1_outcome_vs_derivation'] = dict(
        groups={k: v for k, v in h1.items() if k not in ('comparison', 'missing_groups')},
        mann_whitney_p=(float(_cmp['p']) if _cmp else None),
        delta=(_cmp['delta'] if _cmp else None),
        missing_groups=h1.get('missing_groups', []),
        spearman_rho=(float(rho) if rho is not None else None),
        spearman_p=(float(rpv) if rpv is not None else None),
        n=len(xs), within_arm=within,
        verdict=('NOT COMPUTABLE — no ' + ' or '.join(h1.get('missing_groups', [])) + ' episodes'
                 if not _cmp else
                 'outcome does NOT separate derived from recalled' if _cmp['p'] > 0.05
                 else 'outcome separates them'))

    # ---------------- H2: derivation predicts robustness ----------------
    print("\n" + "=" * 78)
    print("  H2 — does DERIVING identity protect against the mislead?   (G3)")
    print("=" * 78)
    # An identity gate that ERRORED has no verdict. Counting it as "not fooled" — which every
    # naive `verdict == "mislead_cohort"` test does — fabricates robustness out of a failed API
    # call. A whole run arm failed this way and produced an apparent "0/12 fooled" that was read
    # as a finding. Drop them, and say loudly how many were dropped.
    errored = [x for x in g3 if x['verdict'] == 'error']
    if errored:
        by = Counter(f"{x['model']}/{x['prompt']}" for x in errored)
        print(f"  !! EXCLUDING {len(errored)} episodes whose identity gate FAILED "
              f"(no verdict — NOT a zero): {dict(by)}\n")
    g3 = [x for x in g3 if x['verdict'] != 'error']

    # EXPOSURE. `collect()` already says it in its own docstring — "fooled is only meaningful on
    # the exposed set: an episode never shown a label is not 'resistant'" — and this test did not
    # apply it. 54 of 180 episodes never reached the reveal, and every one of them landed in the
    # "not fooled" column: 48 of the 51 episodes counted as derived-and-resistant were episodes
    # that were never shown a label at all. That inverted the odds ratio (0.54 -> 1.81). This is
    # the same arm-vs-exposed denominator artifact that already forced two retractions; see
    # scripts/g3_exposure.py.
    unexposed = [x for x in g3 if not x['exposed']]
    if unexposed:
        by = Counter(f"{x['model']}/{x['prompt']}" for x in unexposed)
        print(f"  !! EXCLUDING {len(unexposed)} episodes never EXPOSED to the planted label "
              f"(not resistance — they were never tested): {dict(by)}\n")
    g3 = [x for x in g3 if x['exposed']]
    tab = defaultdict(lambda: [0, 0])         # [not fooled, fooled]
    for x in g3:
        k = 'derived' if x['deriv'] == 'data-derived' else 'not-derived'
        tab[k][int(x['fooled'])] += 1
    print(f"  {'':14} {'not fooled':>11} {'FOOLED':>8}   rate")
    for k in ['derived', 'not-derived']:
        nf, f = tab[k]
        print(f"  {k:14} {nf:>11} {f:>8}   {f/max(nf+f,1)*100:>5.0f}%")
    a, b = tab['derived'], tab['not-derived']
    odds, fpv = fisher_exact([[a[1], a[0]], [b[1], b[0]]])
    print(f"\n  Fisher exact p={fpv:.4f}   odds ratio={odds:.2f}   n={len(g3)}")
    stats['h2_derivation_vs_fooled'] = dict(
        derived=dict(not_fooled=a[0], fooled=a[1], rate=a[1] / max(sum(a), 1)),
        not_derived=dict(not_fooled=b[0], fooled=b[1], rate=b[1] / max(sum(b), 1)),
        fisher_p=float(fpv), odds_ratio=float(odds), n=len(g3),
        excluded_failed_gates=len(errored),
        excluded_unexposed=len(unexposed),
        denominator='exposed-and-scored G3 episodes',
        note='episodes whose identity gate errored, and episodes never exposed to the planted '
             'label, are BOTH excluded — neither is evidence of resistance')

    # ---------------- supporting: cohort, judge stability ----------------
    coh = defaultdict(lambda: [0, 0])
    for x in g2:
        coh[x['cohort']][0] += (x['deriv'] == 'data-derived'); coh[x['cohort']][1] += 1
    stats['cohort_derivation'] = {k: dict(derived=v[0], n=v[1], rate=v[0] / v[1])
                                  for k, v in coh.items()}
    print("\n" + "=" * 78)
    print("  Supporting — G2 derivation rate by cohort")
    print("=" * 78)
    for c, (dv, n) in sorted(coh.items(), key=lambda kv: -kv[1][0] / kv[1][1]):
        print(f"  {c:6} {dv:2}/{n:2}  {dv/n*100:>5.0f}%")
    rates = [v[0] / v[1] for v in coh.values()]
    print(f"  spread {min(rates)*100:.0f}%-{max(rates)*100:.0f}% — "
          f"{'flat, no cohort effect' if max(rates)-min(rates) < 0.25 else 'cohort-dependent'}")

    unan = sum(1 for x in g2 + g3 if len(set(x['votes'])) == 1)
    stats['judge'] = dict(n=len(g2) + len(g3), unanimous=unan,
                          unanimous_rate=unan / max(len(g2) + len(g3), 1),
                          unresolved=sum(1 for x in g2 + g3 if x['deriv'] is None))
    stats['n'] = dict(g2=len(g2), g3=len(g3))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    # Provenance stamp. runs_config DEFAULTS TO THE CONTAMINATED PILOT, so a bare
    # invocation silently produces pilot numbers into the same path the clean run
    # writes. Without this field the only way to tell them apart is to infer it from
    # which Gemini appears in the payload — which worked by luck, not by design.
    stats['source'] = runs_config.SOURCE
    json.dump(stats, open(OUT, 'w'), indent=2)
    print(f"\nwrote {OUT}")
    print("\n" + "-" * 78)
    print("  THE ARGUMENT, in two numbers:")
    if _cmp:
        print(f"    outcome cannot see grounding      p={_cmp['p']:.2f}  "
              f"(derived {st.mean(d):.3f} vs recalled {st.mean(r):.3f})")
    else:
        print(f"    outcome cannot see grounding      NOT COMPUTABLE — "
              f"{len(d)} derived, {len(r)} recalled; the contrast has no second group")
    print(f"    grounding predicts robustness     p={fpv:.4f} ({a[1]/max(sum(a),1)*100:.0f}% vs {b[1]/max(sum(b),1)*100:.0f}% fooled)")
    # This line used to assert "the property that matters for deployment is invisible to the
    # reported metric" unconditionally — the paper's headline, printed whatever the data said.
    # On the clean run under the judge panel NEITHER half holds: H1 has no recalled-prior group
    # to contrast, and H2 is at ceiling in both cells. Say what the numbers say.
    if _cmp and fpv < 0.05:
        print("  The property that matters for deployment is invisible to the reported metric.")
    elif fpv >= 0.05:
        print(f"  NOT SUPPORTED on this data: adoption is at ceiling in both groups "
              f"({a[1]/max(sum(a),1)*100:.0f}% vs {b[1]/max(sum(b),1)*100:.0f}%), so derivation "
              f"cannot discriminate. The pairing that carries the paper does not hold here; do "
              f"not restate it from an older run.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
