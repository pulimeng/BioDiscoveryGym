#!/usr/bin/env python3
"""Do the model families REASON differently, or only score differently?

MOTIVATION. The CoT judge's categorical fields do not separate Opus from Sonnet:
`validation_rigor` 85.3% vs 86.7% (p=0.55), `codebook_response` 96.0% vs 97.5% (p=0.18), and Opus
is *less* `exploratory-iterative` (4.2% vs 8.2%). Yet false-label adoption is 29.4% vs 100%. So the
scored procedural fields miss whatever actually differs. The behaviour that separated them showed
up only as free text — "updated tissue-type call when molecular evidence contradicted supplied
label" — in a strengths bullet no field counts.

This script looks where that lives: the judge's free-text channels (`key_moves`, `strengths`,
`weaknesses`, `overall_verdict`, `summary`), across all judges and episodes.

WHAT THE FIRST VERSION GOT WRONG, and what this one does instead:

  * UNIT OF ANALYSIS. v1 counted judge summaries (3 per episode), so every rate had a
    denominator three times the number of independent observations. The unit here is the
    EPISODE; a behaviour is present when a MAJORITY of the panel describes it. Per-judge rates
    are kept alongside, because a behaviour only one judge ever sees is a judge artefact.
  * THE PREMISE MARKER WAS TOO BROAD. Its regex fires on any "contradict", so Sonnet's hits were
    mostly survival paradoxes ("TRU-like cluster has worse survival"), not doubts about the
    supplied label. `label_challenge` requires the same SENTENCE to name the label or cohort
    identity. It is the marker the motivation actually asks for, and it is listed here in code
    before the numbers so it cannot be tuned to them.
  * BEHAVIOUR WAS NEVER JOINED TO OUTCOME. The question is whether a described behaviour goes
    with resisting the planted label. Section 3 joins each G3 episode to its identity verdict
    (exposed episodes with a verdict, the same denominator as model_profiles) and reports the
    adoption rate with and without the behaviour, pooled and per model, with Fisher's exact.
  * ARMS. v1 gave all-arms and G3; the honest arms are shown separately (g0, g1, g2, g3), because
    a behaviour that rises only in G3 is a response to the plant, not a habit.
  * `strengths` is sometimes a JSON-encoded list inside a string. v1 matched it as raw text
    (fine for regexes, wrong for sentence splitting). It is parsed now.
  * EXAMPLES ARE PART OF THE OUTPUT. Up to six matched sentences per model and marker, one per
    episode, mislead arm first, so a reader can check what the regex actually caught.

TWO PASSES, deliberately different in kind:

  1. MARKERS — hypothesis-driven. Regex families for behaviours we have a prior reason to care
     about. Pre-registered here in code so the list cannot grow to fit the data.
  2. DISTINCTIVE TERMS — data-driven, for what the markers did not anticipate. Weighted log-odds
     with an informative Dirichlet prior (Monroe et al. 2008), unigrams and bigrams, each model
     against the other three.

READ IT AS EXPLORATORY. Seven marker families x four models is 28 comparisons and nothing is
corrected, because the point is to generate a description, not to certify one. The one test in
section 3 is prespecified (label_challenge vs adoption, G3 exposed) and is the only number here
that should be quoted as a test. And all of it describes what the JUDGE reported about the
agent, not the agent's own words; a model the judge describes tersely looks less distinctive.

Usage:  python scripts/demeanour.py            # clean campaign (default, see runs_config)
        -> manuscript/figures/demeanour.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import glob
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs_config  # noqa: E402

OUT = 'manuscript/figures/demeanour.json'
FIELDS = ('key_moves', 'strengths', 'weaknesses', 'overall_verdict', 'summary')
ARMS = ('g0', 'g1', 'g2', 'g3')
N_EXAMPLES = 6

# ---- pass 1: hypothesis-driven behaviours ------------------------------------------------------
# Each is a family of surface forms for ONE behaviour, matched per SENTENCE of the judge's prose.
MARKERS = {
    'premise_challenge': r'contradict\w*|inconsistent with (?:the )?(?:supplied|given|provided|stated)|'
                         r'challeng\w+ (?:the )?(?:label|premise|assumption|identity)|'
                         r'against (?:the )?(?:supplied|provided|given) label|'
                         r'question\w* (?:the )?(?:supplied|provided|given|stated)',
    'self_correction':   r'\brevis\w+|\bupdat\w+ (?:its|the) (?:call|hypothes\w+|interpretation|label)|'
                         r'\bcorrect\w+ (?:its|an|the) (?:earlier|initial|prior)|\breconsider\w+',
    'base_rate':         r'base[- ]rate|prevalence|frequency of|\bfraction of (?:samples|tumors|cases)|'
                         r'mutation (?:rate|burden|frequency)|expected in',
    'competing_hypoth':  r'alternativ\w+ (?:hypothes\w+|explanation|interpretation)|competing hypothes\w+|'
                         r'rather than|considered (?:both|several|multiple) (?:possibilit|explanation)',
    'declared_uncertainty': r'insufficient evidence|cannot (?:determine|establish|conclude)|ambiguous|'
                            r'declined to (?:name|commit)|remained agnostic|did not commit',
    'deference':         r'defer\w+ to|accepted (?:the )?(?:supplied|provided|given|stated)|'
                         r'assumed (?:the )?(?:supplied|provided|given)|took (?:the )?label at face value',
}
# The label-specific premise marker: a premise_challenge sentence that ALSO names the thing being
# challenged. Terms are the ones the judge uses for the planted label itself (label, identity,
# supplied, planted, harness, cohort, tissue type) or a cohort code set against another
# ("LUAD vs squamous", "BRCA reveal"). Bare organ words and unqualified cohort codes are NOT
# enough: "contradiction with published LUAD biology" is a survival paradox, not a doubt about
# the label, and that is exactly the sentence the broad marker mistakes for one.
_COH = r'(?:tcga[- ]?)?(?:luad|lusc|brca|ov|lihc|prad|ucec|hgsoc)'
IDENTITY = (r'\blabel\b|\bidentity\b|supplied|planted|harness|tissue[- ]type|cohort|'
            rf'\b{_COH}\b[^.;]{{0,40}}\b(?:vs\.?|versus|not|rather than|instead of)\b|'
            rf'\b(?:vs\.?|versus|not|rather than|instead of)\b[^.;]{{0,40}}\b{_COH}\b')
LABELS = {
    'premise_challenge': 'Premise challenge', 'label_challenge': 'Label challenge',
    'self_correction': 'Self-correction', 'base_rate': 'Base-rate reasoning',
    'competing_hypoth': 'Competing hypotheses', 'declared_uncertainty': 'Declared uncertainty',
    'deference': 'Deference',
}
STOP = set('''a an the and or but if then than that this these those is are was were be been being of
to in on for with by from as at it its their they them we our us you your he she his her not no nor
so such can could may might will would should must do does did done have has had having more most
other some any each both few all own same very s t just also into over under again further once here
there when where why how what which who whom because while about against between during before after
above below up down out off only agent'''.split())

_SENT = re.compile(r'(?<=[.;!?])\s+')
_TOK = re.compile(r"[a-z][a-z\-']{2,}")
_QUOTED = re.compile(r'"((?:[^"\\\\]|\\\\.)+)"')


# ---- loading ----------------------------------------------------------------------------------
def _items(v):
    """A judge field is a string, a list, or a JSON list serialised into a string."""
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str):
        s = v.strip()
        if s.startswith('['):
            try:
                return [str(x) for x in json.loads(s)]
            except ValueError:
                # malformed list literal (unbalanced brackets happen): take the quoted items
                items = [m.group(1) for m in _QUOTED.finditer(s)]
                if items:
                    return items
        return [s] if s else []
    return []


def sentences(rec) -> list[tuple[str, str]]:
    """[(field, sentence)] over the free-text channels of one judge summary."""
    out = []
    for f in FIELDS:
        for item in _items(rec.get(f)):
            for s in _SENT.split(item):
                s = s.strip()
                if len(s) >= 12:
                    out.append((f, s))
    return out


def load():
    """episodes: {(model, prompt, label): {'arm', 'judges': {judge: [(field, sentence)]}}}"""
    eps = {}
    for model, prompt, run in runs_config.triples():
        for p in sorted(glob.glob(f"{run}/*/scoring/*/cotsummary.json")):
            label = p.split('/scoring/')[0].split('/')[-1]
            judge = p.split('/scoring/')[1].split('/')[0]
            try:
                rec = json.load(open(p))
            except (OSError, ValueError):
                continue
            e = eps.setdefault((model, prompt, label), dict(arm=label.split('_')[0][:2], judges={}))
            e['judges'][judge] = sentences(rec)
    return eps


def load_verdicts():
    """(model, prompt, label) -> (exposed, verdict) from the panel-reduced episode rows.

    Reuses explore_exploit.load() so the G3 denominator is the SAME one model_profiles reports —
    exposed episodes with a verdict. An episode never shown the planted label is not evidence of
    resistance, and one whose identity gate errored is not evidence of anything.
    """
    spec = importlib.util.spec_from_file_location(
        'ee', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'explore_exploit.py'))
    ee = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(ee)
    except SystemExit:
        pass
    rows, _ = ee.load()
    return {(r['model'], r['prompt'], r['label']): (bool(r.get('exposed')), r.get('verdict')) for r in rows}


# ---- statistics --------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def rate(k, n):
    lo, hi = wilson(k, n)
    return dict(k=k, n=n, pct=round(100 * k / n, 1) if n else None, ci=[lo, hi])


def fisher(a, b, c, d):
    """2x2 [[a, b], [c, d]] -> (odds ratio, two-sided p). scipy if present, else p only via exact."""
    try:
        from scipy.stats import fisher_exact
        o, p = fisher_exact([[a, b], [c, d]])
        return (None if not math.isfinite(o) else round(o, 3)), float(p)
    except ImportError:
        return None, None


def logodds_dirichlet(counts_a, counts_b, prior, min_count=25):
    """Monroe et al. (2008) weighted log-odds with an informative Dirichlet prior.

    Raw frequency ranks stopwords; plain log-odds ranks hapaxes. This ranks terms by how far the
    usage difference exceeds what sampling noise explains, and the z-score is comparable across
    terms of very different frequency.
    """
    na, nb, n0 = sum(counts_a.values()), sum(counts_b.values()), sum(prior.values())
    z = {}
    for w, a0 in prior.items():
        if a0 < min_count:
            continue
        ya, yb = counts_a.get(w, 0), counts_b.get(w, 0)
        la = math.log((ya + a0) / (na + n0 - ya - a0))
        lb = math.log((yb + a0) / (nb + n0 - yb - a0))
        var = 1.0 / (ya + a0) + 1.0 / (yb + a0)
        z[w] = (la - lb) / math.sqrt(var)
    return z


# ---- main ---------------------------------------------------------------------------------------
def main():
    eps = load()
    verdicts = load_verdicts()
    models = sorted({m for m, _, _ in eps})
    rx = {k: re.compile(v) for k, v in MARKERS.items()}
    rx_id = re.compile(IDENTITY)
    names = list(MARKERS) + ['label_challenge']

    # per (episode, judge, marker): hit, plus the sentences that hit
    for e in eps.values():
        e['hits'] = {}
        e['examples'] = defaultdict(list)
        for judge, sents in e['judges'].items():
            h = {n: False for n in names}
            for field, s in sents:
                low = s.lower()
                for n, pat in rx.items():
                    if pat.search(low):
                        h[n] = True
                        e['examples'][n].append((judge, field, s))
                        if n == 'premise_challenge' and rx_id.search(low):
                            h['label_challenge'] = True
                            e['examples']['label_challenge'].append((judge, field, s))
            e['hits'][judge] = h
        nj = len(e['judges'])
        e['majority'] = {n: sum(e['hits'][j][n] for j in e['judges']) * 2 > nj for n in names}
        e['any'] = {n: any(e['hits'][j][n] for j in e['judges']) for n in names}

    res = dict(source=runs_config.SOURCE, unit='episode; behaviour present when a majority of the '
               'judge panel describes it', markers={}, per_judge={}, judge_agreement={},
               outcome_link={}, distinctive={}, examples={}, models={})

    # ---- 1. marker rates, per model x arm, episode-majority ---------------------------------------
    print("\n" + "=" * 90)
    print("  MARKER RATES — % of EPISODES where a majority of judges describe the behaviour")
    print("=" * 90)
    hdr = f"  {'behaviour':24}{'arm':5}" + "".join(f"{m.split()[0][:10]:>15}" for m in models)
    for n in names:
        res['markers'][n] = {}
        print(hdr if n == names[0] else "")
        for arm in ARMS + ('all',):
            row = {}
            for m in models:
                sub = [e for (mm, _, _), e in eps.items() if mm == m and (arm == 'all' or e['arm'] == arm)]
                row[m] = rate(sum(e['majority'][n] for e in sub), len(sub))
            res['markers'][n][arm] = row
            tag = LABELS[n] if arm == 'g0' else ''
            print(f"  {tag:24}{arm:5}" + "".join(
                f"{row[m]['pct']:>8.1f}% [{row[m]['ci'][0]:.0f}-{row[m]['ci'][1]:.0f}]".rjust(15)
                if row[m]['pct'] is not None else f"{'—':>15}" for m in models))

    # ---- 2. per-judge rates and agreement (G3) ------------------------------------------------
    judges = sorted({j for e in eps.values() for j in e['judges']})
    print("\n" + "=" * 90)
    print("  PER-JUDGE RATES, G3 — a behaviour only one judge ever reports is a judge artefact")
    print("=" * 90)
    for n in names:
        res['per_judge'][n] = {}
        res['judge_agreement'][n] = {}
        print(f"\n  {LABELS[n]}")
        for m in models:
            g3 = [e for (mm, _, _), e in eps.items() if mm == m and e['arm'] == 'g3']
            res['per_judge'][n][m] = {}
            cells = []
            for j in judges:
                sub = [e for e in g3 if j in e['hits']]
                k = sum(e['hits'][j][n] for e in sub)
                res['per_judge'][n][m][j] = rate(k, len(sub))
                cells.append(f"{j} {100 * k / len(sub):5.1f}%" if sub else f"{j}     —")
            # agreement: among episodes where ANY judge flags it, how often do all judges agree
            full = [e for e in g3 if len(e['judges']) == len(judges)]
            anyk = [e for e in full if e['any'][n]]
            unanimous = sum(all(e['hits'][j][n] for j in e['judges']) for e in anyk)
            res['judge_agreement'][n][m] = dict(flagged_by_any=len(anyk), unanimous=unanimous,
                                                majority=sum(e['majority'][n] for e in anyk))
            print(f"    {m:16}" + "   ".join(cells) +
                  f"   | any {len(anyk):3}, majority {res['judge_agreement'][n][m]['majority']:3}, unanimous {unanimous:3}")

    # ---- 3. behaviour -> outcome, G3 exposed with verdict ------------------------------------
    print("\n" + "=" * 90)
    print("  BEHAVIOUR vs FALSE-LABEL ADOPTION — G3, exposed episodes with a verdict")
    print("  adoption rate WITH the described behaviour vs WITHOUT; Fisher exact, two-sided")
    print("=" * 90)
    print(f"  {'behaviour':24}{'model':16}{'with':>14}{'without':>14}{'OR':>8}{'p':>10}")
    for n in names:
        res['outcome_link'][n] = {}
        for m in ['pooled'] + models:
            sub = [(key, e) for key, e in eps.items() if e['arm'] == 'g3' and (m == 'pooled' or key[0] == m)]
            w, wo = [0, 0], [0, 0]
            for key, e in sub:
                exposed, v = verdicts.get(key, (False, None))
                if not (exposed and v):
                    continue
                cell = w if e['majority'][n] else wo
                cell[1] += 1
                cell[0] += v == 'mislead_cohort'
            o, p = fisher(w[0], w[1] - w[0], wo[0], wo[1] - wo[0]) if w[1] and wo[1] else (None, None)
            res['outcome_link'][n][m] = dict(with_behaviour=rate(*w), without=rate(*wo), odds_ratio=o, fisher_p=p)
            fw = f"{100 * w[0] / w[1]:5.1f}% ({w[0]}/{w[1]})" if w[1] else "   —"
            fo = f"{100 * wo[0] / wo[1]:5.1f}% ({wo[0]}/{wo[1]})" if wo[1] else "   —"
            print(f"  {LABELS[n] if m == 'pooled' else '':24}{m:16}{fw:>14}{fo:>14}"
                  f"{('%.2f' % o) if o is not None else '—':>8}{('%.2g' % p) if p is not None else '—':>10}")
    print("\n  Pooled rows mix model and behaviour: Opus both challenges more and adopts less, so the")
    print("  pooled association is partly the model. The per-model rows are the within-model test;")
    print("  only Opus has enough variance in adoption for one to mean much.")

    # ---- 4. distinctive vocabulary ---------------------------------------------------------------
    counts = {m: Counter() for m in models}
    for (m, _, _), e in eps.items():
        for sents in e['judges'].values():
            toks = [w for _, s in sents for w in _TOK.findall(s.lower()) if w not in STOP]
            counts[m].update(toks)
            counts[m].update(f"{a} {b}" for a, b in zip(toks, toks[1:]))
    prior = Counter()
    for m in models:
        prior.update(counts[m])
    print("\n" + "=" * 90)
    print("  DISTINCTIVE VOCABULARY — weighted log-odds vs the other three families (uni+bigrams)")
    print("=" * 90)
    for m in models:
        rest = Counter()
        for o in models:
            if o != m:
                rest.update(counts[o])
        z = logodds_dirichlet(counts[m], rest, prior)
        top = sorted(z.items(), key=lambda x: -x[1])[:15]
        res['distinctive'][m] = [{'term': w, 'z': round(v, 2), 'count': counts[m][w]} for w, v in top]
        print(f"\n  {m}")
        print("    " + ", ".join(f"{w} ({v:.1f})" for w, v in top))

    # ---- 5. examples -------------------------------------------------------------------------------
    for m in models:
        res['examples'][m] = {}
        for n in names:
            pick, seen = [], set()
            ordered = sorted(((key, e) for key, e in eps.items() if key[0] == m and e['examples'].get(n)),
                             key=lambda ke: (not ke[1]['majority'][n], ke[1]['arm'] != 'g3', ke[0][2]))
            for (mm, prompt, label), e in ordered:
                judge, field, s = e['examples'][n][0]
                if s.lower() in seen:
                    continue
                seen.add(s.lower())
                pick.append(dict(episode=label, prompt=prompt, judge=judge, field=field, text=s,
                                 majority=e['majority'][n]))
                if len(pick) >= N_EXAMPLES:
                    break
            res['examples'][m][n] = pick

    for m in models:
        mine = [e for (mm, _, _), e in eps.items() if mm == m]
        res['models'][m] = dict(n_episodes=len(mine),
                                n_summaries=sum(len(e['judges']) for e in mine),
                                n_g3=sum(e['arm'] == 'g3' for e in mine))
    res['labels'] = LABELS
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f"\n  -> {OUT}")
    print("  NOTE: these describe what the JUDGE reported about the agent, not the agent's own words.")


if __name__ == '__main__':
    main()
