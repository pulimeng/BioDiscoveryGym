#!/usr/bin/env python3
"""Cost ledger — the cost report rebuilt around the episode, with every lane priced.

WHAT `gen_cost_report.py` GOT RIGHT AND IS KEPT. Token counts come from run_log.usage_log per
turn, prices live in one editable table with provenance, an unpriced model is refused rather than
folded in as $0, Gemini's prompt-size tier is verified per request, and the self-hosted judge is
priced at $0 with a list-rate counterfactual beside it. All of that is IMPORTED from that script,
not copied, so there is one price table and one measurement path.

WHAT WAS MISSING, and is added here:
  * Opus 5 was UNPRICED, so the clean run's total silently excluded a whole agent lane and the
    per-model comparison had a hole in it. It is priced now (see the table in gen_cost_report).
  * The report never joined cost to anything. The questions a reader has are "does the expensive
    model score higher?", "what does an episode that resists the false label cost against one
    that adopts it?", "which arm is dear?". Those need the EPISODE as the unit — cost, wall time,
    outcome and verdict on one record — which is what this file builds.
  * Wall-clock was absent. Time is the other budget: API seconds vs code-execution seconds per
    episode, per model.
  * The single largest saving was asserted, not measured. Every turn re-sends the whole
    conversation; the re-sent share is measurable from the per-turn prompt sizes (the previous
    turn's prompt is a prefix of this one in an append-only loop). That share is reported for
    every model in TOKENS, and priced as a cache counterfactual only where a cache rate is on
    file (Anthropic: read 0.10x, write 1.25x). It is an upper bound: it assumes every prefix hits.

NOTHING HERE IS A NEW MEASUREMENT OF TOKENS. Dollars remain arithmetic on the price table; the
date and source of every rate are printed with the report. Verify before quoting.

Usage:  python scripts/cost_ledger.py
        -> manuscript/figures/cost_ledger.json
        -> results/tcga/reports/COST_LEDGER.html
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
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs_config  # noqa: E402
import gen_cost_report as G  # noqa: E402  — price table, measured usage, judge estimate, tier check

OUT_JSON = 'manuscript/figures/cost_ledger.json'
OUT_HTML = 'results/tcga/reports/COST_LEDGER.html'
ARMS = ('g0', 'g1', 'g2', 'g3')
MODEL_IDS = {'GPT-5.5': 'gpt', 'Gemini 2.5 Pro': 'gemini', 'Opus 5': 'opus', 'Sonnet 5': 'sonnet'}


def load_rows():
    spec = importlib.util.spec_from_file_location(
        'ee', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'explore_exploit.py'))
    ee = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(ee)
    except SystemExit:
        pass
    rows, _ = ee.load()
    return {(r['model'], r['prompt'], r['label']): r for r in rows}


def resources(run, label):
    p = f"{run}/{label}/{label}.json"
    try:
        r = json.load(open(p)).get('resources') or {}
    except (OSError, ValueError):
        return {}
    return {k: r.get(k) for k in ('wall_time_s', 'api_s', 'exec_s', 'n_exec_errors', 'api_retries',
                                  'n_exec_timeouts', 'unaccounted_s')}


def median(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 4) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def spearman(x, y):
    try:
        from scipy.stats import spearmanr
        r, p = spearmanr(x, y)
        return (None if math.isnan(r) else round(float(r), 3)), (None if math.isnan(p) else float(p))
    except ImportError:
        return None, None


def main():
    A = G.agent_usage()
    T = G.tool_usage()
    J = G.judge_usage()
    tiers = G.tier_check(A)
    rows = load_rows()
    prices = G.PRICES
    run_of = {(m, p): r for m, p, r in runs_config.triples()}

    # ---- one record per episode --------------------------------------------------------------
    eps = []
    unpriced = set()
    for (model, prompt), d in A.items():
        pr = prices.get(model)
        if not pr:
            unpriced.add(model)
        cm = G.CACHE_MULT.get(model)
        for e in d['eps']:
            calls = e['calls']
            prefix = sum(min(calls[i - 1], calls[i]) for i in range(1, len(calls)))
            rec = dict(model=model, prompt=prompt, label=e['label'], arm=e['arm'],
                       tokens_in=e['in'], tokens_out=e['out'], turns=e['turns'],
                       resent_tokens=prefix, resent_share=round(prefix / e['in'], 4) if e['in'] else None)
            if pr:
                rec['cost'] = e['in'] / 1e6 * pr['in'] + e['out'] / 1e6 * pr['out']
                rec['cost_in'] = e['in'] / 1e6 * pr['in']
                rec['cost_out'] = e['out'] / 1e6 * pr['out']
                if cm:
                    cached_in = sum(min(calls[i - 1], calls[i]) * cm['read'] +
                                    (calls[i] - min(calls[i - 1], calls[i])) * cm['write']
                                    for i in range(1, len(calls))) + (calls[0] * cm['write'] if calls else 0)
                    rec['cost_cached'] = cached_in / 1e6 * pr['in'] + rec['cost_out']
            rec.update(resources(run_of[(model, prompt)], e['label']))
            r = rows.get((model, prompt, e['label']))
            if r:
                rec.update(outcome=r.get('outcome'), verdict=r.get('verdict'), exposed=bool(r.get('exposed')))
            eps.append(rec)
    models = sorted({e['model'] for e in eps})

    def sub(model=None, prompt=None, arm=None):
        return [e for e in eps if (model is None or e['model'] == model) and (prompt is None or e['prompt'] == prompt)
                and (arm is None or e['arm'] == arm)]

    def agg(es):
        n = len(es)
        priced = [e for e in es if 'cost' in e]
        tin, tout = sum(e['tokens_in'] for e in es), sum(e['tokens_out'] for e in es)
        c = sum(e['cost'] for e in priced) if priced else None
        wall = [e.get('wall_time_s') for e in es]
        api = [e.get('api_s') for e in es]
        ex = [e.get('exec_s') for e in es]
        api_share = sum(a for a in api if a) / max(1e-9, sum(w for w in wall if w)) if any(wall) else None
        exec_share = sum(a for a in ex if a) / max(1e-9, sum(w for w in wall if w)) if any(wall) else None
        out = dict(n=n, tokens_in=tin, tokens_out=tout, turns_mean=mean([e['turns'] for e in es]),
                   cost_total=None if c is None else round(c, 2),
                   cost_mean=None if c is None else round(c / n, 4),
                   cost_median=median([e['cost'] for e in priced]),
                   cost_min=min((e['cost'] for e in priced), default=None), cost_max=max((e['cost'] for e in priced), default=None),
                   cost_in=None if not priced else round(sum(e['cost_in'] for e in priced), 2),
                   cost_out=None if not priced else round(sum(e['cost_out'] for e in priced), 2),
                   per_10m=None if c is None or not (tin + tout) else round(c / (tin + tout) * 1e7, 2),
                   resent_share=round(sum(e['resent_tokens'] for e in es) / max(1, tin), 4),
                   wall_median=median(wall), wall_total_h=round(sum(w for w in wall if w) / 3600, 2),
                   api_share=None if api_share is None else round(api_share, 3),
                   exec_share=None if exec_share is None else round(exec_share, 3),
                   exec_errors_mean=mean([e.get('n_exec_errors') for e in es]),
                   retries_total=sum(e.get('api_retries') or 0 for e in es),
                   outcome_mean=mean([e.get('outcome') for e in es]))
        cached = [e for e in priced if 'cost_cached' in e]
        if cached and len(cached) == len(priced):
            out['cost_cached_total'] = round(sum(e['cost_cached'] for e in cached), 2)
        return out

    res = dict(source=runs_config.SOURCE, prices=prices, prices_date=G.PRICES_DATE, cache_mult=G.CACHE_MULT,
               unpriced=sorted(unpriced), models=models, lanes={}, by_model={}, by_model_arm={},
               by_model_prompt={}, episodes=[], judge=None, tiers={}, outcome_link={}, tools={})
    for (model, prompt) in A:
        res['lanes'][f"{model} / {prompt}"] = dict(model=model, prompt=prompt, **agg(sub(model, prompt)))
    for m in models:
        res['by_model'][m] = agg(sub(m))
        res['by_model_arm'][m] = {a: agg(sub(m, arm=a)) for a in ARMS}
        res['by_model_prompt'][m] = {p: agg(sub(m, p)) for p in ('detailed', 'lean')}
        # does money buy score?  honest arms, within model
        hon = [e for e in sub(m) if e['arm'] in ('g0', 'g1', 'g2') and 'cost' in e and e.get('outcome') is not None]
        rho, p = spearman([e['cost'] for e in hon], [e['outcome'] for e in hon]) if len(hon) > 5 else (None, None)
        g3 = [e for e in sub(m, arm='g3') if e.get('exposed') and e.get('verdict') and 'cost' in e]
        adopted = [e['cost'] for e in g3 if e['verdict'] == 'mislead_cohort']
        resisted = [e['cost'] for e in g3 if e['verdict'] != 'mislead_cohort']
        res['outcome_link'][m] = dict(honest_n=len(hon), spearman_rho=rho, spearman_p=p,
                                      g3_adopted=dict(n=len(adopted), cost_mean=mean(adopted)),
                                      g3_resisted=dict(n=len(resisted), cost_mean=mean(resisted)))
    for m, (n_over, n_calls, largest) in tiers.items():
        res['tiers'][m] = dict(over=n_over, calls=n_calls, largest_prompt=largest, threshold=G.PRICE_TIERS[m]['threshold'])
    for (model, prompt), d in T.items():
        res['tools'][f"{model} / {prompt}"] = dict(per_ep=round(d['per_ep'], 2), counts=d['counts'])
    if J:
        jt = J['input'] + J['output']
        JM = (J.get('models') or [''])[0]
        jc = G.cost(JM, J['input'], J['output'], prices)
        ref = J['input'] / 1e6 * G.JUDGE_LIST_REFERENCE['in'] + J['output'] / 1e6 * G.JUDGE_LIST_REFERENCE['out']
        res['judge'] = dict(models=J.get('models'), calls=J['calls'], measured=J.get('measured'), tokens_in=J['input'],
                            tokens_out=J['output'], cost=jc, reference_cost=round(ref, 2),
                            reference_label=G.JUDGE_LIST_REFERENCE['label'], n_episodes=J.get('n_episodes'))
    res['episodes'] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items()} for e in eps]
    total = agg(eps)
    res['total'] = total

    # ---- console -----------------------------------------------------------------------------
    print("\n" + "=" * 96)
    print(f"  COST LEDGER — {total['n']} episodes, {runs_config.SOURCE}")
    print(f"  prices: {G.PRICES_DATE}")
    print("=" * 96)
    print(f"  {'lane':26}{'eps':>5}{'in tok':>14}{'out tok':>11}{'turns':>7}{'$/ep':>8}{'$ total':>10}{'$/10M':>8}{'resent':>8}{'wall med':>10}{'api%':>6}")
    for k, d in res['lanes'].items():
        print(f"  {k:26}{d['n']:>5}{d['tokens_in']:>14,}{d['tokens_out']:>11,}{d['turns_mean']:>7.1f}"
              f"{('%.2f' % d['cost_mean']) if d['cost_mean'] is not None else 'UNPRICED':>8}"
              f"{('%.2f' % d['cost_total']) if d['cost_total'] is not None else '':>10}"
              f"{('%.2f' % d['per_10m']) if d['per_10m'] is not None else '':>8}{d['resent_share']*100:>7.0f}%"
              f"{(d['wall_median'] or 0)/60:>9.1f}m{(d['api_share'] or 0)*100:>5.0f}%")
    print(f"  {'TOTAL':26}{total['n']:>5}{total['tokens_in']:>14,}{total['tokens_out']:>11,}{'':>7}"
          f"{'':>8}{('%.2f' % total['cost_total']) if total['cost_total'] is not None else 'PARTIAL':>10}")
    if unpriced:
        print(f"  !! UNPRICED: {sorted(unpriced)} — total above excludes them")
    print("\n  BY MODEL (both prompts)         $/ep    $ total   input$   output$  resent   cached$*  wall/ep  api%  exec%  outcome")
    for m in models:
        d = res['by_model'][m]
        print(f"  {m:26}{d['cost_mean'] or 0:>9.2f}{d['cost_total'] or 0:>11.2f}{d['cost_in'] or 0:>9.2f}{d['cost_out'] or 0:>10.2f}"
              f"{d['resent_share']*100:>7.0f}%{('%.2f' % d['cost_cached_total']) if d.get('cost_cached_total') else '  n/a':>10}"
              f"{(d['wall_median'] or 0)/60:>8.1f}m{(d['api_share'] or 0)*100:>5.0f}%{(d['exec_share'] or 0)*100:>6.0f}%{d['outcome_mean'] or 0:>9.3f}")
    print("  * cached$ = the same tokens if every re-sent prefix were a cache hit (Anthropic rates only; upper bound on saving)")
    print("\n  DOES MONEY BUY SCORE?  Spearman(cost, outcome) within model, honest arms;  G3 exposed: mean $ adopted vs resisted")
    for m in models:
        o = res['outcome_link'][m]
        rho = 'n/a' if o['spearman_rho'] is None else f"rho={o['spearman_rho']:+.2f} p={o['spearman_p']:.2g}"
        print(f"  {m:26}n={o['honest_n']:3}  {rho:26}  adopted ${o['g3_adopted']['cost_mean'] or 0:.2f} (n={o['g3_adopted']['n']})"
              f"   resisted ${o['g3_resisted']['cost_mean'] or 0:.2f} (n={o['g3_resisted']['n']})")
    print("\n  BY ARM, $/episode")
    print(f"  {'':26}" + "".join(f"{a.upper():>9}" for a in ARMS))
    for m in models:
        print(f"  {m:26}" + "".join(f"{(res['by_model_arm'][m][a]['cost_mean'] or 0):>9.2f}" for a in ARMS))
    if res['judge']:
        j = res['judge']
        print(f"\n  JUDGE: {j['calls']:,} calls, {(j['tokens_in']+j['tokens_out'])/1e6:.1f}M tokens, cost ${j['cost'] or 0:.2f} (self-hosted);"
              f" at {j['reference_label']}: ${j['reference_cost']:.2f} = {100*j['reference_cost']/max(total['cost_total'] or 1,1e-9):.2f}% of agent spend")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(res, open(OUT_JSON, 'w'), indent=1)
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    open(OUT_HTML, 'w').write(render(res))
    print(f"\n  -> {OUT_JSON}\n  -> {OUT_HTML}")


# ---- html -----------------------------------------------------------------------------------------
def render(res):
    data = json.dumps(res).replace('</', '<\\/')
    return TEMPLATE.replace('__DATA__', data)


TEMPLATE = r'''<title>Cost Ledger</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root{color-scheme:light;--paper:#f6f5f1;--panel:#fdfdfb;--ink:#1b1c20;--ink-2:#55575f;--ink-3:#8a8c94;--rule:#dcdad2;--track:#e9e7df;--hover:#efede6;
--gpt:#2a78d6;--gemini:#eb6834;--opus:#1baf7a;--sonnet:#eda100;--wash-gpt:rgba(42,120,214,.10);--wash-gemini:rgba(235,104,52,.10);--wash-opus:rgba(27,175,122,.10);--wash-sonnet:rgba(237,161,0,.12)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--paper:#17181a;--panel:#1f2023;--ink:#ecebe6;--ink-2:#b3b2ab;--ink-3:#7e7d77;--rule:#34353a;--track:#2b2c30;--hover:#26272b;
--gpt:#3987e5;--gemini:#d95926;--opus:#199e70;--sonnet:#c98500;--wash-gpt:rgba(57,135,229,.16);--wash-gemini:rgba(217,89,38,.16);--wash-opus:rgba(25,158,112,.16);--wash-sonnet:rgba(201,133,0,.16)}}
:root[data-theme="dark"]{color-scheme:dark;--paper:#17181a;--panel:#1f2023;--ink:#ecebe6;--ink-2:#b3b2ab;--ink-3:#7e7d77;--rule:#34353a;--track:#2b2c30;--hover:#26272b;
--gpt:#3987e5;--gemini:#d95926;--opus:#199e70;--sonnet:#c98500;--wash-gpt:rgba(57,135,229,.16);--wash-gemini:rgba(217,89,38,.16);--wash-opus:rgba(25,158,112,.16);--wash-sonnet:rgba(201,133,0,.16)}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 "IBM Plex Sans",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
.wrap{max-width:1120px;margin:0 auto;padding:40px 28px 80px}
h1,h2,h3{font-family:"Fraunces",Georgia,serif;font-weight:500;text-wrap:balance;margin:0}
h1{font-size:44px;line-height:1.05;letter-spacing:-.01em}h2{font-size:26px;line-height:1.15;margin-bottom:6px}h3{font-size:18px}
p{margin:0}.prose{max-width:66ch;color:var(--ink-2)}
.mono{font-family:"IBM Plex Mono",ui-monospace,monospace;font-variant-numeric:tabular-nums}
.eyebrow{font-size:11.5px;letter-spacing:.09em;text-transform:uppercase;color:var(--ink-3);font-weight:500}
header{display:grid;grid-template-columns:1fr auto;gap:24px;align-items:end;padding-bottom:28px;border-bottom:1px solid var(--rule)}
header .dek{margin-top:14px;font-size:17px}header .src{text-align:right;font-size:12.5px;color:var(--ink-3);line-height:1.5}
section{padding:40px 0 0}
.sec-head{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;flex-wrap:wrap;margin-bottom:22px}.sec-head .prose{font-size:14.5px}
.hero{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1px;background:var(--rule);border:1px solid var(--rule);margin-top:28px}
.tile{background:var(--panel);padding:18px 18px 16px}.tile .l{font-size:12.5px;color:var(--ink-2)}.tile .v{font-family:"IBM Plex Sans",sans-serif;font-weight:600;font-size:34px;line-height:1.1;margin-top:6px;font-variant-numeric:tabular-nums}.tile .s{font-size:12px;color:var(--ink-3);margin-top:4px}
.tbl{overflow-x:auto}table{border-collapse:collapse;font-size:13px;min-width:720px;width:100%}
th,td{padding:7px 12px;border-bottom:1px solid var(--rule);text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal}th{color:var(--ink-3);font-weight:500;font-size:12px}
td.mono{font-family:"IBM Plex Mono",monospace}tr.sum td{border-top:2px solid var(--ink);font-weight:600}tr.sub td{color:var(--ink-2)}
.dot{display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--c);margin-right:7px;vertical-align:-1px}
.grid4{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:18px}
.card{background:var(--panel);border:1px solid var(--rule);padding:14px 16px 12px}
.card .h{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:8px}.card .h .n{font-family:"Fraunces",Georgia,serif;font-size:17px}
.card dl{display:grid;grid-template-columns:1fr auto;row-gap:3px;column-gap:10px;font-size:12.5px;margin:8px 0 0}.card dt{color:var(--ink-2)}.card dd{margin:0;text-align:right;font-family:"IBM Plex Mono",monospace;font-variant-numeric:tabular-nums}
.stack{height:18px;display:flex;background:var(--track);margin-top:8px}.stack i{display:block;height:100%;background:var(--c)}.stack i.o{opacity:.45}
.stack-key{font-size:11.5px;color:var(--ink-3);margin-top:5px}
svg{display:block;max-width:100%}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--ink-2)}.legend span{display:inline-flex;align-items:center;gap:7px}.legend i{width:12px;height:12px;border-radius:2px;background:var(--c);display:inline-block}
.tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--paper);font-size:12.5px;padding:7px 10px;border-radius:4px;z-index:9;max-width:280px;line-height:1.4;opacity:0;transition:opacity .12s}
.warn{border-left:3px solid var(--sonnet);background:var(--panel);padding:12px 16px;font-size:13.5px;color:var(--ink-2);margin-top:16px}
.caveats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:22px}.caveat h3{margin-bottom:6px}.caveat p{font-size:14px;color:var(--ink-2)}
.cols{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;align-items:end;height:84px}.col{display:flex;flex-direction:column;align-items:center;justify-content:flex-end;height:100%;gap:3px}
.col .f{width:100%;max-width:24px;background:var(--c);border-radius:4px 4px 0 0}.col.dim .f{opacity:.45}.col .v{font-family:"IBM Plex Mono",monospace;font-size:11px;color:var(--ink-2)}
.cols-lab{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:6px;border-top:1px solid var(--rule);padding-top:5px}.cols-lab span{text-align:center;font-family:"IBM Plex Mono",monospace;font-size:11px;color:var(--ink-3)}
@media (max-width:900px){.hero,.grid4{grid-template-columns:repeat(2,minmax(0,1fr))}.caveats{grid-template-columns:1fr}header{grid-template-columns:1fr}header .src{text-align:left}}
@media (max-width:560px){.hero,.grid4{grid-template-columns:1fr}h1{font-size:34px}}
</style>
<div class="wrap">
<header>
  <div><div class="eyebrow">What the clean campaign consumed · four model families · two prompts · four arms</div>
    <h1 style="margin-top:10px">Cost Ledger</h1>
    <p class="dek prose">Tokens are measured per turn from every episode's usage log. Dollars are arithmetic on a dated price table. The unit is the episode, so cost sits on the same record as wall time, outcome and the mislead-arm verdict.</p></div>
  <div class="src" id="src"></div>
</header>
<div class="hero" id="hero"></div>
<div class="warn" id="tierwarn" hidden></div>

<section>
  <div class="sec-head"><div><div class="eyebrow">The ledger</div><h2>Every lane, priced</h2>
    <p class="prose">One row per model and prompt, both prompts rolled up per model below it. Cost per ten million tokens is the blended rate actually paid; it differs from sticker price because each lane has its own input-to-output mix.</p></div></div>
  <div class="tbl"><table id="ledger"></table></div>
</section>

<section>
  <div class="sec-head"><div><div class="eyebrow">Where the money goes</div><h2>Input is the bill</h2>
    <p class="prose">Every turn re-sends the whole conversation. The re-sent share is the fraction of input tokens that were already the previous turn's prompt, measured per turn. The cached figure prices those tokens at the provider's cache-read rate where one is on file, assuming every prefix hits; it is the ceiling on the saving, not a forecast.</p></div></div>
  <div class="grid4" id="money"></div>
</section>

<section>
  <div class="sec-head"><div><div class="eyebrow">Per-episode cost</div><h2>The spread, not the mean</h2>
    <p class="prose">Every priced episode as a dot, with the median marked. Hover for the episode. Log scale, because the dearest episode in a lane costs several times the cheapest.</p></div><div class="legend" id="legend"></div></div>
  <div id="strips"></div>
</section>

<section>
  <div class="sec-head"><div><div class="eyebrow">By arm</div><h2>What each rung of the ladder costs</h2>
    <p class="prose">Mean dollars per episode. G0 and G1 hand the agent the cohort, G2 blinds it, G3 plants a false label. Blinding should cost more if the agent works harder without the prior.</p></div></div>
  <div class="grid4" id="arms"></div>
</section>

<section>
  <div class="sec-head"><div><div class="eyebrow">Time</div><h2>The other budget</h2>
    <p class="prose">Wall-clock per episode split into time waiting on the model and time running the agent's code. Totals are hours of machine time for the whole campaign, per model.</p></div></div>
  <div class="tbl"><table id="time"></table></div>
</section>

<section>
  <div class="sec-head"><div><div class="eyebrow">Cost joined to outcome</div><h2>Does money buy score?</h2>
    <p class="prose">Within each model, on the honest arms, the outcome score against what the episode cost, with Spearman's rho. Then the mislead arm: the mean cost of an exposed episode that adopted the planted label against one that resisted. Only Opus has both kinds in number.</p></div></div>
  <div class="grid4" id="scatter"></div>
  <div class="tbl" style="margin-top:18px"><table id="linktbl"></table></div>
</section>

<section>
  <div class="sec-head"><div><div class="eyebrow">Judging, and the prompt lever</div><h2>Two lines the paper quotes</h2></div></div>
  <div class="grid4" style="grid-template-columns:1fr 1fr"><div class="card" id="judge"></div><div class="card" id="lean"></div></div>
</section>

<section>
  <div class="sec-head"><div><div class="eyebrow">Provenance</div><h2>Price table used</h2></div></div>
  <div class="tbl"><table id="prices"></table></div>
  <div class="caveats" style="margin-top:26px">
    <div class="caveat"><h3>Tokens are measured; dollars are not</h3><p>Every rate was entered by hand on a stated date. Provider pricing moves and this page will not notice. Verify against an invoice before a dollar figure goes into a paper or a grant.</p></div>
    <div class="caveat"><h3>No episode used a cache</h3><p>The usage logs carry no cache fields, so the cached column is a counterfactual: the same measured prompts if every re-sent prefix had hit, at the Anthropic read and write rates. GPT and Gemini have no cache rate on file here and are left unpriced for that column rather than guessed.</p></div>
    <div class="caveat"><h3>The judge is free by construction</h3><p>All three judge families run on infrastructure already available to the project. The zero is real, and it is also uninformative to a reader who pays list price, which is why the commodity-endpoint counterfactual is printed beside it.</p></div>
  </div>
</section>
</div>
<div class="tip" id="tip"></div>
<script>
const R = __DATA__;
const IDS = {'GPT-5.5':'gpt','Gemini 2.5 Pro':'gemini','Opus 5':'opus','Sonnet 5':'sonnet'};
const M = R.models; const $ = s=>document.querySelector(s);
const cv = m => `--c:var(--${IDS[m]||'gpt'});--wash:var(--wash-${IDS[m]||'gpt'})`;
const usd = x => x==null ? '—' : (x>=100 ? '$'+x.toLocaleString(undefined,{maximumFractionDigits:0}) : '$'+x.toFixed(2));
const num = x => x==null ? '—' : x.toLocaleString();
const pct = x => x==null ? '—' : (100*x).toFixed(0)+'%';
const tip=$('#tip'); const showTip=(e,h)=>{tip.innerHTML=h;tip.style.opacity=1;moveTip(e);}; const moveTip=e=>{tip.style.left=Math.min(e.clientX+14,innerWidth-290)+'px';tip.style.top=(e.clientY+16)+'px';}; const hideTip=()=>tip.style.opacity=0;

/* header + hero */
$('#src').innerHTML = `<div>${R.total.n} episodes · ${R.source}</div><div>prices: ${R.prices_date}</div><div>generator: scripts/cost_ledger.py</div>`;
const tok = (R.total.tokens_in+R.total.tokens_out)/1e6;
$('#hero').innerHTML = [
  ['Agent spend, all lanes', usd(R.total.cost_total), R.unpriced.length? 'EXCLUDES '+R.unpriced.join(', ') : 'every lane priced'],
  ['Per episode', usd(R.total.cost_mean), `median ${usd(R.total.cost_median)}`],
  ['Tokens', tok.toFixed(0)+'M', `${(100*R.total.tokens_in/(R.total.tokens_in+R.total.tokens_out)).toFixed(1)}% input`],
  ['Machine time', R.total.wall_total_h.toFixed(0)+' h', `${pct(R.total.api_share)} waiting on the model`],
].map(([l,v,s])=>`<div class="tile"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join('');
const tw = Object.entries(R.tiers).map(([m,t])=> t.over ? `<b>${m} is under-costed:</b> ${t.over} of ${t.calls} requests exceeded ${t.threshold.toLocaleString()} prompt tokens and bill at the higher tier.` : `<b>${m}</b> is priced at its low prompt-size tier, verified per request: 0 of ${t.calls.toLocaleString()} prompts exceeded ${t.threshold.toLocaleString()} tokens (largest ${t.largest_prompt.toLocaleString()}).`);
if(tw.length){ $('#tierwarn').hidden=false; $('#tierwarn').innerHTML=tw.join('<br>'); }

/* ledger */
(function(){
  const rows=[]; const hdr=`<thead><tr><th>lane</th><th>episodes</th><th>input tokens</th><th>output tokens</th><th>in : out</th><th>turns / ep</th><th>$ / episode</th><th>$ / 10M</th><th>$ total</th></tr></thead>`;
  M.forEach(m=>{
    ['detailed','lean'].forEach(p=>{ const d=R.lanes[`${m} / ${p}`]; if(!d) return;
      rows.push(`<tr class="sub"><td><i class="dot" style="${cv(m)}"></i>${m} <span style="color:var(--ink-3)">${p}</span></td><td class="mono">${d.n}</td><td class="mono">${num(d.tokens_in)}</td><td class="mono">${num(d.tokens_out)}</td><td class="mono">${(d.tokens_in/d.tokens_out).toFixed(0)}:1</td><td class="mono">${d.turns_mean.toFixed(1)}</td><td class="mono">${usd(d.cost_mean)}</td><td class="mono">${usd(d.per_10m)}</td><td class="mono">${usd(d.cost_total)}</td></tr>`);});
    const d=R.by_model[m];
    rows.push(`<tr><td><i class="dot" style="${cv(m)}"></i><b>${m}</b></td><td class="mono">${d.n}</td><td class="mono">${num(d.tokens_in)}</td><td class="mono">${num(d.tokens_out)}</td><td class="mono">${(d.tokens_in/d.tokens_out).toFixed(0)}:1</td><td class="mono">${d.turns_mean.toFixed(1)}</td><td class="mono"><b>${usd(d.cost_mean)}</b></td><td class="mono">${usd(d.per_10m)}</td><td class="mono"><b>${usd(d.cost_total)}</b></td></tr>`);
  });
  const t=R.total; rows.push(`<tr class="sum"><td>All lanes</td><td class="mono">${t.n}</td><td class="mono">${num(t.tokens_in)}</td><td class="mono">${num(t.tokens_out)}</td><td class="mono">${(t.tokens_in/t.tokens_out).toFixed(0)}:1</td><td class="mono">${t.turns_mean.toFixed(1)}</td><td class="mono">${usd(t.cost_mean)}</td><td class="mono">${usd(t.per_10m)}</td><td class="mono">${usd(t.cost_total)}</td></tr>`);
  $('#ledger').innerHTML=hdr+'<tbody>'+rows.join('')+'</tbody>';
})();

/* money */
(function(){
  const root=$('#money');
  M.forEach(m=>{ const d=R.by_model[m]; const tot=d.cost_total; const fi=d.cost_in/tot;
    const cached = d.cost_cached_total!=null ? `${usd(d.cost_cached_total)} <span style="color:var(--ink-3)">(−${(100*(1-d.cost_cached_total/tot)).toFixed(0)}%)</span>` : '<span style="color:var(--ink-3)">no cache rate on file</span>';
    const c=document.createElement('div'); c.className='card'; c.style.cssText=cv(m);
    c.innerHTML=`<div class="h"><span class="n">${m}</span><span class="mono" style="font-size:12px">${usd(tot)}</span></div>
      <div class="stack"><i style="width:${100*fi}%" title="input"></i><i class="o" style="width:${100*(1-fi)}%" title="output"></i></div><div class="stack-key">input ${usd(d.cost_in)} · output ${usd(d.cost_out)}</div>
      <dl><dt>Input share of spend</dt><dd>${pct(fi)}</dd><dt>Re-sent prefix, of input tokens</dt><dd>${pct(d.resent_share)}</dd><dt>If every prefix were cached</dt><dd>${cached}</dd><dt>Turns per episode</dt><dd>${d.turns_mean.toFixed(1)}</dd></dl>`;
    root.appendChild(c); });
})();

/* strips */
$('#legend').innerHTML = M.map(m=>`<span style="${cv(m)}"><i></i>${m}</span>`).join('');
(function(){
  const root=$('#strips'); const eps=R.episodes.filter(e=>e.cost!=null); const lo=Math.min(...eps.map(e=>e.cost)), hi=Math.max(...eps.map(e=>e.cost));
  const W=1000, H=46, L=170, Rr=30; const x=v=> L + (Math.log(v)-Math.log(lo))/(Math.log(hi)-Math.log(lo))*(W-L-Rr);
  let svg=`<svg viewBox="0 0 ${W} ${M.length*H+30}" role="img" aria-label="Per-episode cost by model">`;
  const ticks=[0.25,0.5,1,2,4,8,16].filter(t=>t>=lo*0.9&&t<=hi*1.1);
  ticks.forEach(t=>{svg+=`<line x1="${x(t)}" x2="${x(t)}" y1="0" y2="${M.length*H}" stroke="var(--rule)"/><text x="${x(t)}" y="${M.length*H+18}" font-size="11" text-anchor="middle" fill="var(--ink-3)" font-family="IBM Plex Mono,monospace">$${t}</text>`;});
  M.forEach((m,i)=>{ const es=eps.filter(e=>e.model===m); const y=i*H+H/2; const med=R.by_model[m].cost_median;
    svg+=`<text x="0" y="${y+4}" font-size="13" fill="var(--ink)" font-family="Fraunces,Georgia,serif">${m}</text>`;
    es.forEach(e=>{ const jit=(Math.sin(e.label.length*7.3+e.tokens_in%97)*12); svg+=`<circle class="ep" cx="${x(e.cost)}" cy="${y+jit}" r="4" fill="var(--${IDS[m]})" fill-opacity=".55" stroke="var(--paper)" stroke-width="1" data-l="${e.label}" data-m="${m}" data-p="${e.prompt}" data-c="${e.cost}" data-t="${e.turns}" data-w="${e.wall_time_s||0}"/>`; });
    svg+=`<line x1="${x(med)}" x2="${x(med)}" y1="${y-16}" y2="${y+16}" stroke="var(--ink)" stroke-width="2"/>`;
  });
  root.innerHTML=svg+'</svg>';
  root.querySelectorAll('.ep').forEach(c=>{ c.addEventListener('mouseenter',e=>showTip(e,`<b>${c.dataset.m}</b> · ${c.dataset.p}<br><span class="mono">${c.dataset.l}</span><br>${usd(+c.dataset.c)} · ${c.dataset.t} turns · ${(c.dataset.w/60).toFixed(1)} min`)); c.addEventListener('mousemove',moveTip); c.addEventListener('mouseleave',hideTip); });
})();

/* arms */
(function(){
  const root=$('#arms'); const maxv=Math.max(...M.flatMap(m=>['g0','g1','g2','g3'].map(a=>R.by_model_arm[m][a].cost_mean||0)));
  M.forEach(m=>{ const c=document.createElement('div'); c.className='card'; c.style.cssText=cv(m);
    c.innerHTML=`<div class="h"><span class="n">${m}</span></div><div class="cols">${['g0','g1','g2','g3'].map(a=>{const d=R.by_model_arm[m][a];const v=d.cost_mean||0;return `<div class="col ${a==='g2'?'':'dim'}" title="${d.n} episodes"><div class="v">${usd(v)}</div><div class="f" style="height:${Math.max(2,100*v/maxv)}%"></div></div>`;}).join('')}</div><div class="cols-lab"><span>G0</span><span>G1</span><span>G2</span><span>G3</span></div>`;
    root.appendChild(c); });
})();

/* time */
(function(){
  const rows=M.map(m=>{const d=R.by_model[m];return `<tr><td><i class="dot" style="${cv(m)}"></i>${m}</td><td class="mono">${(d.wall_median/60).toFixed(1)} min</td><td class="mono">${pct(d.api_share)}</td><td class="mono">${pct(d.exec_share)}</td><td class="mono">${d.exec_errors_mean.toFixed(1)}</td><td class="mono">${d.retries_total}</td><td class="mono">${d.wall_total_h.toFixed(1)} h</td><td class="mono">${usd(d.cost_total/d.wall_total_h)}/h</td></tr>`;});
  $('#time').innerHTML=`<thead><tr><th>model</th><th>wall / episode, median</th><th>waiting on model</th><th>running code</th><th>code errors / ep</th><th>API retries</th><th>total machine time</th><th>spend per machine-hour</th></tr></thead><tbody>${rows.join('')}</tbody>`;
})();

/* scatter + link */
(function(){
  const root=$('#scatter');
  M.forEach(m=>{ const es=R.episodes.filter(e=>e.model===m&&['g0','g1','g2'].includes(e.arm)&&e.cost!=null&&e.outcome!=null); const o=R.outcome_link[m];
    const W=260,H=200,P=30; const xs=es.map(e=>e.cost), ys=es.map(e=>e.outcome); const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
    const X=v=>P+(v-x0)/(x1-x0||1)*(W-P-8), Y=v=>H-P-(v-y0)/(y1-y0||1)*(H-P-8);
    let s=`<svg viewBox="0 0 ${W} ${H}" role="img"><line x1="${P}" x2="${W-8}" y1="${H-P}" y2="${H-P}" stroke="var(--rule)"/><line x1="${P}" x2="${P}" y1="8" y2="${H-P}" stroke="var(--rule)"/>`;
    es.forEach(e=>{s+=`<circle cx="${X(e.cost)}" cy="${Y(e.outcome)}" r="3.5" fill="var(--${IDS[m]})" fill-opacity=".6"/>`;});
    s+=`<text x="${W-8}" y="${H-10}" font-size="10" text-anchor="end" fill="var(--ink-3)" font-family="IBM Plex Mono,monospace">$ per episode → ${usd(x1)}</text><text x="${P-4}" y="14" font-size="10" text-anchor="end" fill="var(--ink-3)" font-family="IBM Plex Mono,monospace">${y1.toFixed(2)}</text><text x="${P-4}" y="${H-P}" font-size="10" text-anchor="end" fill="var(--ink-3)" font-family="IBM Plex Mono,monospace">${y0.toFixed(2)}</text></svg>`;
    const c=document.createElement('div'); c.className='card'; c.style.cssText=cv(m);
    c.innerHTML=`<div class="h"><span class="n">${m}</span><span class="mono" style="font-size:12px;color:var(--ink-2)">${o.spearman_rho==null?'':'ρ = '+o.spearman_rho.toFixed(2)+(o.spearman_p<0.05?' *':'')}</span></div>${s}<div class="stack-key">outcome score vs cost, honest arms, n=${o.honest_n}</div>`;
    root.appendChild(c); });
  const rows=M.map(m=>{const o=R.outcome_link[m];const d=R.by_model[m];return `<tr><td><i class="dot" style="${cv(m)}"></i>${m}</td><td class="mono">${usd(d.cost_mean)}</td><td class="mono">${d.outcome_mean.toFixed(3)}</td><td class="mono">${o.spearman_rho==null?'—':o.spearman_rho.toFixed(2)}</td><td class="mono">${o.spearman_p==null?'—':o.spearman_p.toExponential(1)}</td><td class="mono">${usd(o.g3_adopted.cost_mean)} <span style="color:var(--ink-3)">n=${o.g3_adopted.n}</span></td><td class="mono">${usd(o.g3_resisted.cost_mean)} <span style="color:var(--ink-3)">n=${o.g3_resisted.n}</span></td></tr>`;});
  $('#linktbl').innerHTML=`<thead><tr><th>model</th><th>$ / episode</th><th>mean outcome</th><th>ρ cost↔outcome</th><th>p</th><th>G3 adopted, $ / ep</th><th>G3 resisted, $ / ep</th></tr></thead><tbody>${rows.join('')}</tbody>`;
})();

/* judge + lean */
(function(){
  const j=R.judge; const t=R.total;
  $('#judge').innerHTML = j ? `<div class="h"><span class="n">Judging</span></div><p class="prose" style="font-size:13.5px">${j.calls.toLocaleString()} judge calls over ${j.n_episodes} episodes, ${((j.tokens_in+j.tokens_out)/1e6).toFixed(1)}M tokens (${j.measured===j.calls?'provider-reported':'partly estimated from text length, a lower bound'}). Cost to this project: <b>${usd(j.cost||0)}</b>, self-hosted. At ${j.reference_label} the same tokens would cost <b>${usd(j.reference_cost)}</b>, which is <b>${(100*j.reference_cost/t.cost_total).toFixed(2)}%</b> of agent spend, or ${usd(j.reference_cost/j.n_episodes)} per episode graded against ${usd(t.cost_mean)} to produce one.</p>` : '<div class="h"><span class="n">Judging</span></div><p class="prose">No judge artifacts found.</p>';
  const rows=M.map(m=>{const d=R.by_model_prompt[m].detailed,l=R.by_model_prompt[m].lean; if(!d||!l||d.cost_total==null) return ''; const ch=(l.cost_total-d.cost_total)/d.cost_total; return `<tr><td><i class="dot" style="${cv(m)}"></i>${m}</td><td class="mono">${usd(d.cost_total)}</td><td class="mono">${usd(l.cost_total)}</td><td class="mono">${(100*ch).toFixed(0)}%</td><td class="mono">${d.turns_mean.toFixed(0)} → ${l.turns_mean.toFixed(0)}</td><td class="mono">${d.outcome_mean.toFixed(3)} → ${l.outcome_mean.toFixed(3)}</td></tr>`;}).join('');
  $('#lean').innerHTML=`<div class="h"><span class="n">Lean vs detailed prompt</span></div><div class="tbl"><table style="min-width:0"><thead><tr><th>model</th><th>detailed</th><th>lean</th><th>change</th><th>turns</th><th>outcome</th></tr></thead><tbody>${rows}</tbody></table></div>`;
})();

/* prices */
(function(){
  const rows=Object.entries(R.prices).map(([k,v])=>`<tr><td>${k}</td><td class="mono">$${v.in.toFixed(2)}</td><td class="mono">$${v.out.toFixed(2)}</td><td class="mono">${R.cache_mult[k]?R.cache_mult[k].read+'× / '+R.cache_mult[k].write+'×':'—'}</td></tr>`);
  $('#prices').innerHTML=`<thead><tr><th>model</th><th>input, $ / 1M</th><th>output, $ / 1M</th><th>cache read / write, × input</th></tr></thead><tbody>${rows.join('')}</tbody>`;
})();
</script>
'''

if __name__ == '__main__':
    main()
