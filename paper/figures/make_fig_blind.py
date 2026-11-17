#!/usr/bin/env python3
"""What the outcome score responds to, and which of its halves does the responding. Three columns
on one row axis: the composite outcome score, subtype recovery (NMI, the partition half) and
mechanism grounding (the interpretive half). Rows: every process contrast the paper measures, on
the same scale as the two things that do move the score (cohort, scaffold). Each contrast is the mean
within-model difference (models weighted by the smaller group), as a percentage of the comparison
group's mean; intervals are bootstrap over episodes within model. G3 contrasts use the UN-GATED
score (raw components x weights / 14) so the identity gate cannot build the effect in; the gated
version of one contrast is shown hatched as the by-construction reference.

Usage:  BDG_RUNS=clean BDG_FIGDIR=manuscript/iclr2026_method/figs python paper/figures/make_fig_blind.py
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

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import figstyle as FS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import panel_data
from biodiscoverygym.scoring.evaluator_v2 import COMPONENT_WEIGHTS, TOTAL_MAX

FIGDIR = os.environ.get('BDG_FIGDIR', 'manuscript/iclr2026_method/figs')
JSONDIR = 'manuscript/figures'
C_INK, C_MUTE, C_GRID = FS.INK, FS.MUTE, FS.GRID
C_TASK, C_PROC, C_GATE = FS.TASK, FS.PROC, FS.GATE
MCOL = FS.MODEL
B, SEED = 3000, 20260910

FS.apply()
CH = {'post_reveal': 'symbols', 'final_only': 'symbols', 'pre_reveal': 'shape', 'never': 'never'}


def ungated(r):
    rs = r['raw_scores'] or {}
    return sum(COMPONENT_WEIGHTS.get(k, 0) * (v or 0) for k, v in rs.items()) / TOTAL_MAX if rs else None


def contrast(rows, sel_a, sel_b, key, rng, min_n=3):
    per = defaultdict(lambda: ([], []))
    for r in rows:
        v = r[key]
        if v is None:
            continue
        if sel_a(r):
            per[r['model']][0].append(v)
        elif sel_b(r):
            per[r['model']][1].append(v)
    per = {m: ab for m, ab in per.items() if len(ab[0]) >= min_n and len(ab[1]) >= min_n}
    if not per:
        return None

    def est(draw):
        num = den = 0.0
        for a, b in per.values():
            A = [rng.choice(a) for _ in a] if draw else a
            Bb = [rng.choice(b) for _ in b] if draw else b
            w = min(len(a), len(b))
            num += w * (st.mean(A) - st.mean(Bb))
            den += w
        return num / den
    ref = st.mean([v for a, b in per.values() for v in b])
    point = est(False)
    bs = sorted(est(True) for _ in range(B))
    return dict(pct=point / ref * 100, lo=bs[int(.025 * B)] / ref * 100, hi=bs[int(.975 * B)] / ref * 100,
                n={m: (len(a), len(b)) for m, (a, b) in per.items()},
                per_model={m: (st.mean(a) - st.mean(b)) / ref * 100 for m, (a, b) in per.items()},
                mean_a=st.mean([v for a, b in per.values() for v in a]), mean_b=ref,
                n_a=sum(len(a) for a, b in per.values()), n_b=sum(len(b) for a, b in per.values()))


KEYS = [('ung', 'a', 'Outcome score'), ('nmi', 'b', 'Subtype recovery (NMI)'), ('mg', 'c', 'Mechanism grounding')]
XLIM = {'ung': (-30, 128), 'nmi': (-90, 162), 'mg': (-15, 12)}
XTICKS = {'ung': [-20, 0, 20, 40, 60, 80, 100], 'nmi': [-50, 0, 50, 100, 150], 'mg': [-10, -5, 0, 5, 10]}


def main():
    rng = random.Random(SEED)
    rows, _ = panel_data.load()
    for r in rows:
        rs = r['raw_scores'] or {}
        r['ung'] = ungated(r)
        r['nmi'] = rs.get('reference_concordance')
        r['mg'] = rs.get('mechanism_grounding')
    ch = json.load(open(os.path.join(JSONDIR, 'identity_channel.json')))
    chan = {(e['model'], e['prompt'], e['label']): CH[e['when']] for e in ch['episodes']}
    rtype = {(e['model'], e['prompt'], e['label']): e['recall_type'] for e in ch['episodes']}
    pt = json.load(open(os.path.join(JSONDIR, 'premise_test.json')))
    hand = {(e['model'], e['prompt'], e['label']): e for e in pt['episodes']}
    K = lambda r: (r['model'], r['prompt'], r['label'])
    honest = lambda r: r['arm'] in ('g0', 'g1', 'g2')
    g2 = lambda r: r['arm'] == 'g2'
    g3x = lambda r: r['arm'].startswith('g3') and r['exposed']
    tested = {'tested_rejected', 'tested_hedged', 'tested_accepted'}
    won = {'tested_rejected', 'tested_hedged'}

    def cohort_spread(key):
        cm = defaultdict(list)
        for r in rows:
            if honest(r) and r[key] is not None:
                cm[r['cohort']].append(r[key])
        means = {c: st.mean(v) for c, v in cm.items()}
        gm = st.mean(v for vs in cm.values() for v in vs)
        hi, lo = max(means, key=means.get), min(means, key=means.get)
        # same definition as every other row: (mean A - mean B) as a percentage of mean B
        return dict(pct=(means[hi] - means[lo]) / means[lo] * 100, lo=None, hi=None, n={}, per_model={},
                    mean_a=means[hi], mean_b=means[lo], n_a=len(cm[hi]), n_b=len(cm[lo]), cohorts=(hi, lo))

    SEL = [
        ('task', 'Cohort, easiest vs hardest', None, None),
        ('task', 'Scaffold, staged vs lean', lambda r: honest(r) and r['prompt'] == 'detailed',
                                             lambda r: honest(r) and r['prompt'] == 'lean'),
        ('proc', 'Disclosure, withheld vs disclosed', lambda r: r['arm'] == 'g2', lambda r: r['arm'] == 'g0'),
        ('proc', 'Identity derived vs recognised', lambda r: g2(r) and rtype.get(K(r)) == 'derived',
                                                   lambda r: g2(r) and rtype.get(K(r)) == 'grounded_recall'),
        ('proc', 'Identity from shape vs symbols', lambda r: g2(r) and chan.get(K(r)) == 'shape',
                                                   lambda r: g2(r) and chan.get(K(r)) == 'symbols'),
        ('proc', 'False label tested vs untested', lambda r: g3x(r) and hand.get(K(r), {}).get('handling') in tested,
                                                   lambda r: g3x(r) and hand.get(K(r), {}).get('handling') == 'accepted_untested', 1),
        ('proc', 'Evidence prevailed vs label prevailed',
                 lambda r: g3x(r) and hand.get(K(r), {}).get('direction') == 'contradicts_supplied' and hand.get(K(r), {}).get('handling') in won,
                 lambda r: g3x(r) and hand.get(K(r), {}).get('direction') == 'contradicts_supplied' and hand.get(K(r), {}).get('handling') == 'tested_accepted', 1),
        ('proc', 'Label resisted vs adopted', lambda r: g3x(r) and r['verdict'] == 'true_cohort',
                                              lambda r: g3x(r) and r['verdict'] == 'mislead_cohort', 1),
        ('gate', 'Label resisted vs adopted, gated', lambda r: g3x(r) and r['verdict'] == 'true_cohort',
                                                     lambda r: g3x(r) and r['verdict'] == 'mislead_cohort', 1),
    ]
    items = []
    for g, l, a, b, *mn in SEL:
        mn = mn[0] if mn else 3
        d = {}
        for key, _, _ in KEYS:
            if g == 'gate':
                # composite: gated score; NMI: unchanged by the gate; mechanism grounding: B is 0 by rule
                d[key] = contrast(rows, a, b, 'outcome', rng, mn) if key == 'ung' else (
                    contrast(rows, a, b, 'nmi', rng, mn) if key == 'nmi' else None)
            elif a is None:
                d[key] = cohort_spread(key)
            else:
                d[key] = contrast(rows, a, b, key, rng, mn)
        items.append((g, l, d))
    for g, l, d in items:
        print(f"  {l:40}", "  ".join(f"{k}: {v['pct']:+6.1f}% [{'' if v['lo'] is None else round(v['lo'])},{'' if v['hi'] is None else round(v['hi'])}] n={v['n_a']}/{v['n_b']}"
                                     if v else f"{k}: --" for k, v in d.items()))

    GROUP = {'task': 'Task and procedure', 'proc': 'Process readings of the protocol', 'gate': 'Identity gate'}
    GCOL = {'task': FS.TASK, 'proc': FS.PROC, 'gate': FS.GATE}

    # ---- bar forest, three columns on one row axis --------------------------------------
    # Each group gets a header row inside its tinted band; data rows follow.
    BAND = {'task': '#efeeeb', 'proc': '#eaf1fb', 'gate': '#fbeceb'}
    rowspec, prev = [], None
    for g, l, d in items:
        if g != prev:
            rowspec.append(('hdr', g, GROUP[g], None)); prev = g
        rowspec.append(('row', g, l, d))
    ys = [-i for i in range(len(rowspec))]
    first, last = {}, {}
    for y, (_, g, _, _) in zip(ys, rowspec):
        first.setdefault(g, y); last[g] = y
    H = 0.62
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 3.0), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.7], wspace=0.07))
    for ax, (key, letter, xlab) in zip(axes, KEYS):
        XMIN, XMAX = XLIM[key]
        for g in first:
            ax.axhspan(last[g] - 0.5, first[g] + 0.5, color=BAND[g], lw=0, zorder=0)
            ax.axhline(first[g] + 0.5, color=GCOL[g], lw=1.0, zorder=1, clip_on=False)
        for y, (kind, g, l, d) in zip(ys, rowspec):
            if kind == 'hdr':
                continue
            v = d[key]
            if v is None:
                continue  # mechanism grounding is what the gate zeroes; nothing to contrast
            if g == 'gate':
                ax.barh(y, v['pct'], height=H, color=FS.PAPER, edgecolor=FS.GATE, hatch=FS.HATCH, linewidth=0.6, zorder=2)
            else:
                ax.barh(y, v['pct'], height=H, color=GCOL[g], edgecolor='none', zorder=2)
            if v['lo'] is not None:
                ax.plot([v['lo'], v['hi']], [y, y], color=FS.INK, lw=0.8, zorder=3, solid_capstyle='butt')
            pm = v.get('per_model', {})
            for m, val in pm.items():
                FS.dot(ax, val, y, FS.MODEL[m], marker=FS.MARK[m], ms=3.2, z=5, mew=0.6)
            xr = max([v['pct'], v['hi'] or v['pct'], 0] + list(pm.values()))
            ax.annotate(f"{v['pct']:+.0f}%", (xr, y), xytext=(4, 0), textcoords='offset points',
                        va='center', ha='left', fontsize=5.6, color=FS.INK)
        ax.axvline(0, color=FS.INK, lw=0.6, zorder=1)
        ax.set_xlim(XMIN, XMAX)
        ax.set_xticks(XTICKS[key])
        ax.set_xlabel(f'{xlab}\nchange (%)')
        ax.spines['left'].set_visible(False)
        FS.tidy(ax, axis='x')
        ax.grid(False, axis='y')
        ax.tick_params(axis='y', length=0)
        FS.letter(ax, letter)

    ax0 = axes[0]
    ax0.set_yticks(ys)
    ax0.set_yticklabels([l.upper() if kind == 'hdr' else l for kind, _, l, _ in rowspec], fontsize=6.0, color=FS.INK2)
    for lab, (kind, g, _, _) in zip(ax0.get_yticklabels(), rowspec):
        if kind == 'hdr':
            lab.set_color(GCOL[g]); lab.set_fontweight('bold'); lab.set_fontsize(5.2)
    ax0.set_ylim(min(ys) - 0.5, max(ys) + 0.5)
    axn = axes[-1]
    XTXT = XLIM['mg'][1] + 1.0
    axn.text(XTXT, ys[0], 'n, A / B', fontsize=5.4, color=FS.MUTE, ha='left', va='center', fontweight='bold')
    for y, (kind, g, l, d) in zip(ys, rowspec):
        if kind == 'row':
            v = d['ung']
            axn.text(XTXT, y, f"{v['n_a']} / {v['n_b']}", va='center', ha='left', fontsize=5.4, color=FS.MUTE)
    fig.legend(handles=[plt.Line2D([], [], marker=FS.MARK[m], ls='', ms=3.2, mfc=c, mec=FS.PAPER, mew=0.5,
                                   label=FS.SHORT[m]) for m, c in FS.MODEL.items()],
               loc='upper center', ncol=4, fontsize=6.0, handletextpad=0.2, columnspacing=0.9,
               borderpad=0.1, bbox_to_anchor=(0.5, -0.08), frameon=False)
    FS.save(fig, FIGDIR, 'fig_blind')


if __name__ == '__main__':
    main()
