#!/usr/bin/env python3
"""Figure 3 (method draft): what the staged scaffold buys, paired staged vs lean within model.

(a) what moves: paired staged-lean delta in outcome score and in documented rigour
    (share of episodes the panel judged validation_rigor = high), honest arms.
(b) what does not: grounded identity claims (G2 twins) and false-label adoption
    (exposed G3 episodes), staged vs lean, Wilson 95% intervals.
(c) what the scaffold does to the identity channel at G2 (timestamps, no judge): the staged
    prompt never asks for the cancer type (rule R3), the lean prompt does.

Pairs are same model x cohort x seed x arm across the two prompts. Intervals in (a) are
mean +- 1.96 SE over pairs; the cohort-clustered intervals live in scaffold_outcome.json.

Usage:  BDG_RUNS=clean BDG_FIGDIR=manuscript/iclr2026_method/figs python paper/figures/make_fig3_scaffold.py
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import figstyle as FS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import panel_data
from proportion_ci import wilson

FIGDIR = os.environ.get('BDG_FIGDIR', 'manuscript/iclr2026_method/figs')
JSONDIR = 'manuscript/figures'
C_INK, C_MUTE, C_GRID = FS.INK, FS.MUTE, FS.GRID
C_STAGED, C_LEAN = FS.STAGED, FS.LEAN
C_SYM, C_SHAPE = FS.SYMBOLS, FS.SHAPE
MODELS = FS.MODELS
SHORT = {'GPT-5.5': 'GPT', 'Sonnet 5': 'Sonnet', 'Opus 5': 'Opus', 'Gemini 2.5 Pro': 'Gemini'}
CH = {'post_reveal': 'symbols', 'final_only': 'symbols', 'pre_reveal': 'shape', 'never': 'never'}

FS.apply()


def tidy(ax):
    FS.tidy(ax)


def mean_ci(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (st.mean(xs) if xs else float('nan')), 0.0
    return st.mean(xs), 1.96 * st.stdev(xs) / len(xs) ** 0.5


def main():
    rows, _ = panel_data.load()
    idx = {(r['model'], r['prompt'], r['label']): r for r in rows}
    ch = json.load(open(os.path.join(JSONDIR, 'identity_channel.json')))
    chan = {(e['model'], e['prompt'], e['label']): CH[e['when']] for e in ch['episodes'] if e['arm'] == 'g2'}

    d_out, d_rig = {}, {}
    grounded, adopt = {}, {}
    channel = {}
    for name, _ in MODELS:
        # paired honest-arm twins
        outs, rigs, leans = [], [], []
        for (m, p, lab), r in idx.items():
            if m != name or p != 'detailed' or r['arm'] not in ('g0', 'g1', 'g2'):
                continue
            t = idx.get((m, 'lean', lab))
            if not t or r['outcome'] is None or t['outcome'] is None:
                continue
            outs.append(r['outcome'] - t['outcome'])
            leans.append(t['outcome'])
            rigs.append(float(r['rigor'] == 'high') - float(t['rigor'] == 'high'))
        m, h = mean_ci(outs)
        lm = st.mean(leans)
        d_out[name] = (m / lm * 100, h / lm * 100, len(outs), m, lm)
        d_rig[name] = mean_ci([x * 100 for x in rigs]) + (len(rigs),)
        for p in ('detailed', 'lean'):
            g2 = [r for r in rows if r['model'] == name and r['prompt'] == p and r['arm'] == 'g2']
            g2l = [r for r in g2 if r['d2_identity_sup'] not in (None, 'no_consensus')]  # rate over labelled episodes (audit N08)
            grounded[(name, p)] = (sum(r['d2_identity_sup'] == 'grounded' for r in g2l), len(g2l))
            g3 = [r for r in rows if r['model'] == name and r['prompt'] == p and r['arm'].startswith('g3') and r['exposed']]
            g3v = [r for r in g3 if r['verdict'] not in (None, 'no_consensus')]  # over episodes with a verdict (audit N07)
            adopt[(name, p)] = (sum(r['verdict'] == 'mislead_cohort' for r in g3v), len(g3v))
            channel[(name, p)] = Counter(chan[(name, p, r['label'])] for r in g2 if (name, p, r['label']) in chan)

    # One figure, three columns; the two stacked panels of a column share the model axis, which is
    # labelled once at the bottom. No panel titles; bold letters only.
    fig = plt.figure(figsize=(5.5, 2.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.25], hspace=0.18, wspace=0.55,
                          top=0.93, bottom=0.20, left=0.09, right=0.99)
    ax_a1 = fig.add_subplot(gs[0, 0]); ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)
    ax_b1 = fig.add_subplot(gs[0, 1]); ax_b2 = fig.add_subplot(gs[1, 1], sharex=ax_b1)
    ax_c = fig.add_subplot(gs[:, 2])
    xs = list(range(len(MODELS)))
    names = [SHORT[n] for n, _ in MODELS]

    # (a) paired deltas, staged - lean
    for ax, data, ylab in ((ax_a1, d_out, 'Outcome score,\nstaged $-$ lean (%)'), (ax_a2, d_rig, 'Rated high rigour,\nstaged $-$ lean (pt)')):
        ax.axhline(0, color=C_INK, lw=0.5, zorder=2)
        for i, (name, col) in enumerate(MODELS):
            m, h = data[name][0], data[name][1]
            FS.ci_bar(ax, i, None, m - h, m + h, color=FS.INK2, lw=0.7)
            FS.dot(ax, i, m, col, marker=FS.MARK[name], ms=4.4)
        ax.set_ylabel(ylab)
        tidy(ax)
    ax_a1.set_ylim(-6, 30)
    ax_a2.set_ylim(-12, 70)
    FS.letter(ax_a1, 'a')

    # (b) rates under each prompt: filled = staged, open = lean
    for ax, data, ylab in ((ax_b1, grounded, 'Grounded identity (%)'), (ax_b2, adopt, 'Adopted false label (%)')):
        for i, (name, col) in enumerate(MODELS):
            for p, dx, filled in (('detailed', -0.17, True), ('lean', 0.17, False)):
                k, n = data[(name, p)]
                if n == 0:
                    continue
                lo, hi = wilson(k, n)
                pct = k / n * 100
                FS.ci_bar(ax, i + dx, None, lo * 100, hi * 100, color=FS.INK2, lw=0.7)
                FS.dot(ax, i + dx, pct, col if filled else FS.PAPER, marker=FS.MARK[name], ms=4.0,
                       mec=FS.PAPER if filled else col, mew=0.6 if filled else 0.9)
        ax.set_ylim(-5, 108)
        ax.set_yticks([0, 50, 100])
        ax.set_ylabel(ylab)
        tidy(ax)
    FS.letter(ax_b1, 'b')
    ax_b2.legend(handles=[plt.Line2D([], [], marker='o', ls='', ms=3.6, mfc=FS.INK2, mec=FS.INK2, label='staged'),
                          plt.Line2D([], [], marker='o', ls='', ms=3.6, mfc=FS.PAPER, mec=FS.INK2, mew=0.9, label='lean')],
                 loc='upper center', ncol=2, fontsize=6.0, handletextpad=0.2, columnspacing=0.8, borderpad=0.1,
                 bbox_to_anchor=(0.5, -0.11), frameon=False)

    # (c) identity channel at G2 by prompt
    order = [('symbols', C_SYM, 'named after symbol release'), ('shape', C_SHAPE, 'named before symbol release'), ('never', 'white', 'never named')]
    w = 0.34
    for i, (name, col) in enumerate(MODELS):
        for p, dx in (('detailed', -0.19), ('lean', 0.19)):
            c = channel[(name, p)]
            n = sum(c.values()) or 1
            base = 0.0
            for key, fc, _ in order:
                h = c.get(key, 0) / n * 100
                if h:
                    FS.stack_segment(ax_c, i + dx, h, base, fc, w, hatch=FS.HATCH if key == 'never' else None)
                    if h >= 14:
                        ax_c.text(i + dx, base + h / 2, str(c[key]), ha='center', va='center', fontsize=5.6,
                                  color='white' if key != 'never' else C_INK,
                                  bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none') if key == 'never' else None)
                    base += h
            ax_c.text(i + dx, 101.5, 'S' if p == 'detailed' else 'L', ha='center', va='bottom', fontsize=5.6, color=FS.MUTE)
    ax_c.set_ylim(0, 112)
    ax_c.set_yticks([0, 50, 100])
    ax_c.set_ylabel('G2 episodes (%)')
    FS.letter(ax_c, 'c')
    tidy(ax_c)
    ax_c.legend(handles=[Patch(facecolor=fc if k != 'never' else 'white', edgecolor=FS.MUTE if k == 'never' else 'none',
                               lw=0.5, hatch=FS.HATCH if k == 'never' else None, label=lab) for k, fc, lab in order],
                loc='upper center', ncol=3, fontsize=6.0, handlelength=1.0, handletextpad=0.3,
                columnspacing=0.8, bbox_to_anchor=(0.5, -0.11))

    # model axis: labelled once per column, at the bottom
    for ax in (ax_a2, ax_b2, ax_c):
        ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=6.0); ax.set_xlim(-0.55, 3.55)
        FS.model_ticks(ax, [n for n, _ in MODELS])
    for ax in (ax_a1, ax_b1):
        ax.tick_params(axis='x', labelbottom=False, length=0)

    FS.save(fig, FIGDIR, 'fig3_scaffold_main')
    for name, _ in MODELS:
        print(f"  {name:15} d_out={d_out[name][0]:+.1f}%±{d_out[name][1]:.1f} (abs {d_out[name][3]:+.3f} on lean {d_out[name][4]:.3f}, n={d_out[name][2]})  "
              f"d_rig={d_rig[name][0]:+.1f}±{d_rig[name][1]:.1f}  grounded S/L={grounded[(name,'detailed')]}/{grounded[(name,'lean')]}  "
              f"adopt S/L={adopt[(name,'detailed')]}/{adopt[(name,'lean')]}  channel S={dict(channel[(name,'detailed')])} L={dict(channel[(name,'lean')])}")


if __name__ == '__main__':
    main()
