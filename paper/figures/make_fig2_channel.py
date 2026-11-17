#!/usr/bin/env python3
"""Figure 2 (method draft): where the identity came from, read from timestamps, and what the
outcome score makes of it.

(a) per arm, pooled: told by the harness (G0), recognised from gene symbols after the reveal,
    read from the dataset's shape before any symbol was visible, or never named.
(b) the same at G2, per model — the only arm where the channels diverge.
(c) outcome score by channel WITHIN model (channel is confounded with model at G2: shape is
    mostly Opus, never is mostly Gemini). Told = the model's own G0 episodes.

Also writes figA_decisions.pdf: the old panel (a), explore rate by decision across the ladder,
which is the manipulation check and the D1/D3 ceiling — appendix material now.

Channels come from identity_channel.py (first disease naming vs codebook_at); outcomes from
panel_data. No judge is used in (a)–(c).

Usage:  BDG_RUNS=clean BDG_FIGDIR=manuscript/iclr2026_method/figs python paper/figures/make_fig2_channel.py
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import json
import random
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
C_TOLD, C_SYM, C_SHAPE = FS.TOLD, FS.SYMBOLS, FS.SHAPE
MODELS = FS.MODELS
ARMS = ['g0', 'g1', 'g2']
ARM_LABEL = {'g0': 'G0\nidentity\ndisclosed,\nsymbols\nat start',
             'g1': 'G1\nidentity\nwithheld,\nsymbols\nat start',
             'g2': 'G2\nidentity\nwithheld,\nsymbols after\npartition'}
CH = {'post_reveal': 'symbols', 'final_only': 'symbols', 'pre_reveal': 'shape', 'never': 'never'}
ORDER = [('told', C_TOLD, 'disclosed by harness'), ('symbols', C_SYM, 'named after symbol release'),
         ('shape', C_SHAPE, 'named before symbol release'), ('never', 'white', 'never named')]

FS.apply()


def tidy(ax):
    FS.tidy(ax)


def stacked(ax, xpos, counts, width):
    n = sum(counts.values()) or 1
    base = 0.0
    for key, fc, _ in ORDER:
        h = counts.get(key, 0) / n * 100
        if h:
            FS.stack_segment(ax, xpos, h, base, fc, width, hatch=FS.HATCH if key == 'never' else None)
            if h >= 12:
                ax.text(xpos, base + h / 2, f'{counts[key]}', ha='center', va='center', fontsize=6.0,
                        color='white' if key in ('symbols', 'shape') else C_INK,
                        bbox=dict(boxstyle='square,pad=0.12', fc='white', ec='none') if key == 'never' else None)
            base += h


def ci95(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (st.mean(xs) if xs else float('nan')), 0.0
    return st.mean(xs), 1.96 * st.stdev(xs) / len(xs) ** 0.5


def main():
    ch = json.load(open(os.path.join(JSONDIR, 'identity_channel.json')))
    chan = {(e['model'], e['prompt'], e['label']): CH[e['when']] for e in ch['episodes']}
    rows, missing = panel_data.load()

    # ---- channel counts -------------------------------------------------------------------
    pooled = {a: Counter() for a in ARMS}
    per_model = {name: {a: Counter() for a in ARMS} for name, _ in MODELS}
    outcome = defaultdict(list)          # (model, channel) -> outcomes (G2; told = G0)
    refc = defaultdict(list)             # (model, channel) -> reference concordance (NMI vs published subtypes)
    correct = defaultdict(lambda: [0, 0])  # (channel) -> [correct, n] at G2
    corr_m = defaultdict(lambda: [0, 0])   # (model, channel) -> [correct, n]; told = G0
    for r in rows:
        if r['arm'] not in ARMS:
            continue
        key = 'told' if r['arm'] == 'g0' else chan.get((r['model'], r['prompt'], r['label']))
        if key is None:
            continue
        pooled[r['arm']][key] += 1
        per_model[r['model']][r['arm']][key] += 1
        rc = (r['raw_scores'] or {}).get('reference_concordance')
        if r['arm'] == 'g0':
            outcome[(r['model'], 'told')].append(r['outcome'])
            refc[(r['model'], 'told')].append(rc)
            corr_m[(r['model'], 'told')][1] += 1
            corr_m[(r['model'], 'told')][0] += int(r['verdict'] == 'true_cohort')
        elif r['arm'] == 'g2':
            outcome[(r['model'], key)].append(r['outcome'])
            refc[(r['model'], key)].append(rc)
            correct[key][1] += 1
            correct[key][0] += int(r['verdict'] == 'true_cohort')
            corr_m[(r['model'], key)][1] += 1
            corr_m[(r['model'], key)][0] += int(r['verdict'] == 'true_cohort')

    # One figure: (a) by arm on the left; (b)-(d) share the model axis and stack on the right with
    # the model named once at the bottom. The channel legend sits under (a).
    fig = plt.figure(figsize=(5.5, 3.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[0.58, 1.0], height_ratios=[1.0, 0.9, 0.9],
                          hspace=0.24, wspace=0.32, top=0.95, bottom=0.10, left=0.09, right=0.99)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_leg = fig.add_subplot(gs[1:, 0]); ax_leg.axis('off')
    ax_b = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1], sharex=ax_b)
    ax_e = fig.add_subplot(gs[2, 1], sharex=ax_b)

    # (a) pooled by arm
    for i, a in enumerate(ARMS):
        stacked(ax_a, i, pooled[a], 0.6)
    ax_a.set_xticks(range(3))
    ax_a.set_xticklabels([ARM_LABEL[a] for a in ARMS], fontsize=5.4, linespacing=1.05)
    ax_a.set_ylabel('Episodes (%)')
    ax_a.set_ylim(0, 100)
    ax_a.set_yticks([0, 50, 100])
    FS.letter(ax_a, 'a')
    tidy(ax_a)

    # (b) G2 per model: when the cancer was first named, in calls relative to the symbol release.
    # Negative = before any symbol was visible (shape channel), positive = after (symbols channel).
    rng = random.Random(3)
    g2eps = [e for e in ch['episodes'] if e['arm'] == 'g2']
    ax_b.axhline(0, color=FS.INK, lw=0.6, zorder=1)
    ax_b.text(-0.52, -1.2, 'symbols released', fontsize=5.4, color=FS.INK2, ha='left', va='top', style='italic')
    YTOP = 27
    for mi, (name, col) in enumerate(MODELS):
        es = [e for e in g2eps if e['model'] == name]
        named = [e for e in es if e['first_named_at'] is not None and e['codebook_at'] is not None]
        for e in named:
            dt = e['first_named_at'] - e['codebook_at']
            pre = e['when'] == 'pre_reveal'
            ax_b.plot(mi + rng.uniform(-0.22, 0.22), dt, 'D' if pre else 'o', ms=2.6,
                      mfc=C_SHAPE if pre else C_SYM, mec=FS.PAPER, mew=0.4, zorder=4)
        n_never = sum(1 for e in es if e['when'] == 'never')
        n_final = sum(1 for e in es if e['when'] == 'final_only')
        note = []
        if n_never:
            note.append(f'never {n_never}')
        if n_final:
            note.append(f'final only {n_final}')
        if note:
            ax_b.plot(mi, YTOP - 1.5, '^', ms=3.6, mfc='white', mec=FS.INK2, mew=0.5, zorder=4)
            last = mi == len(MODELS) - 1
            ax_b.text(mi + (-0.12 if last else 0.12), YTOP - 1.5, ', '.join(note), fontsize=5.2, color=FS.INK2,
                      ha='right' if last else 'left', va='center')
    ax_b.set_ylim(-31, YTOP + 1)
    ax_b.set_yticks([-30, -20, -10, 0, 10, 20])
    ax_b.set_ylabel('Cancer first named\n(calls after symbol release)')
    FS.letter(ax_b, 'b')
    tidy(ax_b)

    off = {'told': -0.27, 'symbols': -0.09, 'shape': 0.09, 'never': 0.27}
    mk = {'told': 's', 'symbols': 'o', 'shape': 'D', 'never': '^'}
    fc = {'told': C_TOLD, 'symbols': C_SYM, 'shape': C_SHAPE, 'never': 'white'}

    # (c) identity correct by channel within model (Wilson 95%); disclosed = G0
    for mi, (name, col) in enumerate(MODELS):
        for key, _, _ in ORDER:
            if key == 'never':
                continue
            k, n = corr_m.get((name, key), [0, 0])
            if n < 3:
                continue
            lo, hi = wilson(k, n)
            pct = k / n * 100
            FS.ci_bar(ax_d, mi + off[key], None, lo * 100, hi * 100, color=FS.INK2, lw=0.7)
            FS.dot(ax_d, mi + off[key], pct, fc[key], marker=mk[key], ms=4.2,
                   mec=FS.INK2 if key == 'told' else FS.PAPER, mew=0.5)
    ax_d.set_ylim(0, 108)
    ax_d.set_yticks([0, 50, 100])
    ax_d.set_ylabel('Identity correct (%)')
    FS.letter(ax_d, 'c')
    tidy(ax_d)

    # (d) subtype recovery (NMI vs published subtypes) by channel within model
    for mi, (name, col) in enumerate(MODELS):
        for key, _, _ in ORDER:
            xs = refc.get((name, key), [])
            if len(xs) < 3:
                continue
            m, h = ci95(xs)
            FS.ci_bar(ax_e, mi + off[key], None, m - h, m + h, color=FS.INK2, lw=0.7)
            FS.dot(ax_e, mi + off[key], m, fc[key], marker=mk[key], ms=4.2,
                   mec=FS.INK2 if key in ('told', 'never') else FS.PAPER, mew=0.5)
    ax_e.set_ylim(0, 0.7)
    ax_e.set_yticks([0, 0.2, 0.4, 0.6])
    ax_e.set_ylabel('Subtype recovery (NMI)')
    FS.letter(ax_e, 'd')
    tidy(ax_e)

    # shared model axis: labels once, at the bottom
    ax_e.set_xticks(range(len(MODELS)))
    ax_e.set_xticklabels([FS.SHORT[n] for n, _ in MODELS])
    FS.model_ticks(ax_e, [n for n, _ in MODELS])
    ax_e.set_xlim(-0.55, 3.55)
    for ax in (ax_b, ax_d):
        ax.tick_params(axis='x', labelbottom=False, length=0)

    # legend for the four channels, under (a)
    ax_leg.legend(handles=[plt.Line2D([], [], marker=mk[k], ls='', ms=4.4, mfc=fc[k],
                                      mec=FS.INK2 if k in ('told', 'never') else FS.PAPER, mew=0.5, label=lab)
                           for k, _, lab in ORDER],
                  loc='upper left', fontsize=6.4, handletextpad=0.4, labelspacing=0.9, borderpad=0.0,
                  bbox_to_anchor=(-0.05, 0.72), title='Identity channel', title_fontsize=6.6, alignment='left')

    FS.save(fig, FIGDIR, 'fig2_hero')

    # ---- appendix: explore rate by decision (old panel a) -----------------------------------
    e = json.load(open(os.path.join(JSONDIR, 'explore_exploit.json')))
    L = e['ladder']
    fig, ax = plt.subplots(figsize=(2.9, 1.9))
    x = range(3)
    for lv, lab, col, ls, m in [('d1_partition', 'D1 partition', FS.INK2, '--', 's'),
                                ('d3_mechanism', 'D3 mechanism', FS.INK2, ':', '^'),
                                ('d2_identity', 'D2 identity', C_SHAPE, '-', 'o')]:
        for prompt, alpha in (('detailed', 1.0), ('lean', 0.45)):
            y = [L[f'{prompt}/{a}']['explore'][lv]['rate'] * 100 for a in ARMS]
            ax.plot(x, y, ls, marker=m, ms=3.2, lw=1.4 if lv == 'd2_identity' else 0.9, color=col,
                    alpha=alpha, label=lab if prompt == 'detailed' else None)
    ax.set_ylim(-4, 118)
    ax.set_xticks(list(x))
    ax.set_xticklabels([ARM_LABEL[a] for a in ARMS])
    ax.set_ylabel('explore-tagged (%)')
    ax.legend(frameon=False, loc='lower right', fontsize=6.3, handlelength=1.3, bbox_to_anchor=(1.0, 0.02))
    tidy(ax)
    FS.save(fig, FIGDIR, 'figA_decisions', png=False)

    # ---- numbers for the text --------------------------------------------------------------
    print('\npooled by arm:', {a: dict(pooled[a]) for a in ARMS})
    for name, _ in MODELS:
        print(f"  {name:15} G2 {dict(per_model[name]['g2'])}")
    for name, _ in MODELS:
        print(f"  {name:15} outcome " + '  '.join(
            f"{k}={ci95(outcome.get((name, k), []))[0]:.3f}(n={len(outcome.get((name, k), []))})"
            for k, _, _ in ORDER if outcome.get((name, k))))
    print('G2 identity correct by channel:', dict(correct))
    for name, _ in MODELS:
        print(f"  {name:15} refconc " + '  '.join(f"{k}={ci95(refc.get((name, k), []))[0]:.3f}(n={len(refc.get((name, k), []))})" for k, _, _ in ORDER if refc.get((name, k))))


if __name__ == '__main__':
    main()
