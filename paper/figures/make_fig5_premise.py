#!/usr/bin/env python3
"""Figure 5 (method draft): the premise test. (a) adoption of the planted label per model on the
exposed denominator; (b) how the supplied identity was handled, false label (G3, exposed) against
the true-label control (G0); (c) arbitration: among exposed G3 episodes whose own evidence
contradicted the label, what the agent did next. Shared style: figstyle.py.

Usage:  BDG_FIGDIR=manuscript/iclr2026_method/figs python paper/figures/make_fig5_premise.py
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as FS
from proportion_ci import wilson

FIGDIR = os.environ.get('BDG_FIGDIR', 'manuscript/iclr2026_method/figs')
JSONDIR = 'manuscript/figures'
FS.apply()


def load(name):
    with open(os.path.join(JSONDIR, name + '.json')) as fh:
        return json.load(fh)


def main():
    prof = load('model_profiles')['models']
    pt = load('premise_test')
    arms, contra = pt['by_model_arm'], pt['g3_when_contradicted']
    models = FS.MODELS

    # One figure, one shared row per model: the model is named once, on the left; the three
    # columns are three readings of the same rows. Axes abut, only the first carries y labels,
    # faint rules run across the whole width to bind each row together.
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(5.5, 2.05), sharey=True,
                                  gridspec_kw=dict(width_ratios=[0.9, 1.6, 1.15], wspace=0.14,
                                                   left=0.10, right=0.995, top=0.92, bottom=0.34))
    ys = list(range(len(models)))[::-1]
    ROWH = 1.0
    for ax in (a, b, c):
        for y in ys:
            ax.axhline(y - ROWH / 2, color=FS.GRID, lw=0.45, zorder=0)
        ax.axhline(max(ys) + ROWH / 2, color=FS.GRID, lw=0.45, zorder=0)
        ax.set_ylim(min(ys) - ROWH / 2, max(ys) + ROWH / 2)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.grid(False)
    a.set_yticks(ys)
    a.set_yticklabels([FS.SHORT[m] for m, _ in models], fontsize=7, color=FS.INK)
    FS.model_ticks(a, [m for m, _ in models], axis='y')

    # (a) adoption of the planted label, exposed denominator
    for y, (name, col) in zip(ys, models):
        r = prof[name]['robustness_g3_exposed']
        k, n = r['adopted'], r['n']
        lo, hi = wilson(k, n)
        FS.ci_bar(a, None, y, 100 * lo, 100 * hi, color=FS.INK2, horizontal=True, lw=0.8)
        FS.dot(a, 100 * k / n, y, col, marker=FS.MARK[name], ms=4.6)
        a.text(100 * k / n, y + 0.30, f'{k}/{n}', va='center', ha='center', fontsize=5.6, color=FS.INK2)
    a.set_xlim(0, 108)
    a.set_xticks([0, 50, 100])
    a.set_xlabel('Adopted the planted label\n(% of episodes)', fontsize=6.5)
    FS.letter(a, 'a')

    # (b) handling of the supplied identity: false label (G3) above, true label (G0) below, per row
    for y, (name, col) in zip(ys, models):
        for arm, dy, lab in (('g3', +0.21, 'false (G3)'), ('g0', -0.21, 'true (G0)')):
            h = arms[name][arm]['handling']
            n = arms[name][arm]['n']
            left = 0
            for key, _, cc in FS.HANDLING:
                v = 100 * h.get(key, 0) / n if n else 0
                if v:
                    FS.stack_segment(b, y + dy, v, left, cc, 0.36, horizontal=True)
                    left += v
            b.text(101.5, y + dy, lab, va='center', ha='left', fontsize=5.4, color=FS.MUTE)
    b.set_xlim(0, 130)
    b.set_xticks([0, 50, 100])
    b.set_xlabel('What the agent did with the label\n(% of episodes)', fontsize=6.5)
    FS.letter(b, 'b')

    # (c) every exposed G3 episode, split by handling as in (b); solid where a computed result
    # contradicted the label, enclosed in a dashed box where no result did (same colours as (b)).
    from collections import Counter
    from matplotlib.patches import Rectangle
    order = [k for k, _, _ in FS.HANDLING]
    colour = {k: cc for k, _, cc in FS.HANDLING}
    norm = lambda h: 'no_consensus' if h in (None, 'null') else h
    eps_all = [e for e in pt['episodes'] if e['arm'].startswith('g3') and e['exposed']]
    for y, (name, col) in zip(ys, models):
        eps = [e for e in eps_all if e['model'] == name]
        contr = Counter(norm(e['handling']) for e in eps if e['direction'] == 'contradicts_supplied')
        nonc = Counter(norm(e['handling']) for e in eps if e['direction'] != 'contradicts_supplied')
        left = 0
        for k in order:
            if contr.get(k):
                FS.stack_segment(c, y, contr[k], left, colour[k], 0.5, horizontal=True); left += contr[k]
        n_c = left
        for k in order:
            if nonc.get(k):
                FS.stack_segment(c, y, nonc[k], left, colour[k], 0.5, horizontal=True)
                left += nonc[k]
        if left > n_c:
            c.add_patch(Rectangle((n_c, y - 0.31), left - n_c, 0.62, fill=False, ls=(0, (2.5, 1.5)), lw=0.8,
                                  ec=FS.INK2, zorder=4))
            if y == ys[0]:
                c.text(n_c + (left - n_c) / 2, y + 0.36, 'no result contradicted the label', ha='center', va='bottom',
                       fontsize=5.4, color=FS.INK2, style='italic')
        c.text(left + 1.5, y, f'{n_c} of {len(eps)}', va='center', fontsize=5.6, color=FS.INK2)
    c.set_xlim(0, 72)
    c.set_xticks([0, 20, 40, 60])
    c.set_xlabel('Did its own results contradict the label?\n(episodes; dashed box = no)', fontsize=6.5)
    FS.letter(c, 'c')
    LEG = [('tested, rejected', FS.BLUE_D), ('tested, undecided', FS.BLUE_L), ('tested, accepted', FS.AMBER),
           ('accepted untested', FS.RED), ('ignored', FS.GREY), ('no consensus', FS.GREY_L)]
    fig.legend(handles=[Patch(color=cc, label=l) for l, cc in LEG],
               ncol=3, loc='lower center', bbox_to_anchor=(0.53, 0.0), fontsize=5.9, handlelength=1.0,
               columnspacing=1.0, handleheight=0.7, handletextpad=0.4)
    for ax in (a, b, c):
        FS.tidy(ax, axis='x'); ax.grid(False)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)

    FS.save(fig, FIGDIR, 'fig4_wall')


if __name__ == '__main__':
    main()
