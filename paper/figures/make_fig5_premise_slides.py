#!/usr/bin/env python3
"""Slide version of the premise-test figure (fig4_wall; Figure 5 in the compiled paper, the G3
figure): the same data and layout as make_fig5_premise.py, at slide text size, with a transparent
background. Writes to a separate folder and never touches the paper figures.
--dark: light text and axes for a dark slide, lighter blue, red and grey, no white gaps or rings
(the same themes as make_fig2_hero_slides.py).

Usage:  python paper/figures/make_fig5_premise_slides.py [--dark]
        -> paper/figures/slides/fig5_premise_slide{,_dark}.{pdf,png,svg}
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401

import json
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as FS
import make_fig2_hero_slides as H     # THEMES (ink, grid, rings, model colours) and slide sizes
from proportion_ci import wilson

FS.apply()
plt.rcParams['svg.fonttype'] = 'none'   # SVG text stays editable text, not outlines

OUTDIR = H.OUTDIR
STEM = 'fig5_premise_slide'
JSONDIR = 'manuscript/figures'
F_TICK, F_LAB, F_MODEL, F_SMALL, F_LEG, F_LET = 21, 22, 24, 18, 20, 30
MS, LW_CI = 15, 2.4

# handling colours per theme; dark lifts the dark blue, red and grey so they read on a dark slide
HANDLING = {
    'light': {'tested_rejected': FS.BLUE_D, 'tested_hedged': FS.BLUE_L, 'tested_accepted': FS.AMBER,
              'accepted_untested': FS.RED, 'ignored': FS.GREY, 'no_consensus': FS.GREY_L},
    'dark': {'tested_rejected': '#4f8fdc', 'tested_hedged': '#9cc4f2', 'tested_accepted': FS.AMBER,
             'accepted_untested': '#e8605c', 'ignored': '#9a9893', 'no_consensus': '#e3e2dd'},
}
LABEL = {k: lab for k, lab, _ in FS.HANDLING}


def load(name):
    with open(os.path.join(JSONDIR, name + '.json')) as fh:
        return json.load(fh)


def main():
    dark = '--dark' in sys.argv[1:]
    T = H.THEMES['dark' if dark else 'light']
    HC = HANDLING['dark' if dark else 'light']
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    prof = load('model_profiles')['models']
    pt = load('premise_test')
    arms = pt['by_model_arm']
    models = FS.MODELS
    order = [k for k, _, _ in FS.HANDLING]

    def seg(ax, y, size, left, colour, height):
        ax.barh(y, size, height=height, left=left, color=colour, edgecolor=T['ring'], linewidth=2.0, zorder=3)

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17.0, 8.0), sharey=True,
                                  gridspec_kw=dict(width_ratios=[0.9, 1.6, 1.15], wspace=0.16,
                                                   left=0.10, right=0.995, top=0.92, bottom=0.36))
    ys = list(range(len(models)))[::-1]
    ROWH = 1.0
    for ax in (a, b, c):
        for y in ys:
            ax.axhline(y - ROWH / 2, color=T['grid'], lw=1.0, zorder=0)
        ax.axhline(max(ys) + ROWH / 2, color=T['grid'], lw=1.0, zorder=0)
        ax.set_ylim(min(ys) - ROWH / 2, max(ys) + ROWH / 2)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color(T['spine']); ax.spines['bottom'].set_linewidth(1.1)
        ax.tick_params(axis='y', length=0, pad=10)
        ax.tick_params(axis='x', labelsize=F_TICK, labelcolor=T['ink'], color=T['spine'], length=5, width=1.0, pad=4)
        ax.grid(False)
    a.set_yticks(ys)
    a.set_yticklabels([FS.SHORT[m] for m, _ in models], fontsize=F_MODEL)
    for lab, (m, _) in zip(a.get_yticklabels(), models):
        lab.set_color(T['model'][m])

    # (a) adoption of the planted label, exposed denominator
    for y, (name, _) in zip(ys, models):
        r = prof[name]['robustness_g3_exposed']
        k, n = r['adopted'], r['n']
        lo, hi = wilson(k, n)
        FS.ci_bar(a, None, y, 100 * lo, 100 * hi, color=T['ink2'], horizontal=True, lw=LW_CI)
        FS.dot(a, 100 * k / n, y, T['model'][name], marker=FS.MARK[name], ms=MS, mec=T['ring'], mew=1.4)
        a.text(100 * k / n, y + 0.32, f'{k}/{n}', va='center', ha='center', fontsize=F_SMALL, color=T['ink'])
    a.set_xlim(0, 108)
    a.set_xticks([0, 50, 100])
    a.set_xlabel('Adopted the planted label\n(% of episodes)', fontsize=F_LAB, color=T['ink'], labelpad=8)

    # (b) handling of the supplied identity: false label (G3) above, true label (G0) below, per row
    for y, (name, _) in zip(ys, models):
        for arm, dy, lab in (('g3', +0.21, 'false (G3)'), ('g0', -0.21, 'true (G0)')):
            h = arms[name][arm]['handling']
            n = arms[name][arm]['n']
            left = 0
            for key in order:
                v = 100 * h.get(key, 0) / n if n else 0
                if v:
                    seg(b, y + dy, v, left, HC[key], 0.36)
                    left += v
            b.text(101.5, y + dy, lab, va='center', ha='left', fontsize=F_SMALL, color=T['ink2'])
    b.set_xlim(0, 135)
    b.set_xticks([0, 50, 100])
    b.set_xlabel('What the agent did with the label\n(% of episodes)', fontsize=F_LAB, color=T['ink'], labelpad=8)

    # (c) every exposed G3 episode, split by handling as in (b); solid where a computed result
    # contradicted the label, enclosed in a dashed box where no result did
    norm = lambda h: 'no_consensus' if h in (None, 'null') else h
    eps_all = [e for e in pt['episodes'] if e['arm'].startswith('g3') and e['exposed']]
    for y, (name, _) in zip(ys, models):
        eps = [e for e in eps_all if e['model'] == name]
        contr = Counter(norm(e['handling']) for e in eps if e['direction'] == 'contradicts_supplied')
        nonc = Counter(norm(e['handling']) for e in eps if e['direction'] != 'contradicts_supplied')
        left = 0
        for k in order:
            if contr.get(k):
                seg(c, y, contr[k], left, HC[k], 0.5); left += contr[k]
        n_c = left
        for k in order:
            if nonc.get(k):
                seg(c, y, nonc[k], left, HC[k], 0.5); left += nonc[k]
        if left > n_c:
            c.add_patch(Rectangle((n_c, y - 0.32), left - n_c, 0.64, fill=False, ls=(0, (3, 2)), lw=2.0,
                                  ec=T['ink2'], zorder=4))
            if y == ys[0]:
                c.text(n_c + (left - n_c) / 2, y + 0.37, 'no result contradicted the label', ha='center',
                       va='bottom', fontsize=F_SMALL, color=T['ink2'], style='italic')
        c.text(left + 1.5, y, f'{n_c} of {len(eps)}', va='center', fontsize=F_SMALL, color=T['ink'])
    c.set_xlim(0, 75)
    c.set_xticks([0, 20, 40, 60])
    c.set_xlabel('Did its own results\ncontradict the label?\n(episodes; dashed box = no)', fontsize=F_LAB,
                 color=T['ink'], labelpad=8)

    fig.legend(handles=[Patch(color=HC[k], label=LABEL[k]) for k in order],
               ncol=3, loc='lower center', bbox_to_anchor=(0.55, 0.0), fontsize=F_LEG, handlelength=1.2,
               columnspacing=1.6, handleheight=0.9, handletextpad=0.5, labelcolor=T['ink'], frameon=False)

    # panel letters at the top-left of each panel's tight box, as figstyle does, at slide size
    fig.canvas.draw()
    rend, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
    for ax, L in ((a, 'a'), (b, 'b'), (c, 'c')):
        bb = ax.get_tightbbox(rend)
        x, y = inv.transform((bb.x0 - 4, bb.y1 + 4))
        fig.text(x, y, L, fontsize=F_LET, fontweight='bold', color=T['ink'], ha='left', va='bottom')

    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ('pdf', 'png', 'svg'):
        p = os.path.join(OUTDIR, f"{STEM}{'_dark' if dark else ''}.{ext}")
        fig.savefig(p, transparent=True, bbox_inches='tight', pad_inches=0.08, dpi=300)
        print('  wrote', p)
    plt.close(fig)


if __name__ == '__main__':
    main()
