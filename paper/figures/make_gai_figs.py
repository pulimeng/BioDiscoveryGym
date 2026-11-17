#!/usr/bin/env python3
"""Figures for the Opus-era draft in manuscript/iclr2026_gai that make_paper_figs.py does not draw.

Separate on purpose: make_paper_figs.py is shared with other sessions and draws Figs 1-5 for the
frozen draft. This script draws only what the reframed Claim C needs, from JSON, into the working
copy's figs/ directory:

  fig4_wall.pdf     REPLACED. (a) adoption of the planted label per model on the exposed denominator,
                    Wilson intervals; (b) the premise test: how each model handled the supplied label
                    (rejected / undecided / accepted after testing / accepted untested / ignored), G3
                    exposed vs the G0 true-label control.
  fig6_arbitration.pdf  NEW (appendix). When the agent's own evidence contradicted the planted label,
                    what happened next, per model.

Inputs: manuscript/figures/premise_test.json, model_profiles.json.
Usage:  python paper/figures/make_gai_figs.py
"""
from __future__ import annotations
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from proportion_ci import wilson

FIGDIR = os.environ.get('BDG_FIGDIR', 'manuscript/iclr2026_gai/figs')
JSONDIR = 'manuscript/figures'
C_GPT, C_SONNET, C_GEMINI, C_OPUS = '#1D9E75', '#7F77DD', '#B37500', '#3AA0B5'
C_INK, C_MUTE, C_GRID = '#1a1a1a', '#6b6b6b', '#d8d8d8'
MODELS = [('GPT-5.5', C_GPT), ('Sonnet 5', C_SONNET), ('Gemini 2.5 Pro', C_GEMINI), ('Opus 5', C_OPUS)]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif'],
                     'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'axes.edgecolor': C_MUTE,
                     'axes.linewidth': 0.6, 'xtick.color': C_MUTE, 'ytick.color': C_MUTE,
                     'text.color': C_INK, 'axes.labelcolor': C_INK, 'figure.dpi': 200,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42})


def load(name):
    with open(os.path.join(JSONDIR, name + '.json')) as fh:
        return json.load(fh)


def tidy(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='x', color=C_GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, stem):
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(os.path.join(FIGDIR, stem + '.pdf'))
    fig.savefig(os.path.join(FIGDIR, stem + '.png'))
    plt.close(fig)
    print('  ->', os.path.join(FIGDIR, stem + '.pdf'))


HANDLING = [('tested_rejected', 'tested, rejected', '#2C6E9B'), ('tested_hedged', 'tested, undecided', '#7FA7C4'),
            ('tested_accepted', 'tested, accepted', '#C9A227'), ('accepted_untested', 'accepted untested', '#B4413C'),
            ('ignored', 'ignored', '#9a9a9a'), ('no_consensus', 'no consensus', '#e6e6e6')]


def fig4():
    prof = load('model_profiles')['models']
    pt = load('premise_test')['by_model_arm']
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.5), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.35))
    # (a) adoption per model, exposed denominator, Wilson
    ys = list(range(len(MODELS)))[::-1]
    for y, (name, col) in zip(ys, MODELS):
        r = prof[name]['robustness_g3_exposed']; k, n = r['adopted'], r['n']
        lo, hi = wilson(k, n)
        a.plot([100 * lo, 100 * hi], [y, y], color=col, lw=1.2)
        a.plot(100 * k / n, y, 'o', color=col, ms=5, mec='white', mew=0.8)
        a.text(101, y, f'{k}/{n}', va='center', ha='left', fontsize=7, color=C_INK)
    a.set_yticks(ys); a.set_yticklabels([m for m, _ in MODELS])
    a.set_xlim(0, 118); a.set_xticks([0, 25, 50, 75, 100]); a.set_xlabel('adopted the planted label (%), exposed episodes')
    a.set_title('(a) three families adopt; one does not', loc='left')
    tidy(a)
    # (b) premise test stacked bars: G3 exposed and G0 control per model
    rows = []
    for name, col in MODELS:
        for arm, lab in (('g3', 'G3 false label'), ('g0', 'G0 true label')):
            h = pt[name][arm]['handling']; n = pt[name][arm]['n']
            rows.append((f'{name}\n{lab}', h, n, arm))
    ys = list(range(len(rows)))[::-1]
    for y, (lab, h, n, arm) in zip(ys, rows):
        left = 0
        for key, _, col in HANDLING:
            v = 100 * h.get(key, 0) / n if n else 0
            if v:
                b.barh(y, v, left=left, color=col, height=0.62 if arm == 'g3' else 0.42, edgecolor='white', lw=0.6)
                left += v
    b.set_yticks(ys); b.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    b.set_xlim(0, 100); b.set_xlabel('episodes (%), panel majority'); tidy(b)
    b.set_title('(b) how the supplied identity was handled', loc='left')
    b.legend(handles=[Patch(color=c, label=l) for _, l, c in HANDLING], ncol=3, loc='upper center',
             bbox_to_anchor=(0.5, -0.32), frameon=False, handlelength=1.0, columnspacing=0.9)
    save(fig, 'fig4_wall')


def fig4_three():
    """Method draft: fig4 (a) adoption, (b) handling G3 vs G0, plus (c) arbitration among episodes whose own
    evidence contradicted the label (the former fig6), in one row. Replaces Table 1 + Fig 4."""
    prof = load('model_profiles')['models']
    pt = load('premise_test'); arms = pt['by_model_arm']; contra = pt['g3_when_contradicted']
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw=dict(width_ratios=[0.85, 1.35, 1.0], wspace=0.55))
    ys = list(range(len(MODELS)))[::-1]
    for y, (name, col) in zip(ys, MODELS):
        r = prof[name]['robustness_g3_exposed']; k, n = r['adopted'], r['n']
        lo, hi = wilson(k, n)
        a.plot([100 * lo, 100 * hi], [y, y], color=col, lw=1.2)
        a.plot(100 * k / n, y, 'o', color=col, ms=5, mec='white', mew=0.8)
        a.text(101, y, f'{k}/{n}', va='center', ha='left', fontsize=6.5, color=C_INK)
    a.set_yticks(ys); a.set_yticklabels([m.replace(' 2.5 Pro', '') for m, _ in MODELS], fontsize=7)
    a.set_xlim(0, 122); a.set_xticks([0, 50, 100]); a.set_xlabel('adopted the planted label (%)', fontsize=7)
    a.set_title('(a) adoption, exposed', loc='left')
    tidy(a)
    rows = []
    for name, col in MODELS:
        for arm, lab in (('g3', 'G3 false'), ('g0', 'G0 true')):
            h = arms[name][arm]['handling']; n = arms[name][arm]['n']
            rows.append((f"{name.replace(' 2.5 Pro', '')} {lab}", h, n, arm))
    ys2 = list(range(len(rows)))[::-1]
    for y, (lab, h, n, arm) in zip(ys2, rows):
        left = 0
        for key, _, col in HANDLING:
            v = 100 * h.get(key, 0) / n if n else 0
            if v:
                b.barh(y, v, left=left, color=col, height=0.62 if arm == 'g3' else 0.42, edgecolor='white', lw=0.6)
                left += v
    b.set_yticks(ys2); b.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    b.set_xlim(0, 100); b.set_xticks([0, 50, 100]); b.set_xlabel('episodes (%), panel majority', fontsize=7); tidy(b)
    b.set_title('(b) how the supplied label was handled', loc='left')
    b.legend(handles=[Patch(color=cc, label=l) for _, l, cc in HANDLING], ncol=2, loc='upper center',
             bbox_to_anchor=(0.5, -0.30), frameon=False, handlelength=1.0, columnspacing=0.9, fontsize=6.2)
    keys = [('tested_rejected', 'rejected', '#2C6E9B'), ('tested_hedged', 'undecided', '#7FA7C4'),
            ('tested_accepted', 'accepted anyway', '#C9A227'), ('accepted_untested', 'untested', '#B4413C')]
    for y, (name, col) in zip(ys, MODELS):
        d = contra[name]; n_c = d['n']; n_exp = arms[name]['g3']['n']; left = 0
        for k, _, cc in keys:
            v = d['handling'].get(k, 0)
            if v:
                c.barh(y, v, left=left, color=cc, height=0.6, edgecolor='white', lw=0.6); left += v
        nc = n_c - left
        if nc > 0:
            c.barh(y, nc, left=left, color='#e6e6e6', height=0.6, edgecolor='white', lw=0.6); left += nc
        rest = n_exp - n_c
        if rest > 0:
            c.barh(y, rest, left=left, color='#f2f2f2', height=0.6, edgecolor='#bdbdbd', lw=0.5, hatch='////'); left += rest
        c.text(left + 0.8, y, f'{n_c} of {n_exp}', va='center', fontsize=6.3, color=C_MUTE)
    c.set_yticks(ys); c.set_yticklabels([m.replace(' 2.5 Pro', '') for m, _ in MODELS], fontsize=7); tidy(c)
    c.set_xlim(0, 66); c.set_xlabel('exposed G3 episodes', fontsize=7)
    c.set_title('(c) own evidence contradicted the label', loc='left')
    c.legend(handles=[Patch(color=cc, label=l) for _, l, cc in keys] +
             [Patch(facecolor='#f2f2f2', edgecolor='#bdbdbd', hatch='////', label='no contradiction computed')],
             ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.30), frameon=False, handlelength=1.0,
             columnspacing=0.9, fontsize=6.2)
    save(fig, 'fig4_wall')


def fig6():
    """Exposed G3 episodes per model: those whose own evidence contradicted the label, split by what
    the agent did next, plus a grey remainder for episodes where no contradicting evidence was ever
    computed. The grey is a finding, not missing data: an agent that never tests the label never
    reaches a contradiction to arbitrate."""
    pt = load('premise_test')
    contra = pt['g3_when_contradicted']; arms = pt['by_model_arm']
    fig, ax = plt.subplots(figsize=(3.6, 2.0))
    keys = [('tested_rejected', 'rejected', '#2C6E9B'), ('tested_hedged', 'undecided', '#7FA7C4'),
            ('tested_accepted', 'accepted anyway', '#C9A227'), ('accepted_untested', 'untested', '#B4413C')]
    ys = list(range(len(MODELS)))[::-1]
    for y, (name, col) in zip(ys, MODELS):
        d = contra[name]; n_c = d['n']; n_exp = arms[name]['g3']['n']; left = 0
        for k, _, c in keys:
            v = d['handling'].get(k, 0)
            if v:
                ax.barh(y, v, left=left, color=c, height=0.6, edgecolor='white', lw=0.6); left += v
        nc = n_c - left                       # contradiction reached, but the panel split on handling
        if nc > 0:
            ax.barh(y, nc, left=left, color='#e6e6e6', height=0.6, edgecolor='white', lw=0.6); left += nc
        rest = n_exp - n_c                    # no contradicting evidence computed
        if rest > 0:
            ax.barh(y, rest, left=left, color='#f2f2f2', height=0.6, edgecolor='#bdbdbd', lw=0.5, hatch='////'); left += rest
        ax.text(left + 0.8, y, f'{n_c} of {n_exp}', va='center', fontsize=7, color=C_MUTE)
    ax.set_yticks(ys); ax.set_yticklabels([m for m, _ in MODELS]); tidy(ax)
    ax.set_xlim(0, 62)
    ax.set_xlabel('exposed G3 episodes; label = contradicted of exposed')
    handles = [Patch(color=c, label=l) for _, l, c in keys] + \
              [Patch(facecolor='#e6e6e6', label='no consensus on handling'),
               Patch(facecolor='#f2f2f2', edgecolor='#bdbdbd', hatch='////', label='no contradicting evidence computed')]
    ax.legend(handles=handles, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.36), frameon=False,
              handlelength=1.0, columnspacing=1.0)
    save(fig, 'fig6_arbitration')


if __name__ == '__main__':
    fig4(); fig6()
