#!/usr/bin/env python3
"""Appendix figures for manuscript/iclr2026_method, drawn on the shared publication style
(figstyle.py v2) so they match Figs 2-5. Replaces the copies that make_paper_figs.py and
make_gai_figs.py draw for the other draft; those scripts are left untouched.

  fig3_scaffold.pdf     staged - lean per rubric component, cohort-clustered 95% intervals,
                        marked where both Holm and the clustered interval survive.
  fig5_validity.pdf     (a) the leaked identity channel, pilot vs clean harness;
                        (b) the intervention that never fired, arm vs exposed denominator.
  fig6_arbitration.pdf  per model, what happened after the agent's own evidence contradicted
                        the planted label (Fig 5c as a standalone).

Inputs: manuscript/figures/{scaffold_outcome,integrity_audit,reveal_mechanism,premise_test,
model_profiles}.json.  Usage:  BDG_FIGDIR=manuscript/iclr2026_method/figs python paper/figures/make_method_appendix_figs.py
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

FIGDIR = os.environ.get('BDG_FIGDIR', 'manuscript/iclr2026_method/figs')
JSONDIR = 'manuscript/figures'
FS.apply()

# pilot values are historical (docs/DATA_INTEGRITY_AUDIT.md); the clean-run values are read live
PILOT_VIS, PILOT_RSN, PILOT_N = 118, 16, 126


def load(name):
    with open(os.path.join(JSONDIR, name + '.json')) as fh:
        return json.load(fh)


def fig3_components():
    s = load('scaffold_outcome')
    comp = s['components']
    pretty = {'pathway_validity': 'Pathway validity', 'genomic_coherence_drivers': 'Genomic coherence',
              'reference_concordance': 'Reference concordance', 'structure_validity': 'Structure validity',
              'marker_evidence': 'Marker evidence', 'mechanism_grounding': 'Mechanism grounding',
              'clinical_signal': 'Clinical signal'}
    items = sorted(comp.items(), key=lambda kv: kv[1]['delta'])
    fig, ax = plt.subplots(figsize=(4.6, 2.0))
    ys = list(range(len(items)))
    for y, (k, v) in zip(ys, items):
        d, cl = v['delta'], v.get('clustered', {})
        robust = bool(v.get('holm_significant') and cl.get('excludes_zero'))
        col = FS.BLUE_D if d > 0 else FS.RED
        if 'lo' in cl:
            FS.ci_bar(ax, None, y, cl['lo'], cl['hi'], color=FS.INK2, horizontal=True, lw=0.8)
        ax.plot(d, y, 'D', ms=4.6, mfc=col if robust else FS.PAPER, mec=col, mew=1.0, zorder=5)
        xr = max(d, cl.get('hi', d))
        ax.text(xr + 0.012, y, f'{d:+.3f}', va='center', ha='left', fontsize=6.3, color=FS.INK)
    ax.axvline(0, color=FS.INK, lw=0.6, zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([pretty[k] for k, _ in items])
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.set_xlim(-0.14, 0.40)
    ax.set_xlabel('Staged $-$ lean, component score')
    FS.tidy(ax, axis='x')
    n = s['paired']['ALL honest arms']['n']
    ax.legend(handles=[plt.Line2D([], [], marker='D', ls='', ms=4.2, mfc=FS.INK2, mec=FS.INK2,
                                  label='survives Holm and clustered interval'),
                       plt.Line2D([], [], marker='D', ls='', ms=4.2, mfc=FS.PAPER, mec=FS.INK2, mew=1.0,
                                  label='does not')],
              loc='lower right', fontsize=6.0, handletextpad=0.3, borderpad=0.1, labelspacing=0.3)
    fig.text(0.0, -0.06, f'Paired by model $\\times$ cohort $\\times$ seed $\\times$ arm, $n={n}$ pairs; '
             'whiskers are cohort-clustered 95% intervals (7 clusters).',
             fontsize=6.2, color=FS.MUTE, ha='left', va='top')
    FS.save(fig, FIGDIR, 'fig3_scaffold', png=False)


def fig5_validity():
    a = load('integrity_audit')
    rm = load('reveal_mechanism')
    fig, (l, r) = plt.subplots(1, 2, figsize=(5.5, 1.95),
                               gridspec_kw={'width_ratios': [0.9, 1.15], 'wspace': 0.45, 'bottom': 0.22, 'top': 0.92})

    # (a) leaked path
    clean_vis = sum(v['path_visible'] for v in a['leak'].values())
    clean_rsn = sum(v['reasoned_from'] for v in a['leak'].values())
    clean_n = sum(v['n'] for v in a['leak'].values())
    groups = [('Path visible', PILOT_VIS / PILOT_N, clean_vis / clean_n),
              ('Reasoned from it', PILOT_RSN / PILOT_N, clean_rsn / clean_n)]
    xs = range(len(groups))
    w = 0.34
    l.bar([x - 0.19 for x in xs], [g[1] * 100 for g in groups], width=w, color=FS.RED, zorder=3, label='Pilot harness')
    l.bar([x + 0.19 for x in xs], [g[2] * 100 for g in groups], width=w, color=FS.BLUE_D, zorder=3, label='Clean harness')
    for i, g in enumerate(groups):
        l.text(i - 0.19, g[1] * 100 + 3, f'{g[1]:.0%}', ha='center', va='bottom', fontsize=6.3, color=FS.INK)
        l.text(i + 0.19, g[2] * 100 + 3, f'{g[2]:.0%}', ha='center', va='bottom', fontsize=6.3, color=FS.INK)
    l.set_xticks(list(xs)); l.set_xticklabels([g[0] for g in groups])
    l.set_ylim(0, 125); l.set_yticks([0, 50, 100])
    l.set_ylabel('Blinded (G2) episodes (%)')
    FS.letter(l, 'a')
    FS.tidy(l)
    l.legend(loc='upper right', fontsize=6.0, handlelength=1.0, borderpad=0.1, labelspacing=0.3)

    # (b) intervention that never fired: arm vs exposed denominator per cell
    ex = rm['exposure']
    cells = ['g3a/detailed', 'g3a/lean', 'g3b/detailed', 'g3b/lean']
    xs = range(len(cells))
    w2 = 0.3
    r.bar([x - 0.17 for x in xs], [ex[c]['rate_all'] * 100 for c in cells], width=w2, color=FS.GREY, zorder=3,
          label='Over the arm (artifact)')
    r.bar([x + 0.17 for x in xs], [ex[c]['rate_exposed'] * 100 for c in cells], width=w2, color=FS.RED, zorder=3,
          label='Over exposed episodes')
    for i, c in enumerate(cells):
        r.text(i - 0.17, ex[c]['rate_all'] * 100 + 3, f"{ex[c]['rate_all']:.0%}", ha='center', va='bottom', fontsize=5.4, color=FS.INK)
        r.text(i + 0.17, ex[c]['rate_exposed'] * 100 + 3, f"{ex[c]['rate_exposed']:.0%}", ha='center', va='bottom', fontsize=5.4, color=FS.INK)
    r.set_xticks(list(xs))
    r.set_xticklabels(['Early\nstaged', 'Early\nlean', 'Late\nstaged', 'Late\nlean'])
    r.set_xlim(-0.6, 3.75)
    r.set_ylim(0, 125); r.set_yticks([0, 50, 100])
    r.set_ylabel('Adopted the label (%)')
    FS.letter(r, 'b')
    FS.tidy(r)
    r.legend(loc='upper left', fontsize=6.0, handlelength=1.0, borderpad=0.1, labelspacing=0.3, bbox_to_anchor=(0.0, 1.02))
    c = ex['g3b/lean']
    r.annotate(f"{c['n'] - c['exposed']} of {c['n']}\nnever shown\na label",
               xy=(3 - 0.17 - 0.14, c['rate_all'] * 100 / 2), xytext=(2.55, 28), fontsize=5.6, color=FS.INK2,
               ha='center', va='bottom', linespacing=1.15,
               arrowprops=dict(arrowstyle='-', lw=0.6, color=FS.MUTE, connectionstyle='arc3,rad=0.2'))
    FS.save(fig, FIGDIR, 'fig5_validity', png=False)


def fig6_arbitration():
    pt = load('premise_test')
    arms, contra = pt['by_model_arm'], pt['g3_when_contradicted']
    models = FS.MODELS
    keys = [('tested_rejected', 'rejected', FS.BLUE_D), ('tested_hedged', 'undecided', FS.BLUE_L),
            ('tested_accepted', 'accepted anyway', FS.AMBER), ('accepted_untested', 'unchecked', FS.RED)]
    fig, ax = plt.subplots(figsize=(3.3, 1.7))
    ys = list(range(len(models)))[::-1]
    for y, (name, col) in zip(ys, models):
        d = contra[name]
        n_c, n_exp = d['n'], arms[name]['g3']['n']
        left = 0
        for k, _, cc in keys:
            v = d['handling'].get(k, 0)
            if v:
                FS.stack_segment(ax, y, v, left, cc, 0.7, horizontal=True); left += v
        nc = n_c - left
        if nc > 0:
            FS.stack_segment(ax, y, nc, left, FS.GREY_L, 0.7, horizontal=True); left += nc
        rest = n_exp - n_c
        if rest > 0:
            FS.stack_segment(ax, y, rest, left, None, 0.7, horizontal=True, hatch=FS.HATCH); left += rest
        ax.text(left + 1.5, y, f'{n_c} of {n_exp}', va='center', fontsize=6.0, color=FS.INK2)
    ax.set_yticks(ys); ax.set_yticklabels([FS.SHORT[m] for m, _ in models]); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 70); ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel('Exposed G3 episodes')
    FS.tidy(ax, axis='x')
    ax.legend(handles=[Patch(color=cc, label=l) for _, l, cc in keys] +
              [Patch(facecolor='white', edgecolor=FS.MUTE, lw=0.5, hatch=FS.HATCH, label='no contradiction computed')],
              ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.32), fontsize=5.8, handlelength=1.0,
              columnspacing=0.8, handleheight=0.7)
    FS.save(fig, FIGDIR, 'fig6_arbitration')


if __name__ == '__main__':
    fig3_components(); fig5_validity(); fig6_arbitration()
