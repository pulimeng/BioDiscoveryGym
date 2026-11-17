#!/usr/bin/env python3
"""Slide version of the paper's identity-channel figure (fig2_hero; Figure 3 in the compiled
paper): the same data and layout as make_fig2_channel.py, with larger text and marks, darker labels
and a transparent background. Writes to a separate folder and never touches the paper figures.
--dark: light text and axes for a dark slide, lighter blue and red, no white fills or marker rings.

Usage:  BDG_RUNS=clean python paper/figures/make_fig2_hero_slides.py [--dark]
        -> paper/figures/slides/fig2_hero_slide{,_dark}.{pdf,png,svg}
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401

import json
import os
import random
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as FS
import make_fig2_channel as M       # ARMS, ARM_LABEL, CH, ORDER, JSONDIR, ci95
import panel_data
from proportion_ci import wilson

plt.rcParams['svg.fonttype'] = 'none'   # SVG text stays editable text, not outlines

OUTDIR = os.environ.get('BDG_SLIDEDIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'slides'))
STEM = 'fig2_hero_slide'
MODELS = FS.MODELS

THEMES = {
    'light': dict(ink=FS.INK, ink2=FS.INK2, grid='#d6d5d0', spine=FS.MUTE, ring=FS.PAPER, hollow='white',
                  sym=FS.SYMBOLS, shape=FS.SHAPE, told=FS.TOLD, on_bar='white', on_told=FS.INK, never_box='white',
                  model=dict(FS.MODEL)),
    'dark': dict(ink='#f2f2f2', ink2='#d0d0d0', grid='#5c5c5c', spine='#b0b0b0', ring='none', hollow='none',
                 sym='#6ea0dc', shape='#e8706a', told='#b4b4b4', on_bar='#111111', on_told='#111111', never_box='#24262b',
                 model={'GPT-5.5': '#a99ef0', 'Sonnet 5': '#3fd69b', 'Opus 5': '#ff8f52', 'Gemini 2.5 Pro': '#e08cc0'}),
}
T = THEMES['light']

# slide sizes (points)
F_TICK, F_LAB, F_ARM, F_COUNT, F_NOTE, F_LEG, F_LEGT, F_LET = 21, 22, 18, 21, 18, 22, 23, 30
MS_B, MS, LW_CI = 8.5, 13, 2.2


def stacked(ax, xpos, counts, width):
    n = sum(counts.values()) or 1
    base = 0.0
    for key, fc, _ in M.ORDER:
        h = counts.get(key, 0) / n * 100
        if not h:
            continue
        if key == 'never':
            ax.bar(xpos, h, width, bottom=base, color=T['hollow'], edgecolor=T['ink2'], hatch=FS.HATCH, linewidth=1.2, zorder=3)
        else:
            fill = {'told': T['told'], 'symbols': T['sym'], 'shape': T['shape']}[key]
            ax.bar(xpos, h, width, bottom=base, color=fill, edgecolor=T['ring'], linewidth=2.0, zorder=3)
        if h >= 12:
            ax.text(xpos, base + h / 2, f'{counts[key]}', ha='center', va='center', fontsize=F_COUNT,
                    color=T['on_bar'] if key in ('symbols', 'shape') else (T['on_told'] if key == 'told' else T['ink']),
                    zorder=4, bbox=dict(boxstyle='square,pad=0.15', fc=T['never_box'], ec='none')
                    if key == 'never' and T['never_box'] else None)
        base += h


def tidy(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color=T['grid'], lw=0.9, zorder=0)
    ax.grid(axis='x', visible=False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_linewidth(1.1)
        ax.spines[s].set_color(T['spine'])
    ax.tick_params(labelsize=F_TICK, labelcolor=T['ink'], color=T['spine'], length=5, width=1.0, pad=4)
    ax.yaxis.label.set_color(T['ink'])
    ax.yaxis.label.set_fontsize(F_LAB)


def main():
    global T
    dark = '--dark' in sys.argv[1:]
    T = THEMES['dark' if dark else 'light']
    plt.rcParams['hatch.color'] = T['ink2']
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    ch = json.load(open(os.path.join(M.JSONDIR, 'identity_channel.json')))
    chan = {(e['model'], e['prompt'], e['label']): M.CH[e['when']] for e in ch['episodes']}
    rows, _ = panel_data.load()

    ARMS = M.ARMS
    pooled = {a: Counter() for a in ARMS}
    refc = defaultdict(list)
    corr_m = defaultdict(lambda: [0, 0])
    for r in rows:
        if r['arm'] not in ARMS:
            continue
        key = 'told' if r['arm'] == 'g0' else chan.get((r['model'], r['prompt'], r['label']))
        if key is None:
            continue
        pooled[r['arm']][key] += 1
        rc = (r['raw_scores'] or {}).get('reference_concordance')
        if r['arm'] in ('g0', 'g2'):
            refc[(r['model'], key)].append(rc)
            corr_m[(r['model'], key)][1] += 1
            corr_m[(r['model'], key)][0] += int(r['verdict'] == 'true_cohort')

    fig = plt.figure(figsize=(14.0, 11.0))
    gs = fig.add_gridspec(3, 2, width_ratios=[0.58, 1.0], height_ratios=[1.0, 0.9, 0.9],
                          hspace=0.30, wspace=0.34, top=0.95, bottom=0.08, left=0.08, right=0.99)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_leg = fig.add_subplot(gs[1:, 0]); ax_leg.axis('off')
    ax_b = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1], sharex=ax_b)
    ax_e = fig.add_subplot(gs[2, 1], sharex=ax_b)

    # (a) pooled by arm
    for i, a in enumerate(ARMS):
        stacked(ax_a, i, pooled[a], 0.62)
    ax_a.set_xticks(range(3))
    ax_a.set_ylabel('Episodes (%)')
    ax_a.set_ylim(0, 100)
    ax_a.set_yticks([0, 50, 100])
    tidy(ax_a)
    ax_a.set_xticklabels([M.ARM_LABEL[a] for a in ARMS], fontsize=F_ARM, linespacing=1.05)

    # (b) G2 per model: when the cancer was first named, relative to the symbol release
    rng = random.Random(3)
    g2eps = [e for e in ch['episodes'] if e['arm'] == 'g2']
    ax_b.axhline(0, color=T['ink'], lw=1.4, zorder=1)
    ax_b.text(-0.52, -1.4, 'symbols released', fontsize=F_NOTE, color=T['ink2'], ha='left', va='top', style='italic')
    YTOP = 27
    for mi, (name, col) in enumerate(MODELS):
        es = [e for e in g2eps if e['model'] == name]
        for e in es:
            if e['first_named_at'] is None or e['codebook_at'] is None:
                continue
            pre = e['when'] == 'pre_reveal'
            ax_b.plot(mi + rng.uniform(-0.22, 0.22), e['first_named_at'] - e['codebook_at'], 'D' if pre else 'o',
                      ms=MS_B, mfc=T['shape'] if pre else T['sym'], mec=T['ring'], mew=0.9, zorder=4)
        n_never = sum(1 for e in es if e['when'] == 'never')
        n_final = sum(1 for e in es if e['when'] == 'final_only')
        note = ([f'never {n_never}'] if n_never else []) + ([f'final only {n_final}'] if n_final else [])
        if note:
            ax_b.plot(mi - 0.36, YTOP + 3, '^', ms=MS_B + 2, mfc=T['hollow'], mec=T['ink2'], mew=1.4, zorder=4)
            ax_b.text(mi - 0.24, YTOP + 3, '\n'.join(note), fontsize=F_NOTE, color=T['ink'],
                      ha='left', va='center', linespacing=1.0)
    ax_b.set_ylim(-31, YTOP + 10)
    ax_b.set_yticks([-30, -20, -10, 0, 10, 20])
    ax_b.set_ylabel('Cancer first named\n(calls after\nsymbol release)')
    tidy(ax_b)

    off = {'told': -0.27, 'symbols': -0.09, 'shape': 0.09, 'never': 0.27}
    mk = {'told': 's', 'symbols': 'o', 'shape': 'D', 'never': '^'}
    fc = {'told': T['told'], 'symbols': T['sym'], 'shape': T['shape'], 'never': T['hollow']}

    # (c) identity correct by channel within model (Wilson 95%); disclosed = G0
    for mi, (name, _) in enumerate(MODELS):
        for key, _, _ in M.ORDER:
            if key == 'never':
                continue
            k, n = corr_m.get((name, key), [0, 0])
            if n < 3:
                continue
            lo, hi = wilson(k, n)
            FS.ci_bar(ax_d, mi + off[key], None, lo * 100, hi * 100, color=T['ink2'], lw=LW_CI)
            FS.dot(ax_d, mi + off[key], k / n * 100, fc[key], marker=mk[key], ms=MS,
                   mec=T['ink2'] if key == 'told' else T['ring'], mew=1.2)
    ax_d.set_ylim(0, 110)
    ax_d.set_yticks([0, 50, 100])
    ax_d.set_ylabel('Identity\ncorrect (%)')
    tidy(ax_d)

    # (d) subtype recovery (NMI vs published subtypes) by channel within model
    for mi, (name, _) in enumerate(MODELS):
        for key, _, _ in M.ORDER:
            xs = refc.get((name, key), [])
            if len(xs) < 3:
                continue
            m, h = M.ci95(xs)
            FS.ci_bar(ax_e, mi + off[key], None, m - h, m + h, color=T['ink2'], lw=LW_CI)
            FS.dot(ax_e, mi + off[key], m, fc[key], marker=mk[key], ms=MS,
                   mec=T['ink2'] if key in ('told', 'never') else T['ring'], mew=1.4)
    ax_e.set_ylim(0, 0.7)
    ax_e.set_yticks([0, 0.2, 0.4, 0.6])
    ax_e.set_ylabel('Subtype\nrecovery (NMI)')
    tidy(ax_e)

    ax_e.set_xticks(range(len(MODELS)))
    ax_e.set_xticklabels([FS.SHORT[n] for n, _ in MODELS], fontsize=F_LAB)
    for lab, (n, _) in zip(ax_e.get_xticklabels(), MODELS):
        lab.set_color(T['model'][n])
    ax_e.set_xlim(-0.55, 3.55)
    for ax in (ax_b, ax_d):
        ax.tick_params(axis='x', labelbottom=False, length=0)

    leg = ax_leg.legend(handles=[plt.Line2D([], [], marker=mk[k], ls='', ms=MS + 1, mfc=fc[k],
                                      mec=T['ink2'] if k in ('told', 'never') else T['ring'], mew=1.4, label=lab)
                           for k, _, lab in M.ORDER],
                  loc='upper left', fontsize=F_LEG, handletextpad=0.5, labelspacing=0.9, borderpad=0.0,
                  bbox_to_anchor=(-0.05, 0.78), title='Identity channel', title_fontsize=F_LEGT,
                  alignment='left', labelcolor=T['ink'])
    leg.get_title().set_color(T['ink'])

    fig.align_ylabels([ax_b, ax_d, ax_e])

    # panel letters at the top-left of each panel's tight box, as figstyle does, at slide size
    fig.canvas.draw()
    rend, inv = fig.canvas.get_renderer(), fig.transFigure.inverted()
    for ax, L in ((ax_a, 'a'), (ax_b, 'b'), (ax_d, 'c'), (ax_e, 'd')):
        bb = ax.get_tightbbox(rend)
        x, y = inv.transform((bb.x0 - 4, bb.y1 + 4))
        fig.text(x, y, L, fontsize=F_LET, fontweight='bold', color=T['ink'], ha='left', va='bottom')

    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ('pdf', 'png', 'svg'):
        p = os.path.join(OUTDIR, f"{STEM}{'_dark' if dark else ''}.{ext}")
        fig.savefig(p, transparent=True, bbox_inches='tight', pad_inches=0.08, dpi=300)
        print('  wrote', p)
    plt.close(fig)
    print('pooled by arm:', {a: dict(pooled[a]) for a in ARMS})


if __name__ == '__main__':
    main()
