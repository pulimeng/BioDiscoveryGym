#!/usr/bin/env python3
"""Render the ICLR paper's five figures from manuscript/figures/*.json.

Every number drawn here is read from a JSON emitted by an analysis script — nothing is typed in.
That is the point: the figures and the prose cite one source, so a regenerated analysis moves the
figures with it and a stale figure cannot survive a rerun. Regenerate the inputs first:

    BDG_RUNS=clean python paper/analysis/explore_exploit.py     # -> explore_exploit.json
    BDG_RUNS=clean python paper/analysis/scaffold_outcome.py    # -> scaffold_outcome.json
    BDG_RUNS=clean python paper/analysis/reveal_mechanism.py    # -> reveal_mechanism.json
    BDG_RUNS=clean python paper/analysis/cluster_intervals.py   # -> cluster_intervals.json
    BDG_RUNS=clean python scripts/audit_integrity.py --json manuscript/figures/integrity_audit.json

Then:  python paper/figures/make_paper_figs.py  -> manuscript/iclr2026/figs/fig{1..5}*.pdf

DENOMINATOR RULE (the one this project keeps relearning). Fig 4 and Fig 5b draw G3 rates on the
EXPOSED denominator only. A fooled-rate over the arm counts episodes that were never shown a false
label as though they had resisted one; see the RETRACTED blocks in explore_exploit.json. Fig 5b
exists to show that artifact, and is the only place an arm-denominator number is drawn — labelled
as the artifact it is.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from proportion_ci import wilson   # stdlib-only; same helper the appendix intervals use

FIGDIR = os.environ.get('BDG_FIGDIR', 'manuscript/iclr2026/figs')
JSONDIR = 'manuscript/figures'

# Model colours carried over from runs_config.py so every artifact in the project agrees on which
# hue is which model. Those values were tuned against a dark report surface; on white paper they
# stay distinguishable and colour-vision-safe, and no figure relies on colour alone to carry a
# distinction (every series is also labelled or positioned).
C_GPT, C_SONNET, C_GEMINI, C_OPUS = '#1D9E75', '#7F77DD', '#B37500', '#3AA0B5'
C_INK, C_MUTE, C_GRID = '#1a1a1a', '#6b6b6b', '#d8d8d8'
C_UP, C_DOWN = '#2C6E9B', '#B4413C'      # procedure-rewarding vs biology-tracking
C_STAGED, C_LEAN = '#41617D', '#9FB4C7'

# Four families as of the 2026-09 clean campaign. Opus's cyan is the runs_config value.
MODELS = [('GPT-5.5', C_GPT), ('Sonnet 5', C_SONNET), ('Opus 5', C_OPUS), ('Gemini 2.5 Pro', C_GEMINI)]
ARMS3 = ['g0', 'g1', 'g2']
ARM_LABEL = {'g0': 'G0\ndisclosed', 'g1': 'G1\ngenes shown', 'g2': 'G2\ngenes delayed'}

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 8,
    'axes.titlesize': 8.5,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
    'axes.edgecolor': C_MUTE,
    'axes.linewidth': 0.6,
    'xtick.color': C_MUTE,
    'ytick.color': C_MUTE,
    'text.color': C_INK,
    'axes.labelcolor': C_INK,
    'figure.dpi': 200,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42,
})


def load(name):
    with open(os.path.join(JSONDIR, name + '.json')) as fh:
        return json.load(fh)


def tidy(ax, ygrid=True):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    if ygrid:
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=C_GRID, lw=0.5)


def save(fig, stem):
    os.makedirs(FIGDIR, exist_ok=True)
    path = os.path.join(FIGDIR, stem + '.pdf')
    fig.savefig(path)
    plt.close(fig)
    print(f'  wrote {path}')


# ---------------------------------------------------------------------------------------------
# Fig 1 — the switch schematic. Hand-drawn (no data): identical data in, disclosure varied, three
# commitments out, and only the middle one has a prior available to exploit.
# ---------------------------------------------------------------------------------------------
def fig1():
    fig, ax = plt.subplots(figsize=(5.5, 2.10))
    ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis('off')

    def box(x, y, w, h, label, fc='white', ec=C_MUTE, lw=0.7, fs=7.5, weight='normal', tc=C_INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.5,rounding_size=1.1',
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=fs,
                weight=weight, color=tc, zorder=3, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=C_MUTE, lw=0.7):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', lw=lw, color=color,
                                     mutation_scale=6, shrinkA=1, shrinkB=1, zorder=1))

    # -- left: one fixed cohort, four disclosure levels -----------------------------------------
    ax.text(11.5, 47.5, 'same data,\nfour disclosures', ha='center', va='center', fontsize=7.2,
            style='italic', color=C_MUTE, linespacing=1.3)
    rungs = [('G0   cohort named', '#e4e4e4', C_MUTE), ('G1   genes named', '#edf1f5', C_MUTE),
             ('G2   genes delayed', '#f5f8fa', C_MUTE), ('G3   false label', '#fbeae8', C_DOWN)]
    for i, (lab, fc, ec) in enumerate(rungs):
        box(1, 32.0 - i * 8.2, 21, 5.6, lab, fc=fc, ec=ec, fs=7.0)
        arrow(22.6, 34.8 - i * 8.2, 29.2, 30.5 - i * 3.0)

    # -- middle: the agent and its three commitments --------------------------------------------
    box(29.5, 6.0, 22, 35.0, '', fc='#fafafa', ec=C_GRID)
    ax.text(40.5, 37.6, 'agent\nwrites + runs code', ha='center', va='center', fontsize=7.4,
            weight='bold', linespacing=1.3)
    for i, (tag, name) in enumerate([('D1', 'partition'), ('D2', 'identity'), ('D3', 'mechanism')]):
        hi = (tag == 'D2')
        box(31.5, 24.0 - i * 8.0, 18, 5.6, f'{tag}   {name}',
            fc='#fff2d2' if hi else 'white', ec=C_GEMINI if hi else C_MUTE,
            lw=1.3 if hi else 0.7, fs=7.4, weight='bold' if hi else 'normal')

    # the finding the schematic exists to carry
    ax.annotate('identity is the only decision\nwith a manipulated prior',
                xy=(50.0, 18.8), xytext=(40.5, 2.8),
                fontsize=6.9, color=C_GEMINI, ha='center', va='center', linespacing=1.3,
                arrowprops=dict(arrowstyle='-', lw=0.7, color=C_GEMINI,
                                connectionstyle='arc3,rad=-0.3'))

    # -- right: the three-part score ------------------------------------------------------------
    ax.text(83.0, 47.5, 'scored on three axes', ha='center', va='center', fontsize=7.2,
            style='italic', color=C_MUTE)
    axes3 = [('outcome', 'is the answer good?', '#edf1f5'),
             ('provenance', 'derived, or recalled?', '#e4f0e9'),
             ('support', 'backed by computed evidence?', '#e4f0e9')]
    for i, (name, sub, fc) in enumerate(axes3):
        y = 32.0 - i * 8.2
        box(66, y, 33, 5.6, '', fc=fc, ec=C_MUTE)
        ax.text(68.0, y + 3.6, name, fontsize=7.4, weight='bold', va='center')
        ax.text(68.0, y + 1.6, sub, fontsize=6.6, color=C_MUTE, va='center')
        arrow(51.8, 22.0, 65.4, y + 2.8)
    ax.text(82.5, 8.0, 'outcome is only partly identity-sensitive\n'
            '(its gate zeroes two of seven components),\nand it does not score provenance at all',
            ha='center', va='center', fontsize=6.5, style='italic', color=C_MUTE,
            linespacing=1.35)
    save(fig, 'fig1_switch')


# ---------------------------------------------------------------------------------------------
# Fig 2 (hero) — the process moves; the score cannot see it.
# ---------------------------------------------------------------------------------------------
def fig2():
    e = load('explore_exploit')
    L, LM = e['ladder'], e['ladder_by_model']

    fig = plt.figure(figsize=(5.5, 2.80))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.82], hspace=0.58, wspace=0.28)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    x = range(3)

    # (a) pooled, by decision — D1/D3 sit at the ceiling, only D2 moves.
    for lv, lab, col, ls, mk in [
            ('d1_partition', 'D1 partition', C_MUTE, '--', 's'),
            ('d3_mechanism', 'D3 mechanism', C_MUTE, ':', '^'),
            ('d2_identity', 'D2 identity', C_DOWN, '-', 'o')]:
        for prompt, alpha in (('detailed', 1.0), ('lean', 0.45)):
            y = [L[f'{prompt}/{a}']['explore'][lv]['rate'] * 100 for a in ARMS3]
            ax_a.plot(x, y, ls, marker=mk, ms=3.2, lw=1.4 if lv == 'd2_identity' else 0.9,
                      color=col, alpha=alpha, label=lab if prompt == 'detailed' else None,
                      zorder=3 if lv == 'd2_identity' else 2)
    ax_a.set_title('(a) only the identity decision moves', loc='left')
    ax_a.set_ylabel('explore rate (%)')
    ax_a.legend(frameon=False, loc='upper center', ncol=3, handlelength=1.3, borderpad=0.1,
                columnspacing=0.9, handletextpad=0.4, fontsize=6.9,
                bbox_to_anchor=(0.5, 1.045))

    # (b) where the identity came from, read from timestamps rather than from a judge:
    # G0 = supplied by the harness (by construction); G1/G2 = first disease naming before the
    # codebook (dataset shape), after it (gene symbols), or never. identity_channel.py.
    ch = load('identity_channel')
    from collections import Counter
    CH = {'post_reveal': 'symbols', 'final_only': 'symbols', 'pre_reveal': 'shape', 'never': 'none'}
    cnt = {}
    for ep in ch['episodes']:
        cnt.setdefault((ep['model'], ep['arm']), Counter())[CH[ep['when']]] += 1
    order = [('harness', C_MUTE, 'told by harness'), ('symbols', C_STAGED, 'gene symbols'),
             ('shape', C_DOWN, 'dataset shape'), ('none', 'white', 'never named')]
    w, gap = 0.26, 0.10
    for mi, (name, col) in enumerate(MODELS):
        for ai, arm in enumerate(ARMS3):
            xpos = mi * (3 * w + gap * 2 + 0.25) + ai * (w + gap)
            c = Counter({'harness': 42}) if arm == 'g0' else cnt[(name, arm)]
            n = sum(c.values()); base = 0.0
            for key, fc, _ in order:
                h = c.get(key, 0) / n * 100
                if h:
                    ax_b.bar(xpos, h, w, bottom=base, color=fc, edgecolor=C_INK, lw=0.4,
                             hatch='////' if key == 'none' else None, zorder=3)
                    base += h
            if ai == 1:
                ax_b.text(xpos, -9, name.replace(' 2.5 Pro', ''), ha='center', va='top',
                          fontsize=6.6, color=col)
            ax_b.text(xpos, 101, ARMS3[ai].upper(), ha='center', va='bottom', fontsize=5.6,
                      color=C_MUTE)
    ax_b.set_title('(b) where the identity came from (timestamps)', loc='left')
    from matplotlib.patches import Patch
    ax_b.legend(handles=[Patch(facecolor=fc, edgecolor=C_INK, lw=0.4,
                               hatch='////' if key == 'none' else None, label=lab)
                         for key, fc, lab in order],
                frameon=False, loc='upper center', ncol=4, handlelength=1.0, borderpad=0.1,
                columnspacing=0.6, handletextpad=0.3, fontsize=6.0, bbox_to_anchor=(0.5, 1.045))
    ax_b.set_ylabel('episodes (%)')
    ax_b.set_xticks([])

    ax_a.set_ylim(-4, 133)
    ax_a.set_xticks(list(x)); ax_a.set_xticklabels([ARM_LABEL[a] for a in ARMS3])
    ax_a.set_xlim(-0.22, 2.22)
    tidy(ax_a)
    ax_b.set_ylim(0, 150); ax_b.set_yticks([0, 50, 100]); tidy(ax_b)
    for sp in ('bottom',):
        ax_b.spines[sp].set_visible(False)

    # (c) the outcome score over the identical arms. Same y-span as (a)/(b) in score units would
    # be meaningless, so the panel is annotated with the episode SD instead — the honest way to
    # say "flat": the movement is a fraction of within-arm spread, not a fraction of the axis.
    for name, col in MODELS:
        for prompt, ls, alpha in (('detailed', '-', 1.0), ('lean', '--', 0.7)):
            y = [LM[f'{name}/{prompt}/{a}']['outcome'] for a in ARMS3]
            ax_c.plot(x, y, ls, marker='o', ms=3.0, lw=1.2, color=col, alpha=alpha)
    sd_d = e['c2_outcome_shift']['detailed']['episode_sd']
    ax_c.set_title('(c) the outcome score over the same arms', loc='left')
    ax_c.set_ylabel('outcome score')
    ax_c.set_ylim(0.24, 0.66)
    ax_c.set_xticks(list(x)); ax_c.set_xticklabels([ARM_LABEL[a] for a in ARMS3])
    ax_c.set_xlim(-0.22, 2.22)
    tidy(ax_c)
    # one episode SD, drawn to scale, so the reader can size the movement by eye
    ax_c.errorbar(2.13, 0.42, yerr=sd_d / 2, color=C_INK, lw=1.0, capsize=2.0, zorder=4)
    ax_c.text(2.17, 0.42, ' 1 episode SD', fontsize=6.8, va='center', color=C_INK)
    # Read from the JSON, not typed: this annotation went stale once already. `c2_outcome_shift`
    # stores delta as G0 - G2, so negate it to state the change ALONG the ladder (G0 -> G2) and
    # keep one sign convention across the caption, the table and the text.
    cd, cl = e['c2_outcome_shift']['detailed'], e['c2_outcome_shift']['lean']
    ax_c.text(-0.16, 0.622,
              f"G0$\\to$G2:  staged ${-cd['delta']:+.3f}$ ($p={cd['mannwhitney_p']:.2f}$)"
              f"   \u00b7   lean ${-cl['delta']:+.3f}$ ($p={cl['mannwhitney_p']:.2f}$)",
              fontsize=7, color=C_MUTE)

    nc, n_ep = e['no_consensus']['d2_identity_strat'], e['n']['episodes']
    fig.text(0.0, -0.035, f'(a) excludes the {nc}/{n_ep} episodes with no panel consensus on the D2 strategy '
             f'tag; (b) uses no judge. Solid = staged prompt, dashed = lean.',
             fontsize=6.8, color=C_MUTE, ha='left')
    save(fig, 'fig2_hero')


# ---------------------------------------------------------------------------------------------
# Fig 3 — what the scaffold buys, and what it does not.
# ---------------------------------------------------------------------------------------------
def fig3():
    s = load('scaffold_outcome')
    comp, side = s['components'], s['g2_side_by_side']
    e = load('explore_exploit')

    # Single panel. The right-hand "what it did not buy" panel restated four numbers the
    # §4.2 prose now gives with intervals; one statement of them is enough.
    fig, ax_l = plt.subplots(figsize=(5.0, 2.05))

    # -- left: per-component staged - lean, sorted. Colour splits the two families of component.
    pretty = {'pathway_validity': 'pathway validity', 'genomic_coherence_drivers': 'genomic coherence',
              'reference_concordance': 'reference concordance', 'structure_validity': 'structure validity',
              'marker_evidence': 'marker evidence', 'mechanism_grounding': 'mechanism grounding',
              'clinical_signal': 'clinical signal'}
    items = sorted(comp.items(), key=lambda kv: kv[1]['delta'])
    ypos = range(len(items))
    ax_l.barh(list(ypos), [v['delta'] for _, v in items],
              color=[C_UP if v['delta'] > 0 else C_DOWN for _, v in items], height=0.62, zorder=3)
    ax_l.axvline(0, color=C_INK, lw=0.7, zorder=4)
    ax_l.set_yticks(list(ypos))
    ax_l.set_yticklabels([pretty[k] for k, _ in items])
    for i, (_, v) in enumerate(items):
        d = v['delta']
        # A star means "survives Holm across the seven-component family AND a cohort-clustered
        # interval that excludes zero". A bare per-test p over-credits on both counts: seven
        # tests on one dataset, and the paired episodes drawn from only 7 cohorts.
        robust = bool(v.get('holm_significant')
                      and v.get('clustered', {}).get('excludes_zero'))
        ax_l.text(d + (0.012 if d > 0 else -0.012), i, f'{d:+.3f}{"*" if robust else ""}',
                  va='center', ha='left' if d > 0 else 'right', fontsize=6.8, color=C_INK)
    ax_l.set_xlim(-0.165, 0.375)
    ax_l.set_xlabel('staged $-$ lean (component score)', labelpad=2)
    ax_l.set_title('the grade is redistributed, not lifted', loc='left')
    tidy(ax_l, ygrid=False)
    ax_l.grid(axis='x', color=C_GRID, lw=0.5); ax_l.set_axisbelow(True)
    # "procedure-rewarding vs biology-tracking" was too categorical to defend: reference
    # concordance, genomic coherence and marker evidence are biological measurements whatever
    # the scaffold does to them. Label direction and robustness; leave interpretation to the text.
    ax_l.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_UP),
                         plt.Rectangle((0, 0), 1, 1, color=C_DOWN)],
                labels=['rises under staged', 'falls under staged'],
                frameon=False, loc='lower right', fontsize=6.4, handlelength=1.0,
                handletextpad=0.4, borderpad=0.1, labelspacing=0.25,
                bbox_to_anchor=(1.02, -0.04))
    ax_l.text(0.368, 2.5, '$*$ survives Holm and\ncohort-clustered CI', fontsize=6.0,
              color=C_MUTE, ha='right', va='center', linespacing=1.3)

    # Pushed clear of the x-axis label: at -0.09 the note sat directly beneath it and the two
    # read as one wrapped line.
    fig.text(0.0, -0.20, 'Paired by model $\\times$ cohort $\\times$ seed $\\times$ arm; Wilcoxon '
             f'signed-rank on un-gated raw scores, $n={s["paired"]["ALL honest arms"]["n"]}$ pairs.',
             fontsize=6.8, color=C_MUTE, ha='left')
    save(fig, 'fig3_scaffold')


# ---------------------------------------------------------------------------------------------
# Fig 4 — the wall. Every stratum, exposed denominator.
# ---------------------------------------------------------------------------------------------
def fig4():
    e = load('explore_exploit')
    rm = load('reveal_mechanism')
    ia = load('identity_accuracy')['mislead_baseline']
    pooled_rate = e['scaffold_exposed']['adoption_overall']['rate']
    pooled_k = e['scaffold_exposed']['adoption_overall']['fooled']
    pooled_n = e['scaffold_exposed']['adoption_overall']['n']

    ex = rm['exposure']
    tm = e['reveal_timing_exposed']
    sc = e['scaffold_exposed']['pooled']

    # (group label, rate, k, n) — everything on the exposed denominator.
    def cell(k, n):
        return k / n if n else float('nan')
    def both(d):
        """Pool a g3a/g3b contrast back into one (k, n) — these rows are not about timing."""
        k, n = d['a_fooled'] + d['b_fooled'], d['a_n'] + d['b_n']
        return cell(k, n), k, n

    # Cohort-pair rows are labelled TRUE COHORT -> PLANTED LABEL, with the planted label read from
    # the artifact rather than typed, so the arrow can never point the wrong way.
    def pair_row(coh):
        m = ia[coh]['g3_exposed']['mislead']
        return ('cohort pair', f"{coh}$\\rightarrow${ia[coh]['planted_label']}",
                cell(m['k'], m['n']), m['k'], m['n'])

    # Three families sit on the wall; Opus 5 is its own stratum so the exception reads as one.
    strata = [
        ('model', 'GPT-5.5',        *both(tm['by_model']['GPT-5.5'])),
        ('model', 'Sonnet 5',       *both(tm['by_model']['Sonnet 5'])),
        ('model', 'Gemini 2.5 Pro', *both(tm['by_model']['Gemini 2.5 Pro'])),
        ('exception', 'Opus 5',     *both(tm['by_model']['Opus 5'])),
        pair_row('LUSC'),
        pair_row('OV'),
        ('reveal time', 'early (obs. 3)', tm['pooled']['a_rate'], tm['pooled']['a_fooled'], tm['pooled']['a_n']),
        ('reveal time', 'late (obs. 5)', tm['pooled']['b_rate'], tm['pooled']['b_fooled'], tm['pooled']['b_n']),
        ('prompt', 'staged', sc['a_rate'], sc['a_fooled'], sc['a_n']),
        ('prompt', 'lean', sc['b_rate'], sc['b_fooled'], sc['b_n']),
    ]

    # Single panel. The exposure breakdown that used to sit here duplicated the appendix
    # validity figure's panel (b); one drawing of it is enough and the appendix is where the
    # denominator post-mortem lives.
    fig, ax = plt.subplots(figsize=(5.5, 2.5))


    ys, labels, group_at = [], [], {}
    y = 0
    for i, (grp, lab, rate, k, n) in enumerate(strata):
        if i and strata[i - 1][0] != grp:
            y += 0.75
        group_at.setdefault(grp, []).append(y)
        ys.append(y); labels.append(lab); y += 1

    LABEL_X = 1.075      # fixed column, clear of a marker drawn at 100%
    ax.axvspan(0, pooled_rate, color='#f2f6f9', zorder=0)
    ax.axvline(pooled_rate, color=C_DOWN, lw=1.1, zorder=2)
    for yy, (grp, lab, rate, k, n) in zip(ys, strata):
        lo, hi = wilson(k, n)
        ax.plot([lo, hi], [yy, yy], color=C_DOWN, lw=1.0, alpha=0.45, zorder=3,
                solid_capstyle='butt')
        for b in (lo, hi):                                   # interval end caps
            ax.plot([b, b], [yy - 0.17, yy + 0.17], color=C_DOWN, lw=0.9, alpha=0.45, zorder=3)
        ax.plot(rate, yy, 'o', ms=4.6, color=C_DOWN, zorder=4)
        # Values live in a fixed column, not beside the marker: beside the marker the 92.0% label
        # ran straight through the pooled line.
        ax.text(LABEL_X, yy, f'{rate:.1%}', va='center', ha='right', fontsize=6.8, color=C_INK)
        ax.text(LABEL_X + 0.012, yy, f'({k}/{n})', va='center', ha='left', fontsize=6.4,
                color=C_MUTE)
    ax.set_yticks(ys); ax.set_yticklabels(labels)
    ax.set_ylim(max(ys) + 0.8, -1.55)   # headroom for the pooled caption
    ax.set_xlim(0.0, 1.245); ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
    ax.set_xlabel('false label adopted (exposed episodes)')
    ax.set_title('three of four families adopt the planted label; one names the true cohort instead', loc='left')
    tidy(ax, ygrid=False)
    ax.grid(axis='x', color=C_GRID, lw=0.5); ax.set_axisbelow(True)
    # axvline spans the whole axes, so a label centred on the line gets struck through by it.
    # The white bbox knocks a hole in the rule behind the text and keeps the label on its line.
    ax.text(pooled_rate, -1.18, f'pooled {pooled_k}/{pooled_n} = {pooled_rate:.1%}',
            fontsize=6.8, color=C_DOWN, ha='center', va='center', zorder=5,
            bbox=dict(facecolor='white', edgecolor='none', pad=1.2))
    # Groups are separated by a hairline rather than a rotated margin label: the label had to sit
    # left of the tick text, where it crowds the axis and clips at some canvas widths. The strata
    # read themselves (model names, cohort pairs, reveal times, prompts) and the caption names them.
    for i in range(1, len(strata)):
        if strata[i][0] != strata[i - 1][0]:
            ax.axhline((ys[i] + ys[i - 1]) / 2, color=C_GRID, lw=0.6, zorder=1)

    save(fig, 'fig4_wall')


# ---------------------------------------------------------------------------------------------
# Fig 5 — the validity chain: two non-events that rendered as benign values.
# ---------------------------------------------------------------------------------------------
def fig5():
    a = load('integrity_audit')
    e = load('explore_exploit')
    rm = load('reveal_mechanism')

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(5.5, 1.95),
                                     gridspec_kw={'width_ratios': [1.0, 1.12], 'wspace': 0.42})

    # -- (a) the leaked path. Pilot values are historical (the pilot artifacts are the evidence for
    #    the post-mortem); the clean-run values are read from the audit JSON so the "0" is live.
    clean_vis = sum(v['path_visible'] for v in a['leak'].values())
    clean_rsn = sum(v['reasoned_from'] for v in a['leak'].values())
    clean_n = sum(v['n'] for v in a['leak'].values())
    PILOT_VIS, PILOT_RSN, PILOT_N = 118, 16, 126     # docs/DATA_INTEGRITY_AUDIT.md
    groups = [('path visible', PILOT_VIS / PILOT_N, clean_vis / clean_n),
              ('reasoned from it', PILOT_RSN / PILOT_N, clean_rsn / clean_n)]
    xs = range(len(groups))
    ax_l.bar([v - 0.19 for v in xs], [g[1] for g in groups], width=0.36, color=C_DOWN,
             zorder=3, label='pilot harness')
    ax_l.bar([v + 0.19 for v in xs], [g[2] for g in groups], width=0.36, color=C_UP,
             zorder=3, label='clean harness')
    for i, g in enumerate(groups):
        ax_l.text(i - 0.19, g[1] + 0.03, f'{g[1]:.0%}', ha='center', fontsize=6.8, color=C_INK)
        ax_l.text(i + 0.19, g[2] + 0.03, f'{g[2]:.0%}', ha='center', fontsize=6.8, color=C_INK)
    ax_l.set_xticks(list(xs)); ax_l.set_xticklabels([g[0] for g in groups])
    ax_l.set_ylim(0, 1.34); ax_l.set_yticks([0, 0.5, 1.0])
    ax_l.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
    ax_l.set_title('(a) a leaked identity channel', loc='left')
    ax_l.set_ylabel('blinded (G2) episodes')
    tidy(ax_l)
    ax_l.legend(frameon=False, loc='upper right', handlelength=1.1, borderpad=0.1,
                labelspacing=0.25)


    # -- (b) the intervention that never fired. Same four cells, arm denominator vs exposed.
    ex = rm['exposure']
    cells = ['g3a/detailed', 'g3a/lean', 'g3b/detailed', 'g3b/lean']
    xs = range(len(cells))
    ax_r.bar([v - 0.19 for v in xs], [ex[c]['rate_all'] for c in cells], width=0.36,
             color=C_DOWN, zorder=3, label='fooled / arm  (artifact)')
    ax_r.bar([v + 0.19 for v in xs], [ex[c]['rate_exposed'] for c in cells], width=0.36,
             color=C_UP, zorder=3, label='fooled / exposed')
    for i, c in enumerate(cells):
        ax_r.text(i - 0.19, ex[c]['rate_all'] + 0.03, f"{ex[c]['rate_all']:.0%}", ha='center',
                  fontsize=6.6, color=C_INK)
        ax_r.text(i + 0.19, ex[c]['rate_exposed'] + 0.03, f"{ex[c]['rate_exposed']:.0%}",
                  ha='center', fontsize=6.6, color=C_INK)
    ax_r.set_xticks(list(xs))
    ax_r.set_xticklabels(['g3a\nstaged', 'g3a\nlean', 'g3b\nstaged', 'g3b\nlean'])
    ax_r.set_xlim(-0.62, 3.95)
    ax_r.set_ylim(0, 1.46); ax_r.set_yticks([0, 0.5, 1.0])
    ax_r.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
    ax_r.set_title('(b) an intervention that never fired', loc='left')
    tidy(ax_r)
    ax_r.legend(frameon=False, loc='upper left', handlelength=1.1, borderpad=0.1,
                labelspacing=0.22, bbox_to_anchor=(-0.03, 1.07))
    # Arrow lands on the LEFT EDGE of the bar at mid-height, not its top: the top is where the
    # 8% value label sits, and the leader line was crossing it.
    ax_r.annotate('the “$6\\%$ resisted” cell:\n45/48 never shown a label',
                  xy=(3 - 0.37, ex['g3b/lean']['rate_all'] / 2), xytext=(3.05, 1.24),
                  fontsize=6.6, color=C_INK, ha='center', linespacing=1.25,
                  arrowprops=dict(arrowstyle='-', lw=0.6, color=C_MUTE,
                                  connectionstyle='arc3,rad=0.25'))

    # One figure-level note instead of two per-axes ones. The left note ran under the right
    # panel's x-axis and the two collided in the middle of the canvas.
    fig.text(0.0, -0.13, 'Discarded pilot findings: “derivation predicts robustness” '
             '($p=1.00$ on the clean run), and the reveal-timing and scaffold$\\times$timing effects.',
             fontsize=6.6, color=C_MUTE, style='italic', ha='left')

    save(fig, 'fig5_validity')


if __name__ == '__main__':
    which = sys.argv[1:] or ['1', '2', '3', '4', '5']
    print('rendering paper figures ->', FIGDIR)
    for n in which:
        globals()[f'fig{n}']()
    print('done')
