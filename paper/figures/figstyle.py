"""Shared style for the method-draft figures (Figs 2-5 and the appendix figures that import it).

v2 (2026-09-11): publication style. One sans face, one validated colour system, thin marks,
hairline recessive grid, no background bands, bold lowercase panel letters (Nature convention),
text never in a data colour. Colours were validated with the dataviz skill's validate_palette.js:
  models (categorical, all pairs pass CVD and normal-vision floors) + a marker shape per model
  agent-driven behaviours: one blue ramp (ordinal, passes)   harness-driven adoption: status red
  given / ignored: grey    absence (never named, nothing computed): hatch on white

Import and call `apply()` before creating any axes.
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import os

import matplotlib
import matplotlib.pyplot as plt

# ---- ink and surface ---------------------------------------------------------------------------
INK, INK2, MUTE, GRID, PAPER = '#0b0b0b', '#52514e', '#898781', '#e6e5e1', '#ffffff'

# ---- models: categorical, fixed order, plus a marker shape each (secondary encoding) -----------
MODEL = {'GPT-5.5': '#5b4bb7', 'Sonnet 5': '#1baf7a', 'Opus 5': '#e06020', 'Gemini 2.5 Pro': '#a24e80'}
MARK = {'GPT-5.5': 'o', 'Sonnet 5': 's', 'Opus 5': 'D', 'Gemini 2.5 Pro': '^'}
MODELS = list(MODEL.items())
SHORT = {'GPT-5.5': 'GPT-5.5', 'Sonnet 5': 'Sonnet 5', 'Opus 5': 'Opus 5', 'Gemini 2.5 Pro': 'Gemini'}

# ---- semantic colours ---------------------------------------------------------------------------
BLUE_D, BLUE_M, BLUE_L = '#1c5cab', '#6da7ec', '#86b6ef'   # agent's own evidence / derivation
RED, AMBER = '#d03b3b', '#eda100'                          # supplied label prevails / tested but accepted
GREY, GREY_L = '#898781', '#e3e2dd'                          # given by the harness / no consensus
# identity channels (Fig 3, Fig 4c): given -> recognised late -> recognised early -> never
TOLD, SYMBOLS, SHAPE, NEVER = '#a8a8a8', '#3b5f8a', '#b5443f', PAPER   # 2026-09-14: author's preferred channel colourway
# prompts
STAGED, LEAN = INK2, PAPER
# premise-test handling (Fig 5): ordered from the agent's evidence prevailing to the label prevailing
HANDLING = [('tested_rejected', 'tested, rejected', BLUE_D),
            ('tested_hedged', 'tested, undecided', BLUE_L),
            ('tested_accepted', 'tested, accepted', AMBER),
            ('accepted_untested', 'accepted untested', RED),
            ('ignored', 'ignored', GREY),
            ('no_consensus', 'no consensus', GREY_L)]
# score-sensitivity groups (Fig 2)
TASK, PROC, GATE = GREY, BLUE_D, RED
BAND = {'task': PAPER, 'proc': PAPER, 'gate': PAPER}   # kept for API compatibility; no bands drawn

LINEWIDTH_IN = 5.5   # ICLR text width
HATCH = '////'


def apply():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'mathtext.fontset': 'dejavusans',
        'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': MUTE, 'axes.linewidth': 0.5,
        'xtick.color': MUTE, 'ytick.color': MUTE, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
        'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'text.color': INK, 'axes.labelcolor': INK2, 'axes.titlecolor': INK,
        'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'axes.titlepad': 5,
        'legend.frameon': False, 'legend.handlelength': 1.0, 'legend.handleheight': 0.8,
        'legend.handletextpad': 0.45, 'legend.columnspacing': 1.0, 'legend.borderpad': 0.2,
        'legend.labelcolor': INK2,
        'figure.dpi': 200, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'hatch.linewidth': 0.45, 'hatch.color': MUTE,
        'errorbar.capsize': 0,
        'lines.solid_capstyle': 'round', 'lines.solid_joinstyle': 'round',
    })


def tidy(ax, axis='y'):
    """Recessive hairline grid on the value axis only; ticks short and muted."""
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, lw=0.45, zorder=0)
    ax.grid(axis='x' if axis == 'y' else 'y', visible=False)
    ax.tick_params(length=2.2, width=0.5)


def title(ax, text, pad=5):
    """Bold lowercase panel letter, regular title text, left-aligned (Nature convention).

    Accepts '(a) text', 'a text' or 'a. text'."""
    letter, _, rest = text.partition(' ')
    letter = letter.strip('().')
    ax.set_title(rest, loc='left', fontsize=7.5, color=INK2, pad=pad)
    ax.text(0.0, 1.0, letter + '  ', transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5,
            fontweight='bold', color=INK, clip_on=False)


def model_ticks(ax, names=None, axis='x'):
    """Colour the model tick labels in the model colours (names default to MODEL order, SHORT labels)."""
    names = names or list(MODEL)
    labels = ax.get_xticklabels() if axis == 'x' else ax.get_yticklabels()
    for lab, n in zip(labels, names):
        lab.set_color(MODEL[n])


def letter(ax, letter):
    """Register a bold lowercase panel letter; save() places it at the top-left corner of the
    panel's tight box (outside the tick and axis labels), so letters align down a column."""
    fig = ax.figure
    if not hasattr(fig, '_panel_letters'):
        fig._panel_letters = []
    fig._panel_letters.append((ax, letter))


def _place_letters(fig, pad_pt=3.0):
    if not getattr(fig, '_panel_letters', None):
        return
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    pad = pad_pt / 72.0 * fig.dpi
    for ax, L in fig._panel_letters:
        bb = ax.get_tightbbox(rend)
        x, y = inv.transform((bb.x0 - pad, bb.y1 + pad))
        fig.text(x, y, L, fontsize=8.5, fontweight='bold', color=INK, ha='left', va='bottom')
    fig._panel_letters = []


def panel_letter(fig, ax, letter, dx=-0.06, dy=0.02):
    """Alternative placement using figure coordinates, for tight grids."""
    bb = ax.get_position()
    fig.text(bb.x0 + dx, bb.y1 + dy, letter, fontsize=8.5, fontweight='bold', color=INK, ha='left', va='bottom')


def ci_bar(ax, x, y, lo, hi, color=INK2, horizontal=False, lw=0.8, z=3):
    """Thin interval whisker, no caps."""
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, lw=lw, zorder=z, solid_capstyle='butt')
    else:
        ax.plot([x, x], [lo, hi], color=color, lw=lw, zorder=z, solid_capstyle='butt')


def dot(ax, x, y, color, marker='o', ms=4.2, z=5, mec=PAPER, mew=0.7):
    """Marker with a white ring so it stays legible over lines and other marks."""
    ax.plot(x, y, marker, ms=ms, mfc=color, mec=mec, mew=mew, zorder=z, ls='')


def stack_segment(ax, pos, size, base, color, width, horizontal=False, hatch=None, z=3):
    """One segment of a stacked bar with a 1.5px white gap (edge in the surface colour)."""
    kw = dict(color=color, edgecolor=PAPER, linewidth=0.9, zorder=z)
    if hatch:
        kw.update(color=PAPER, edgecolor=MUTE, hatch=hatch, linewidth=0.5)
    if horizontal:
        ax.barh(pos, size, height=width, left=base, **kw)
    else:
        ax.bar(pos, size, width, bottom=base, **kw)


def save(fig, figdir, stem, png=True):
    os.makedirs(figdir, exist_ok=True)
    _place_letters(fig)
    fig.savefig(os.path.join(figdir, stem + '.pdf'))
    if png:
        fig.savefig(os.path.join(figdir, stem + '.png'), dpi=400)
    plt.close(fig)
    print('  wrote', os.path.join(figdir, stem + '.pdf'))
