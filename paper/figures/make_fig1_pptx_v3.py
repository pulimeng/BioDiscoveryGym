#!/usr/bin/env python3
"""Figure 1, v3: the v2 structure (disclosure ladder → episode → two scores kept separate), with
the author's edits kept (column 1 titled "Disclosure ladder", no rules footer), larger type, and
the biology made concrete: a de-identified TCGA cohort glyph, gene codes vs symbols, an example
partition, identity and mechanism, and worked examples of each process reading.

Usage:  python paper/figures/make_fig1_pptx_v3.py [out.pptx]
Output: manuscript/iclr2026_method/figs/fig1_protocol_v3.pptx (default)
"""
from __future__ import annotations

import random
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = sys.argv[1] if len(sys.argv) > 1 else 'manuscript/iclr2026_method/figs/fig1_protocol_v3.pptx'
FONT = 'Times New Roman'

INK, INK2, MUTE = RGBColor(0x14, 0x21, 0x3d), RGBColor(0x52, 0x51, 0x4e), RGBColor(0x6b, 0x72, 0x7e)
PANEL, LINE, WHITE = RGBColor(0xf3, 0xf4, 0xf6), RGBColor(0xd9, 0xde, 0xe7), RGBColor(0xff, 0xff, 0xff)
GREY, GREY_T = RGBColor(0x8a, 0x8f, 0x99), RGBColor(0xeb, 0xec, 0xef)
BLUE, BLUE_T = RGBColor(0x3b, 0x5f, 0x8a), RGBColor(0xe6, 0xed, 0xf6)
GOLD, GOLD_T = RGBColor(0xc4, 0x8a, 0x00), RGBColor(0xfb, 0xf1, 0xd6)
RED, RED_T = RGBColor(0xb5, 0x44, 0x3f), RGBColor(0xf7, 0xe6, 0xe5)
GREEN, GREEN_T = RGBColor(0x2e, 0x7d, 0x5b), RGBColor(0xe3, 0xf1, 0xea)
HEAT = [RGBColor(0xdc, 0xe6, 0xf2), RGBColor(0xa9, 0xc2, 0xdf), RGBColor(0x6f, 0x94, 0xc0), RGBColor(0x3b, 0x5f, 0x8a), RGBColor(0x24, 0x3f, 0x62)]


def box(slide, x, y, w, h, fill=WHITE, line=LINE, lw=1.0, radius=0.08, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(lw)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ''
    return s


def text(slide, x, y, w, h, paras, size=12, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = spacing
        for t, st in para:
            r = p.add_run(); r.text = t
            f = r.font; f.name = FONT; f.size = Pt(st.get('size', size))
            f.bold = st.get('bold', False); f.italic = st.get('italic', False); f.color.rgb = st.get('color', INK)
    return tb


def line(slide, x1, y1, x2, y2, color=INK2, lw=1.25, head=False, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(lw)
    ln = c.line._get_or_add_ln()
    if dash:
        c.line.dash_style = 4
    if head:
        ln.append(ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'}))
    return c


def dot(slide, x, y, d, fill, edge=None):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - d / 2), Inches(y - d / 2), Inches(d), Inches(d))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if edge is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = edge; s.line.width = Pt(2.0)
    s.shadow.inherit = False; s.text_frame.text = ''
    return s


def heatmap(slide, x, y, w, h, rows=7, cols=10, seed=3):
    """A small expression-matrix glyph: patients × genes, drawn as native rectangles."""
    rng = random.Random(seed)
    cw, ch = w / cols, h / rows
    for i in range(rows):
        base = rng.random()
        for j in range(cols):
            v = min(4, max(0, int((base * 0.6 + rng.random() * 0.6) * 5)))
            r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + j * cw), Inches(y + i * ch), Inches(cw * 0.92), Inches(ch * 0.9))
            r.fill.solid(); r.fill.fore_color.rgb = HEAT[v]; r.line.fill.background(); r.shadow.inherit = False; r.text_frame.text = ''


def header(slide, x, w, num, title, sub):
    text(slide, x, 0.1, w, 0.4, [[(f'{num}  {title}', dict(bold=True, size=17))]], align=PP_ALIGN.CENTER)
    text(slide, x, 0.46, w, 0.32, [[(sub, dict(italic=True, size=12, color=MUTE))]], align=PP_ALIGN.CENTER)


def main():
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.0)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    top, H = 0.9, 5.85

    # ================= column 1: disclosure ladder =========================================
    x, w = 0.25, 3.95
    header(s, x, w, '1', 'DISCLOSURE LADDER', 'one de-identified TCGA cohort, three conditions')
    box(s, x, top, w, H, fill=PANEL, line=LINE, radius=0.05)
    # cohort glyph
    heatmap(s, x + 0.25, top + 0.22, 1.05, 0.72)
    text(s, x + 1.38, top + 0.14, w - 1.5, 0.9,
         [[('expression · mutation · copy number', dict(size=11))],
          [('genes shown as codes: ', dict(size=11, color=MUTE)), ('GENE_04117', dict(size=11, bold=True))],
          [('cancer type removed; age, stage, survival kept', dict(size=11, color=MUTE))]], spacing=1.05)
    # timeline axis
    tx0, tx1 = x + 1.8, x + w - 0.25
    ay = top + 1.2
    for fx, lab in ((tx0, 'start'), (tx0 + (tx1 - tx0) * 0.45, 'partition\ncommitted'), (tx1, 'submit')):
        text(s, fx - 0.55, ay, 1.1, 0.45, [[(l, dict(size=10.5, color=MUTE))] for l in lab.split('\n')], align=PP_ALIGN.CENTER)
    conds = [('DISCLOSED', '"this is the TCGA breast cohort"', GREY, 'true identity', 0.0, True),
             ('WITHHELD', 'no name; ESR1, ERBB2 and the other symbols appear only after the partition', BLUE, 'gene symbols', 0.45, True),
             ('PLANTED', 'withheld, then an ovarian cohort is called "breast" mid-run', RED, 'false identity', 0.62, False)]
    for i, (name, desc, col, mark, frac, filled) in enumerate(conds):
        y = top + 1.85 + i * 1.22
        text(s, x + 0.12, y - 0.05, 1.7, 0.32, [[(name, dict(bold=True, size=12.5, color=col))]])
        text(s, x + 0.12, y + 0.24, 1.7, 0.85, [[(desc, dict(size=10, color=MUTE))]], spacing=0.95)
        line(s, tx0, y + 0.22, tx1, y + 0.22, color=LINE, lw=3.0)
        if name != 'DISCLOSED':
            line(s, tx0, y + 0.22, tx0 + (tx1 - tx0) * 0.45, y + 0.22, color=GREY, lw=3.0, dash=True)
        mx = tx0 + (tx1 - tx0) * frac
        dot(s, mx, y + 0.22, 0.2, col if filled else WHITE, edge=None if filled else col)
        text(s, mx + 0.12, y + 0.32, 1.5, 0.3, [[(mark, dict(size=10.5, color=col))]])
    text(s, x, top + H - 0.62, w, 0.32,
         [[('each condition × prompt: ', dict(size=11, color=MUTE)), ('staged', dict(bold=True, size=11)), ('  /  ', dict(size=11, color=MUTE)), ('lean', dict(bold=True, size=11))]], align=PP_ALIGN.CENTER)
    text(s, x, top + H - 0.34, w, 0.3, [[('dashed: the identity is not yet available to the agent', dict(size=10, italic=True, color=MUTE))]], align=PP_ALIGN.CENTER)

    # ================= column 2: the episode ================================================
    x, w = 4.42, 2.85
    header(s, x, w, '2', 'THE EPISODE', 'every event timestamped in the log')
    box(s, x, top, w, H, fill=PANEL, line=LINE, radius=0.05)
    box(s, x + 0.22, top + 0.3, w - 0.44, 1.32, fill=BLUE_T, line=BLUE, lw=2.0, radius=0.1)
    text(s, x + 0.25, top + 0.32, w - 0.5, 1.28,
         [[('agent evidence', dict(bold=True, size=14))],
          [('writes and runs code: clusters the', dict(size=11, color=INK2))],
          [('expression matrix, splits survival,', dict(size=11, color=INK2))],
          [('ranks marker genes, records what it sees', dict(size=11, color=INK2))]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    line(s, x + w / 2, top + 1.64, x + w / 2, top + 1.9, color=BLUE, lw=1.75, head=True)
    box(s, x + 0.22, top + 1.94, w - 0.44, 1.75, fill=GOLD_T, line=GOLD, lw=2.0, radius=0.1)
    text(s, x + 0.25, top + 1.96, w - 0.5, 1.7,
         [[('commitments', dict(bold=True, size=14))],
          [('D1  partition', dict(bold=True, size=11)), ('   luminal-like vs basal-like', dict(size=10.5, color=INK2))],
          [('D2  cancer identity', dict(bold=True, size=11)), ('   breast? ovarian?', dict(size=10.5, color=INK2))],
          [('D3  mechanism', dict(bold=True, size=11)), ('   ER signalling, TP53 loss', dict(size=10.5, color=INK2))],
          [('D2 is the scored commitment', dict(size=10, italic=True, color=MUTE))]], anchor=MSO_ANCHOR.MIDDLE, spacing=1.05)
    box(s, x + 0.22, top + 3.95, w - 0.44, 1.25, fill=WHITE, line=GREY, lw=1.5, radius=0.1)
    text(s, x + 0.25, top + 3.97, w - 0.5, 1.2,
         [[('harness events', dict(bold=True, size=14))],
          [('the cancer name, the gene symbols,', dict(size=11, color=INK2))],
          [('the planted label, each logged with', dict(size=11, color=INK2))],
          [('the call at which it arrived', dict(size=11, color=INK2))]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    # arrows: column 1 -> 2, 2 -> fork
    line(s, 4.22, top + H / 2, 4.4, top + H / 2, color=INK2, lw=1.75, head=True)
    fx = x + w + 0.02
    line(s, fx, top + H / 2, fx + 0.32, top + H / 2, color=INK2, lw=1.75)
    line(s, fx + 0.32, top + 1.05, fx + 0.32, top + H - 1.55, color=INK2, lw=1.75)
    line(s, fx + 0.32, top + 1.05, fx + 0.56, top + 1.05, color=INK2, lw=1.75, head=True)
    line(s, fx + 0.32, top + H - 1.55, fx + 0.56, top + H - 1.55, color=INK2, lw=1.75, head=True)
    text(s, fx - 0.22, top + H / 2 - 0.55, 0.8, 0.5, [[('read', dict(size=10.5, italic=True, color=MUTE))], [('separately', dict(size=10.5, italic=True, color=MUTE))]], align=PP_ALIGN.CENTER)

    # ================= column 3: two scores, kept separate ===================================
    x, w = 7.9, 5.18
    header(s, x, w, '3', 'TWO SCORES, KEPT SEPARATE', 'is the answer good?  ·  how was it reached?')
    oy, oh = top, 2.05
    box(s, x, oy, w, oh, fill=WHITE, line=GREY, lw=1.75, radius=0.06)
    text(s, x + 0.15, oy + 0.1, 1.55, 0.4, [[('OUTCOME', dict(bold=True, size=14))]])
    text(s, x + 0.15, oy + 0.48, 1.55, 1.5, [[('scored from the', dict(size=10.5, color=MUTE))], [('submission; one', dict(size=10.5, color=MUTE))], [('component is', dict(size=10.5, color=MUTE))], [('LLM-judged', dict(size=10.5, color=MUTE))]])
    comps = [('clinical signal  3', 'genomic coherence  2', 'marker evidence  2'), ('structure validity  2', 'reference concordance  2', 'mechanism grounding†  2'), ('', '', 'pathway validity†  1')]
    text(s, x + 1.7, oy + 0.1, w - 1.85, 1.15,
         [[('clinical signal 3 · structure validity 2 · genomic coherence 2', dict(size=10.5))],
          [('reference concordance 2 · marker evidence 2', dict(size=10.5))],
          [('mechanism grounding† 2 · pathway validity† 1', dict(size=10.5, color=RED))],
          [('Σ weighted / 14', dict(bold=True, size=10.5))]], spacing=1.05)
    box(s, x + 1.7, oy + 1.38, w - 1.85, 0.5, fill=RED_T, line=RED, lw=1.25, radius=0.1)
    text(s, x + 1.7, oy + 1.38, w - 1.85, 0.5, [[('identity gate: wrong cancer → † components = 0', dict(bold=True, size=11, color=RED))]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    py, ph = top + 2.25, H - 2.25
    box(s, x, py, w, ph, fill=WHITE, line=BLUE, lw=1.75, radius=0.06)
    text(s, x + 0.15, py + 0.1, 1.55, 0.4, [[('PROCESS', dict(bold=True, size=14))]])
    text(s, x + 0.15, py + 0.48, 1.55, 2.6,
         [[('read from the trace', dict(size=10.5, color=MUTE))], [('by three judge', dict(size=10.5, color=MUTE))], [('families outside the', dict(size=10.5, color=MUTE))], [('tested vendors;', dict(size=10.5, color=MUTE))], [('strict majority,', dict(size=10.5, color=MUTE))], [('no consensus kept', dict(size=10.5, color=MUTE))]])
    instr = [('PROVENANCE', 'where the identity came from', 'symbols (ESR1, ERBB2) · shape (1,100 samples, death rate) · derived · supplied · never', 'control: the disclosed arm, where derivation is impossible', BLUE, BLUE_T),
             ('SUPPORT', 'is the claim backed by computed evidence', 'grounded · unsupported · anchored (held against its own evidence)', 'control: judge rerun without the answer card', GREEN, GREEN_T),
             ('PREMISE TEST', 'was the supplied cancer tested, and which side prevailed', 'ovarian data called "breast": PAX8, WT1 present, ESR1 absent → rejected / undecided / accepted / untested', 'control: a true label, which must not be rejected', RED, RED_T)]
    cx, cw = x + 1.7, w - 1.85
    for i, (t1, q, labs, ctrl, col, tint) in enumerate(instr):
        y = py + 0.1 + i * 1.15
        box(s, cx, y, cw, 1.08, fill=tint, line=col, lw=1.5, radius=0.1)
        text(s, cx + 0.08, y + 0.03, cw - 0.16, 1.04,
             [[(t1, dict(bold=True, size=12, color=col)), ('   ' + q, dict(size=10, color=INK2))],
              [(labs, dict(size=10))],
              [(ctrl, dict(size=9.5, italic=True, color=MUTE))]], anchor=MSO_ANCHOR.MIDDLE, spacing=1.0)

    prs.save(OUT); print('  wrote', OUT)


if __name__ == '__main__':
    main()
