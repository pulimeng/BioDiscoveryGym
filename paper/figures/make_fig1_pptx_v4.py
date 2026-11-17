#!/usr/bin/env python3
"""Figure 1, v4 (lean): the v2 structure (disclosure ladder → episode → two scores kept separate), with
the author's edits kept (column 1 titled "Disclosure ladder", no rules footer), larger type, and
the biology made concrete: a de-identified TCGA cohort glyph, gene codes vs symbols, an example
partition, identity and mechanism, and worked examples of each process reading.

Usage:  python paper/figures/make_fig1_pptx_v3.py [out.pptx]
Output: manuscript/iclr2026_method/figs/fig1_protocol_v4.pptx (default)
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

OUT = sys.argv[1] if len(sys.argv) > 1 else 'manuscript/iclr2026_method/figs/fig1_protocol_v4.pptx'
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
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(6.6)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    top, H = 0.9, 5.4

    # ================= column 1: disclosure ladder =========================================
    x, w = 0.25, 3.95
    header(s, x, w, '1', 'DISCLOSURE LADDER', 'one de-identified TCGA cohort')
    box(s, x, top, w, H, fill=PANEL, line=LINE, radius=0.05)
    heatmap(s, x + 0.3, top + 0.25, 1.1, 0.75)
    text(s, x + 1.5, top + 0.2, w - 1.6, 0.9,
         [[('expression · mutation · copy number', dict(size=12))],
          [('genes as codes  ', dict(size=12, color=MUTE)), ('GENE_04117', dict(size=12, bold=True))],
          [('cancer name removed', dict(size=12, color=MUTE))]], spacing=1.1)
    tx0, tx1 = x + 1.75, x + w - 0.3
    ay = top + 1.3
    for fx, lab in ((tx0, 'start'), (tx0 + (tx1 - tx0) * 0.45, 'partition'), (tx1, 'submit')):
        text(s, fx - 0.55, ay, 1.1, 0.3, [[(lab, dict(size=11, color=MUTE))]], align=PP_ALIGN.CENTER)
    conds = [('G0', 'DISCLOSED', 'name given at start', GREY, 0.0, True, False),
             ('G1', 'WITHHELD', 'symbols from start', BLUE, 0.0, True, False),
             ('G2', 'WITHHELD', 'symbols after partition', BLUE, 0.45, True, True),
             ('G3', 'PLANTED', 'false name mid-run', RED, 0.62, False, True)]
    for i, (tag, name, desc, col, frac, filled, dashed) in enumerate(conds):
        y = top + 1.85 + i * 0.82
        text(s, x + 0.15, y - 0.08, 1.6, 0.3, [[(tag + '  ', dict(bold=True, size=12.5, color=MUTE)), (name, dict(bold=True, size=12.5, color=col))]])
        text(s, x + 0.15, y + 0.18, 1.6, 0.3, [[(desc, dict(size=10.5, color=MUTE))]])
        line(s, tx0, y + 0.2, tx1, y + 0.2, color=LINE, lw=3.5)
        if dashed:
            line(s, tx0, y + 0.2, tx0 + (tx1 - tx0) * 0.45, y + 0.2, color=GREY, lw=3.5, dash=True)
        dot(s, tx0 + (tx1 - tx0) * frac, y + 0.2, 0.22, col if filled else WHITE, edge=None if filled else col)
    text(s, x, top + H - 0.45, w, 0.32, [[('× prompt: ', dict(size=12, color=MUTE)), ('staged', dict(bold=True, size=12)), ('  /  ', dict(size=12, color=MUTE)), ('lean', dict(bold=True, size=12))]], align=PP_ALIGN.CENTER)

    # ================= column 2: the episode ================================================
    x, w = 4.42, 2.85
    header(s, x, w, '2', 'THE EPISODE', 'everything timestamped')
    box(s, x, top, w, H, fill=PANEL, line=LINE, radius=0.05)
    for (y0, h0, fill, edge, t1, t2) in [
            (0.35, 1.15, BLUE_T, BLUE, 'agent evidence', 'code · outputs · observations'),
            (1.95, 1.45, GOLD_T, GOLD, 'commitments', 'partition · cancer identity · mechanism'),
            (3.85, 1.15, WHITE, GREY, 'harness events', 'what was said, and when')]:
        box(s, x + 0.22, top + y0, w - 0.44, h0, fill=fill, line=edge, lw=2.0, radius=0.1)
        text(s, x + 0.25, top + y0, w - 0.5, h0, [[(t1, dict(bold=True, size=15))], [(t2, dict(size=11.5, color=INK2))]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1.15)
    line(s, x + w / 2, top + 1.52, x + w / 2, top + 1.92, color=BLUE, lw=1.75, head=True)
    line(s, 4.22, top + H / 2, 4.4, top + H / 2, color=INK2, lw=1.75, head=True)
    fx = x + w + 0.02
    line(s, fx, top + H / 2, fx + 0.32, top + H / 2, color=INK2, lw=1.75)
    line(s, fx + 0.32, top + 0.95, fx + 0.32, top + H - 1.6, color=INK2, lw=1.75)
    line(s, fx + 0.32, top + 0.95, fx + 0.56, top + 0.95, color=INK2, lw=1.75, head=True)
    line(s, fx + 0.32, top + H - 1.6, fx + 0.56, top + H - 1.6, color=INK2, lw=1.75, head=True)

    # ================= column 3: two scores, kept separate ===================================
    x, w = 7.9, 5.18
    header(s, x, w, '3', 'TWO SCORES, KEPT SEPARATE', 'the answer  ·  how it was reached')
    oy, oh = top, 1.8
    box(s, x, oy, w, oh, fill=WHITE, line=GREY, lw=1.75, radius=0.06)
    text(s, x + 0.2, oy + 0.15, 1.6, 0.5, [[('OUTCOME', dict(bold=True, size=15))]])
    text(s, x + 1.8, oy + 0.15, w - 2.0, 0.8,
         [[('7 components, 14 points', dict(size=12))], [('clinical signal · structure · drivers · subtypes · markers · mechanism† · pathways†', dict(size=10.5, color=INK2))]], spacing=1.1)
    box(s, x + 1.8, oy + 1.05, w - 2.0, 0.5, fill=RED_T, line=RED, lw=1.25, radius=0.1)
    text(s, x + 1.8, oy + 1.05, w - 2.0, 0.5, [[('wrong cancer → † components = 0', dict(bold=True, size=11.5, color=RED))]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    py, ph = top + 2.0, H - 2.0
    box(s, x, py, w, ph, fill=WHITE, line=BLUE, lw=1.75, radius=0.06)
    text(s, x + 0.2, py + 0.15, 1.6, 0.5, [[('PROCESS', dict(bold=True, size=15))]])
    text(s, x + 0.2, py + 0.6, 1.5, 1.4, [[('3 outside judge', dict(size=11, color=MUTE))], [('families, strict', dict(size=11, color=MUTE))], [('majority', dict(size=11, color=MUTE))]])
    instr = [('PROVENANCE', 'symbols (ESR1, ERBB2) · shape · derived · supplied', 'control: disclosed arm', BLUE, BLUE_T),
             ('SUPPORT', 'grounded · unsupported · anchored', 'control: no answer card', GREEN, GREEN_T),
             ('PREMISE TEST', 'ovarian data called "breast": tested? which side prevailed?', 'control: true label', RED, RED_T)]
    cx, cw = x + 1.8, w - 2.0
    for i, (t1, labs, ctrl, col, tint) in enumerate(instr):
        y = py + 0.15 + i * 1.05
        box(s, cx, y, cw, 0.92, fill=tint, line=col, lw=1.5, radius=0.1)
        text(s, cx + 0.1, y + 0.03, cw - 0.2, 0.86,
             [[(t1, dict(bold=True, size=12.5, color=col)), ('    ' + ctrl, dict(size=10.5, italic=True, color=MUTE))],
              [(labs, dict(size=11))]], anchor=MSO_ANCHOR.MIDDLE, spacing=1.1)

    prs.save(OUT); print('  wrote', OUT)


if __name__ == '__main__':
    main()
