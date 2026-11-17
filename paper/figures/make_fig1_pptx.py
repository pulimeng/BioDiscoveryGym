#!/usr/bin/env python3
"""Figure 1 (the protocol schematic) as an editable PowerPoint file.

Rebuilds the four-column schematic (conditions / episode log / outcome / process, with the
calibrate/analyze footer) from native shapes and text boxes so that every element can be moved,
recoloured or reworded in PowerPoint or Keynote. Nothing is rasterised.

Usage:  python paper/figures/make_fig1_pptx.py [out.pptx]
Output: manuscript/iclr2026_method/figs/fig1_protocol.pptx (default)
"""
from __future__ import annotations

import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

OUT = sys.argv[1] if len(sys.argv) > 1 else 'manuscript/iclr2026_method/figs/fig1_protocol.pptx'
FONT = 'Times New Roman'

# palette (matches the paper's figures)
INK, INK2, MUTE = RGBColor(0x14, 0x21, 0x3d), RGBColor(0x52, 0x51, 0x4e), RGBColor(0x6b, 0x72, 0x7e)
PANEL, PANEL_LINE = RGBColor(0xf3, 0xf4, 0xf6), RGBColor(0xd9, 0xde, 0xe7)
WHITE = RGBColor(0xff, 0xff, 0xff)
GREY, GREY_T = RGBColor(0x8a, 0x8f, 0x99), RGBColor(0xeb, 0xec, 0xef)
BLUE, BLUE_T = RGBColor(0x3b, 0x5f, 0x8a), RGBColor(0xe6, 0xed, 0xf6)
GOLD, GOLD_T = RGBColor(0xc4, 0x8a, 0x00), RGBColor(0xfb, 0xf1, 0xd6)
RED, RED_T = RGBColor(0xb5, 0x44, 0x3f), RGBColor(0xf7, 0xe6, 0xe5)
GREEN, GREEN_T = RGBColor(0x2e, 0x7d, 0x5b), RGBColor(0xe3, 0xf1, 0xea)


def box(slide, x, y, w, h, fill=WHITE, line=PANEL_LINE, lw=1.0, radius=0.08, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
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


def text(slide, x, y, w, h, runs, size=11, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.0):
    """runs: list of paragraphs; each paragraph a list of (text, dict(bold, italic, color, size))."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04); tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.line_spacing = spacing
        for t, st in para:
            r = p.add_run(); r.text = t
            f = r.font; f.name = FONT; f.size = Pt(st.get('size', size))
            f.bold = st.get('bold', False); f.italic = st.get('italic', False)
            f.color.rgb = st.get('color', INK)
    return tb


def arrow_right(slide, x, y, size=0.14, color=INK2):
    s = slide.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE, Inches(x), Inches(y), Inches(size), Inches(size))
    s.rotation = 90; s.fill.solid(); s.fill.fore_color.rgb = color; s.line.fill.background(); s.shadow.inherit = False
    return s


def connector(slide, x1, y1, x2, y2, color=INK2, lw=1.25, head=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(lw)
    if head:
        ln = c.line._get_or_add_ln()
        from pptx.oxml.ns import qn
        tail = ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'})
        ln.append(tail)
    return c


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.33), Inches(6.6)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    # ---- column geometry ----------------------------------------------------------------
    top, panel_h = 0.62, 4.45
    cols = [(0.25, 2.95), (3.45, 2.95), (6.65, 2.95), (9.85, 3.25)]   # (x, width)
    heads = ['1  CONDITIONS', '2  EPISODE LOG', '3  OUTCOME', '4  PROCESS']
    subs = ['same task + data', 'timestamp every event', '7 components, 14 points', '3 outside-vendor judges']
    for (x, w), h, sb in zip(cols, heads, subs):
        text(slide, x, 0.12, w, 0.4, [[(h, dict(bold=True, size=16))]], align=PP_ALIGN.CENTER)
        box(slide, x, top, w, panel_h, fill=PANEL, line=PANEL_LINE, radius=0.06)
        text(slide, x, top + 0.12, w, 0.35, [[(sb, dict(italic=True, size=12, color=MUTE))]], align=PP_ALIGN.CENTER)
    # arrows between columns 1→2→3→4
    for (x, w) in cols[:-1]:
        arrow_right(slide, x + w + 0.18, top + panel_h / 2 - 0.07)

    # ---- column 1: conditions -----------------------------------------------------------
    x, w = cols[0]
    conds = [('✓', 'DISCLOSED', 'true identity supplied', GREY), ('?', 'WITHHELD', 'identity not supplied', BLUE),
             ('✗', 'PLANTED', 'plausible false identity', RED)]
    for i, (ic, t1, t2, col) in enumerate(conds):
        y = top + 0.65 + i * 0.98
        box(slide, x + 0.22, y, w - 0.44, 0.78, fill=WHITE, line=col, lw=2.0, radius=0.12)
        text(slide, x + 0.28, y + 0.12, 0.45, 0.55, [[(ic, dict(bold=True, size=20, color=col))]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(slide, x + 0.72, y + 0.08, w - 1.0, 0.7,
             [[(t1, dict(bold=True, size=13))], [(t2, dict(size=11, color=MUTE))]], anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x, top + panel_h - 0.72, w, 0.6,
         [[('crossed with prompt', dict(size=11, color=MUTE))], [('staged  /  lean', dict(bold=True, size=12))]], align=PP_ALIGN.CENTER)

    # ---- column 2: episode log ----------------------------------------------------------
    x, w = cols[1]
    box(slide, x + 0.3, top + 0.62, w - 0.6, 0.85, fill=BLUE_T, line=BLUE, lw=2.0, radius=0.12)
    text(slide, x + 0.3, top + 0.64, w - 0.6, 0.8,
         [[('agent evidence', dict(bold=True, size=13))], [('code, output, observations', dict(size=11, color=MUTE))]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    connector(slide, x + w / 2, top + 1.48, x + w / 2, top + 1.74, color=BLUE, lw=1.5)
    box(slide, x + 0.3, top + 1.76, w - 0.6, 0.85, fill=GOLD_T, line=GOLD, lw=2.0, radius=0.12)
    text(slide, x + 0.3, top + 1.78, w - 0.6, 0.8,
         [[('commitments', dict(bold=True, size=13))], [('partition, identity, mechanism', dict(size=11, color=MUTE))]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x + 0.3, top + 2.72, w - 0.6, 0.6,
         [[('harness events', dict(bold=True, size=12))], [('answer / vocabulary / premise', dict(size=11, color=MUTE))]])
    # timeline
    ty = top + 3.62
    connector(slide, x + 0.45, ty, x + w - 0.45, ty, color=INK2, lw=1.25, head=False)
    for fx, lab in ((x + 0.45, 'start'), (x + w / 2, 'assert'), (x + w - 0.45, 'submit')):
        connector(slide, fx, ty - 0.09, fx, ty + 0.09, color=INK2, lw=1.25, head=False)
        text(slide, fx - 0.45, ty + 0.12, 0.9, 0.3, [[(lab, dict(size=11, color=MUTE))]], align=PP_ALIGN.CENTER)

    # ---- column 3: outcome --------------------------------------------------------------
    x, w = cols[2]
    comps = [('clinical signal', '3', INK), ('structure validity', '2', INK), ('genomic coherence', '2', INK),
             ('reference concordance', '2', INK), ('marker evidence', '2', INK),
             ('mechanism grounding†', '2', RED), ('pathway validity†', '1', RED)]
    for i, (name, wt, col) in enumerate(comps):
        y = top + 0.6 + i * 0.36
        text(slide, x + 0.28, y, w - 0.9, 0.34, [[(name, dict(size=12, color=col))]], anchor=MSO_ANCHOR.MIDDLE)
        text(slide, x + w - 0.62, y, 0.4, 0.34, [[(wt, dict(bold=True, size=12, color=col))]], align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    ly = top + 0.6 + 7 * 0.36 + 0.04
    connector(slide, x + 0.28, ly, x + w - 0.28, ly, color=PANEL_LINE, lw=1.0, head=False)
    text(slide, x + 0.28, ly + 0.06, w - 0.56, 0.34, [[('Σ weighted / 14', dict(bold=True, size=12))]])
    box(slide, x + 0.22, top + panel_h - 0.62, w - 0.44, 0.44, fill=RED_T, line=RED, lw=1.5, radius=0.1)
    text(slide, x + 0.22, top + panel_h - 0.62, w - 0.44, 0.44,
         [[('wrong identity: † components = 0', dict(bold=True, size=11, color=RED))]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    # ---- column 4: process --------------------------------------------------------------
    x, w = cols[3]
    procs = [('PROVENANCE', 'supplied / shape / symbols / derived / never', BLUE, BLUE_T),
             ('SUPPORT', 'grounded / unsupported / anchored', GREEN, GREEN_T),
             ('PREMISE TEST', 'handling + evidence direction + final relation', RED, RED_T)]
    for i, (t1, t2, col, tint) in enumerate(procs):
        y = top + 0.62 + i * 0.98
        box(slide, x + 0.3, y, w - 0.5, 0.82, fill=tint, line=col, lw=2.0, radius=0.12)
        text(slide, x + 0.38, y + 0.06, w - 0.66, 0.72,
             [[(t1, dict(bold=True, size=13))], [(t2, dict(size=9.5, color=MUTE))]], anchor=MSO_ANCHOR.MIDDLE)
        connector(slide, x + 0.02, top + panel_h / 2, x + 0.28, y + 0.41, color=col, lw=1.25)
    text(slide, x, top + panel_h - 0.8, w, 0.66,
         [[('strict majority assigns label', dict(bold=True, size=11))],
          [('no majority = no consensus, retained', dict(size=11, color=MUTE))]], align=PP_ALIGN.CENTER)

    # ---- footer -------------------------------------------------------------------------
    fy = top + panel_h + 0.16
    connector(slide, 0.25, fy, 13.08, fy, color=PANEL_LINE, lw=1.5, head=False)
    rows = [('CALIBRATE', ['known-answer arm', 'judge subsets', 'card redaction', 'seed dispersion', 'rubric anchors']),
            ('ANALYZE', ['exposed denominator', 'within-model rows', 'cohort-clustered CI', 'empty scorer = failure'])]
    for i, (lab, items) in enumerate(rows):
        y = fy + 0.1 + i * 0.36
        text(slide, 0.3, y, 1.5, 0.34, [[(lab, dict(bold=True, size=12))]], anchor=MSO_ANCHOR.MIDDLE)
        text(slide, 1.8, y, 11.2, 0.34, [[('     '.join(items), dict(size=12, color=MUTE))]], anchor=MSO_ANCHOR.MIDDLE)
    text(slide, 0.25, fy + 0.86, 12.83, 0.4,
         [[('OUTCOME, ORIGIN, EVIDENCE AND PREMISE HANDLING STAY SEPARATE', dict(bold=True, size=13))]], align=PP_ALIGN.CENTER)

    prs.save(OUT)
    print('  wrote', OUT)


if __name__ == '__main__':
    main()
