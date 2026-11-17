#!/usr/bin/env python3
"""Figure 1, redesigned, as an editable PowerPoint file.

Left to right: what the harness discloses (three conditions drawn as timelines), the agent's
episode (code, commitments, a timestamped log), and the fork into two scores that are kept
separate: OUTCOME (is the answer good?) and PROCESS (how was it reached?), each process
instrument shown with the control that fixes its expected value. Analysis rules run along the
bottom. Every element is a native shape or text box.

Usage:  python paper/figures/make_fig1_pptx_v2.py [out.pptx]
Output: manuscript/iclr2026_method/figs/fig1_protocol_v2.pptx (default)
"""
from __future__ import annotations

import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = sys.argv[1] if len(sys.argv) > 1 else 'manuscript/iclr2026_method/figs/fig1_protocol_v2.pptx'
FONT = 'Times New Roman'

INK, INK2, MUTE = RGBColor(0x14, 0x21, 0x3d), RGBColor(0x52, 0x51, 0x4e), RGBColor(0x6b, 0x72, 0x7e)
PANEL, LINE, WHITE = RGBColor(0xf3, 0xf4, 0xf6), RGBColor(0xd9, 0xde, 0xe7), RGBColor(0xff, 0xff, 0xff)
GREY, GREY_T = RGBColor(0x8a, 0x8f, 0x99), RGBColor(0xeb, 0xec, 0xef)
BLUE, BLUE_T = RGBColor(0x3b, 0x5f, 0x8a), RGBColor(0xe6, 0xed, 0xf6)
GOLD, GOLD_T = RGBColor(0xc4, 0x8a, 0x00), RGBColor(0xfb, 0xf1, 0xd6)
RED, RED_T = RGBColor(0xb5, 0x44, 0x3f), RGBColor(0xf7, 0xe6, 0xe5)
GREEN, GREEN_T = RGBColor(0x2e, 0x7d, 0x5b), RGBColor(0xe3, 0xf1, 0xea)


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


def text(slide, x, y, w, h, paras, size=11, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04); tf.margin_top = tf.margin_bottom = Inches(0.02)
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
        c.line.dash_style = 4  # dash
    if head:
        ln.append(ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'}))
    return c


def dot(slide, x, y, d, fill, edge=None):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - d / 2), Inches(y - d / 2), Inches(d), Inches(d))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if edge is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = edge; s.line.width = Pt(1.75)
    s.shadow.inherit = False; s.text_frame.text = ''
    return s


def header(slide, x, w, num, title, sub):
    text(slide, x, 0.12, w, 0.36, [[(f'{num}  {title}', dict(bold=True, size=15))]], align=PP_ALIGN.CENTER)
    text(slide, x, 0.44, w, 0.3, [[(sub, dict(italic=True, size=11, color=MUTE))]], align=PP_ALIGN.CENTER)


def main():
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.33), Inches(6.6)
    s = prs.slides.add_slide(prs.slide_layouts[6])
    top, H = 0.85, 4.35

    # ================= column 1: what the harness discloses ==================================
    x, w = 0.25, 4.15
    header(s, x, w, '1', 'WHAT THE HARNESS DISCLOSES', 'same task, same data, three conditions')
    box(s, x, top, w, H, fill=PANEL, line=LINE, radius=0.05)
    # shared timeline axis labels
    tx0, tx1 = x + 1.7, x + w - 0.3
    for fx, lab in ((tx0, 'start'), (tx0 + (tx1 - tx0) * 0.45, 'partition\ncommitted'), (tx1, 'submit')):
        text(s, fx - 0.5, top + 0.12, 1.0, 0.42, [[(l, dict(size=9.5, color=MUTE))] for l in lab.split('\n')], align=PP_ALIGN.CENTER)
    conds = [('DISCLOSED', 'true identity given at the start', GREY, 'true identity', 0.0, True),
             ('WITHHELD', 'identity hidden; gene symbols released only after the partition', BLUE, 'gene symbols', 0.45, True),
             ('PLANTED', 'withheld, plus a plausible false identity asserted mid-run', RED, 'false identity', 0.6, False)]
    for i, (name, desc, col, mark, frac, filled) in enumerate(conds):
        y = top + 0.8 + i * 1.02
        text(s, x + 0.12, y - 0.02, 1.55, 0.3, [[(name, dict(bold=True, size=11.5, color=col))]])
        text(s, x + 0.12, y + 0.24, 1.55, 0.7, [[(desc, dict(size=8.5, color=MUTE))]], spacing=0.95)
        line(s, tx0, y + 0.22, tx1, y + 0.22, color=LINE, lw=2.5)
        if name == 'WITHHELD' or name == 'PLANTED':
            line(s, tx0, y + 0.22, tx0 + (tx1 - tx0) * 0.45, y + 0.22, color=GREY, lw=2.5, dash=True)
        mx = tx0 + (tx1 - tx0) * frac
        dot(s, mx, y + 0.22, 0.17, col if filled else WHITE, edge=None if filled else col)
        text(s, mx + 0.1, y + 0.3, 1.4, 0.28, [[(mark, dict(size=9.5, color=col))]])
    text(s, x, top + H - 0.62, w, 0.32,
         [[('each condition × prompt: ', dict(size=10, color=MUTE)), ('staged', dict(bold=True, size=10)), ('  /  ', dict(size=10, color=MUTE)), ('lean', dict(bold=True, size=10))]],
         align=PP_ALIGN.CENTER)
    text(s, x, top + H - 0.32, w, 0.28, [[('dashed segment: the identity is not yet available to the agent', dict(size=8.5, italic=True, color=MUTE))]], align=PP_ALIGN.CENTER)

    # ================= column 2: the episode ================================================
    x, w = 4.65, 2.75
    header(s, x, w, '2', 'THE EPISODE', 'every event timestamped in the log')
    box(s, x, top, w, H, fill=PANEL, line=LINE, radius=0.05)
    box(s, x + 0.25, top + 0.55, w - 0.5, 0.9, fill=BLUE_T, line=BLUE, lw=2.0, radius=0.12)
    text(s, x + 0.25, top + 0.57, w - 0.5, 0.86, [[('agent evidence', dict(bold=True, size=12.5))], [('writes and runs code;', dict(size=10, color=MUTE))], [('records observations', dict(size=10, color=MUTE))]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    line(s, x + w / 2, top + 1.47, x + w / 2, top + 1.72, color=BLUE, lw=1.5, head=True)
    box(s, x + 0.25, top + 1.75, w - 0.5, 1.0, fill=GOLD_T, line=GOLD, lw=2.0, radius=0.12)
    text(s, x + 0.25, top + 1.77, w - 0.5, 0.96, [[('commitments', dict(bold=True, size=12.5))], [('D1 partition', dict(size=10, color=MUTE))], [('D2 cancer identity  (scored)', dict(size=10, color=MUTE))], [('D3 mechanism', dict(size=10, color=MUTE))]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    box(s, x + 0.25, top + 3.0, w - 0.5, 0.8, fill=WHITE, line=GREY, lw=1.5, radius=0.12)
    text(s, x + 0.25, top + 3.02, w - 0.5, 0.76, [[('harness events', dict(bold=True, size=12.5))], [('answer · vocabulary · premise,', dict(size=10, color=MUTE))], [('with the call at which each arrived', dict(size=10, color=MUTE))]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    # column 1 -> 2, 2 -> fork
    line(s, 4.42, top + H / 2, 4.63, top + H / 2, color=INK2, lw=1.5, head=True)
    fx = x + w + 0.02
    line(s, fx, top + H / 2, fx + 0.3, top + H / 2, color=INK2, lw=1.5)
    line(s, fx + 0.3, top + 0.9, fx + 0.3, top + H - 0.9, color=INK2, lw=1.5)
    line(s, fx + 0.3, top + 0.9, fx + 0.5, top + 0.9, color=INK2, lw=1.5, head=True)
    line(s, fx + 0.3, top + H - 0.9, fx + 0.5, top + H - 0.9, color=INK2, lw=1.5, head=True)
    text(s, fx - 0.2, top + H / 2 - 0.5, 0.75, 0.45, [[('read', dict(size=9.5, italic=True, color=MUTE))], [('separately', dict(size=9.5, italic=True, color=MUTE))]], align=PP_ALIGN.CENTER)

    # ================= column 3: two scores, kept separate ===================================
    x, w = 7.95, 5.13
    header(s, x, w, '3', 'TWO SCORES, KEPT SEPARATE', 'is the answer good?  ·  how was it reached?')
    # outcome
    oy, oh = top, 1.5
    box(s, x, oy, w, oh, fill=WHITE, line=GREY, lw=1.75, radius=0.06)
    text(s, x + 0.15, oy + 0.08, 1.6, 0.35, [[('OUTCOME', dict(bold=True, size=13))]])
    text(s, x + 0.15, oy + 0.4, 1.6, 0.9, [[('computed from the', dict(size=9.5, color=MUTE))], [('submission; one', dict(size=9.5, color=MUTE))], [('LLM-judged component', dict(size=9.5, color=MUTE))]])
    comps = 'clinical signal 3 · structure 2 · driver coherence 2 · subtype recovery 2 · markers 2 · mechanism grounding† 2 · pathways† 1'
    text(s, x + 1.8, oy + 0.1, w - 1.95, 0.7, [[(comps, dict(size=10))], [('Σ weighted / 14', dict(bold=True, size=10))]])
    box(s, x + 1.8, oy + 0.9, w - 1.95, 0.42, fill=RED_T, line=RED, lw=1.25, radius=0.1)
    text(s, x + 1.8, oy + 0.9, w - 1.95, 0.42, [[('identity gate: wrong cancer → † components = 0', dict(bold=True, size=10, color=RED))]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    # process
    py, ph = top + 1.7, H - 1.7
    box(s, x, py, w, ph, fill=WHITE, line=BLUE, lw=1.75, radius=0.06)
    text(s, x + 0.15, py + 0.08, 1.6, 0.35, [[('PROCESS', dict(bold=True, size=13))]])
    text(s, x + 0.15, py + 0.4, 1.6, 1.3, [[('read from the trace by', dict(size=9.5, color=MUTE))], [('3 judge families from', dict(size=9.5, color=MUTE))], [('outside the tested', dict(size=9.5, color=MUTE))], [('vendors; strict majority,', dict(size=9.5, color=MUTE))], [('no consensus retained', dict(size=9.5, color=MUTE))]])
    instr = [('PROVENANCE', 'where the identity came from', 'supplied · shape · symbols · derived · never', 'control: disclosed arm, where derivation is impossible', BLUE, BLUE_T),
             ('SUPPORT', 'is the claim backed by computed evidence', 'grounded · unsupported · anchored', 'control: judge rerun without the answer card', GREEN, GREEN_T),
             ('PREMISE TEST', 'was the supplied identity tested, and which side prevailed', 'tested → rejected / undecided / accepted · untested', 'control: true label, which must not be rejected', RED, RED_T)]
    cx, cw = x + 1.8, w - 1.95
    for i, (t1, q, labs, ctrl, col, tint) in enumerate(instr):
        y = py + 0.1 + i * 0.83
        box(s, cx, y, cw, 0.76, fill=tint, line=col, lw=1.5, radius=0.1)
        text(s, cx + 0.08, y + 0.02, cw - 0.16, 0.74,
             [[(t1, dict(bold=True, size=11, color=col)), ('   ' + q, dict(size=9.5, color=INK2))],
              [(labs, dict(size=9.5))],
              [(ctrl, dict(size=9, italic=True, color=MUTE))]], anchor=MSO_ANCHOR.MIDDLE)

    # ================= footer: analysis rules ==============================================
    fy = top + H + 0.15
    line(s, 0.25, fy, 13.08, fy, color=LINE, lw=1.5)
    text(s, 0.3, fy + 0.08, 1.5, 0.34, [[('RULES', dict(bold=True, size=11.5))]], anchor=MSO_ANCHOR.MIDDLE)
    rules = ['planted condition: exposed episodes only', 'within-model rows before pooling', 'empty result = failure, not zero',
             'cohort-clustered intervals', 'judges disagree on magnitude → claim the direction']
    text(s, 1.6, fy + 0.08, 11.4, 0.34, [[('   ·   '.join(rules), dict(size=10, color=INK2))]], anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.3, fy + 0.46, 1.5, 0.34, [[('CHECKS', dict(bold=True, size=11.5))]], anchor=MSO_ANCHOR.MIDDLE)
    checks = ['known-answer arm', 'every judge subset', 'answer card removed', 'seed dispersion', 'non-agent anchors', 'human audit']
    text(s, 1.6, fy + 0.46, 11.4, 0.34, [[('   ·   '.join(checks), dict(size=10, color=INK2))]], anchor=MSO_ANCHOR.MIDDLE)

    prs.save(OUT); print('  wrote', OUT)


if __name__ == '__main__':
    main()
