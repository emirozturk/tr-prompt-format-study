#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figure 1 of the paper (flow of the experimental setup) as an editable PowerPoint slide.

Usage:   python figures/make_arch_pptx.py        (requires python-pptx)
Output:  figures/fig_architecture.pptx

To export the image: PowerPoint > File > Export > PNG (current slide), or
  soffice --headless --convert-to pdf figures/fig_architecture.pptx
  pdftoppm -png -r 600 -singlefile fig_architecture.pdf figures/fig_architecture
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "fig_architecture.pptx"

FONT = "Arial"
INK, INK2 = RGBColor(0x0B, 0x0B, 0x0B), RGBColor(0x52, 0x51, 0x4E)
FILL = {False: (RGBColor(0xF5, 0xF5, 0xF2), RGBColor(0xB9, 0xB8, 0xB2)),
        True: (RGBColor(0xE8, 0xF0, 0xFB), RGBColor(0x2A, 0x78, 0xD6))}

STEPS = [
    ("1. Data", ["Novus (51,563) and Yudum (82,353) examples",
                 "80% / 10% / 10% split, 500 validation and 1,000 test examples"], False),
    ("2. Prompt format", ["Default (chat template of the instruct version) or TR1–TR4",
                          "Training text = prompt + answer + end marker"], True),
    ("3. Model", ["Base model (Gemma 3, Qwen3), bf16",
                  "TR markers added to the vocabulary as single tokens"], True),
    ("4. Fine-tuning", ["LoRA (r = 8) + only the structure-token rows of the format",
                        "Loss on answer tokens only, early stopping"], False),
    ("5. Evaluation", ["Greedy decoding, BLEU, chrF, ROUGE, METEOR, BERTScore",
                       "Distinct-2, LLM judge, paired bootstrap with Holm correction"], False),
]
NOTE = "Blue steps differ between formats. All other steps are the same for every format."

W, ROW_H, GAP, LEFT_W, DET_X, MARGIN = 16.0, 1.15, 0.35, 3.9, 4.4, 0.1
H = MARGIN * 2 + len(STEPS) * ROW_H + (len(STEPS) - 1) * GAP + 0.65


def style_text(tf, lines, size, bold=False, align=PP_ALIGN.LEFT, italic=False, color=INK):
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Cm(0.25)
    tf.margin_top = tf.margin_bottom = Cm(0.05)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for k, line in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        f = r.font
        f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
        f.color.rgb = color


def box(slide, x, y, w, h, hl):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Cm(x), Cm(y), Cm(w), Cm(h))
    s.adjustments[0] = 0.08
    fill, line = FILL[hl]
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.color.rgb = line
    s.line.width = Pt(0.9)
    st = s._element.find(qn("p:style"))    # tema gölgesi ve efektleri kaldırılır
    if st is not None:
        s._element.remove(st)
    return s


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Cm(W), Cm(H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    prev = None
    for k, (name, det, hl) in enumerate(STEPS):
        y = MARGIN + k * (ROW_H + GAP)
        left = box(slide, MARGIN, y, LEFT_W, ROW_H, hl)
        style_text(left.text_frame, [name], 11.5, bold=True, align=PP_ALIGN.CENTER)
        right = box(slide, DET_X, y, W - DET_X - MARGIN, ROW_H, hl)
        style_text(right.text_frame, det, 9.5)
        if prev is not None:
            c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
            c.begin_connect(prev, 2)      # alt orta
            c.end_connect(left, 0)        # üst orta
            c.line.color.rgb = INK2
            c.line.width = Pt(1.1)
            ln = c.line._get_or_add_ln()
            tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
            ln.append(tail)
        prev = left
    y = MARGIN + len(STEPS) * (ROW_H + GAP) - GAP + 0.05
    tb = slide.shapes.add_textbox(Cm(MARGIN), Cm(y), Cm(W - 2 * MARGIN), Cm(0.5))
    style_text(tb.text_frame, [NOTE], 9.5, italic=True, color=INK2)
    tb.text_frame.margin_left = Cm(0)
    prs.save(OUT)
    print("yazıldı:", OUT)


if __name__ == "__main__":
    main()
