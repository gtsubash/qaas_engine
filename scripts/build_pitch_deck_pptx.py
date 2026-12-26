#!/usr/bin/env python3
"""Generates a detailed, 14-slide native PowerPoint (.pptx) marketing & technical
pitch deck for QaaS Engine (Deep Learning Edge Quantization + Python-to-C++ Embedded Porting).

Output: docs/marketing/qaas_engine_pitch_deck.pptx
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Design System Palette (Dark Slate Deep-Tech Theme)
# ---------------------------------------------------------------------------
BG_DARK = RGBColor(0x07, 0x0B, 0x14)
BG_CARD = RGBColor(0x11, 0x1C, 0x33)
BG_CARD_ALT = RGBColor(0x14, 0x22, 0x3E)
BG_EMERALD = RGBColor(0x0B, 0x26, 0x22)
BG_CYAN = RGBColor(0x0C, 0x24, 0x38)
BG_VIOLET = RGBColor(0x1A, 0x16, 0x36)
BG_ROSE = RGBColor(0x28, 0x11, 0x1C)
BG_AMBER = RGBColor(0x27, 0x1D, 0x0C)

BORDER_SUBTLE = RGBColor(0x24, 0x34, 0x4E)
CYAN = RGBColor(0x38, 0xBD, 0xF8)
CYAN_DEEP = RGBColor(0x02, 0x84, 0xC7)
EMERALD = RGBColor(0x10, 0xB9, 0x81)
EMERALD_LT = RGBColor(0x6E, 0xE7, 0xB7)
AMBER = RGBColor(0xF5, 0x9E, 0x0B)
AMBER_LT = RGBColor(0xFD, 0xE6, 0x8A)
VIOLET = RGBColor(0xA7, 0x8B, 0xFA)
VIOLET_LT = RGBColor(0xDD, 0xD6, 0xFE)
ROSE = RGBColor(0xF4, 0x3F, 0x5E)
ROSE_LT = RGBColor(0xFD, 0xA4, 0xAF)

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_MAIN = RGBColor(0xE2, 0xE8, 0xF0)
TEXT_MUTED = RGBColor(0x94, 0xA3, 0xB8)
TEXT_DIM = RGBColor(0x64, 0x74, 0x8B)
SLATE_BAR = RGBColor(0x47, 0x55, 0x69)

FONT_MAIN = "Calibri"
FONT_MONO = "Consolas"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


# ---------------------------------------------------------------------------
# Reusable Slide & Shape Helpers
# ---------------------------------------------------------------------------
def new_slide(prs: Presentation, notes: str = ""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK

    # Subtle top accent gradient-like bar (3 segments)
    seg_w = SLIDE_W / 3
    for i, col in enumerate((CYAN, EMERALD, VIOLET)):
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, seg_w * i, Inches(0), seg_w, Inches(0.05))
        bar.fill.solid()
        bar.fill.fore_color.rgb = col
        bar.line.fill.background()

    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    return slide


def add_header(
    slide,
    kicker: str,
    title: str,
    subtitle: str,
    slide_num: int,
    total_slides: int,
    footer_right: str = "EdgeAILabz · QaaS Engine · Embedded Deep Learning & Python-to-C++ Porting",
):
    # Kicker
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.24), Inches(8.5), Inches(0.28))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = f"━━  {kicker.upper()}"
    r.font.name = FONT_MAIN
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = CYAN

    # Brand right
    rb = slide.shapes.add_textbox(Inches(9.5), Inches(0.24), Inches(3.28), Inches(0.28))
    rtf = rb.text_frame
    rtf.margin_left = rtf.margin_top = rtf.margin_right = rtf.margin_bottom = 0
    rp = rtf.paragraphs[0]
    rp.alignment = PP_ALIGN.RIGHT
    rr = rp.add_run()
    rr.text = "EdgeAILabz · QaaS ENGINE"
    rr.font.name = FONT_MAIN
    rr.font.size = Pt(10.5)
    rr.font.bold = True
    rr.font.color.rgb = TEXT_DIM

    # Title
    ttb = slide.shapes.add_textbox(Inches(0.55), Inches(0.54), Inches(12.23), Inches(0.52))
    ttf = ttb.text_frame
    ttf.word_wrap = True
    ttf.margin_left = ttf.margin_top = ttf.margin_right = ttf.margin_bottom = 0
    tp = ttf.paragraphs[0]
    tr = tp.add_run()
    tr.text = title
    tr.font.name = FONT_MAIN
    tr.font.size = Pt(26)
    tr.font.bold = True
    tr.font.color.rgb = WHITE

    # Subtitle
    stb = slide.shapes.add_textbox(Inches(0.55), Inches(1.06), Inches(12.23), Inches(0.42))
    stf = stb.text_frame
    stf.word_wrap = True
    stf.margin_left = stf.margin_top = stf.margin_right = stf.margin_bottom = 0
    sp = stf.paragraphs[0]
    sr = sp.add_run()
    sr.text = subtitle
    sr.font.name = FONT_MAIN
    sr.font.size = Pt(13)
    sr.font.color.rgb = TEXT_MUTED

    # Footer divider + text
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.08), Inches(12.23), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER_SUBTLE
    line.line.fill.background()

    fl = slide.shapes.add_textbox(Inches(0.55), Inches(7.13), Inches(5.0), Inches(0.28))
    flp = fl.text_frame.paragraphs[0]
    fl.text_frame.margin_left = fl.text_frame.margin_top = 0
    flr = flp.add_run()
    flr.text = f"{slide_num:02d} / {total_slides:02d}  ·  {kicker}"
    flr.font.name = FONT_MAIN
    flr.font.size = Pt(9.5)
    flr.font.color.rgb = TEXT_DIM

    fr = slide.shapes.add_textbox(Inches(5.6), Inches(7.13), Inches(7.18), Inches(0.28))
    frp = fr.text_frame.paragraphs[0]
    frp.alignment = PP_ALIGN.RIGHT
    fr.text_frame.margin_right = fr.text_frame.margin_top = 0
    frr = frp.add_run()
    frr.text = footer_right
    frr.font.name = FONT_MAIN
    frr.font.size = Pt(9.5)
    frr.font.color.rgb = TEXT_DIM


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    fill_rgb: RGBColor = BG_CARD,
    border_rgb: RGBColor = BORDER_SUBTLE,
    border_pt: float = 1.0,
    tag: str | None = None,
    tag_rgb: RGBColor = CYAN,
    title: str | None = None,
    title_size: float = 14.5,
    body_text: str | None = None,
    bullets: Sequence[tuple[str, str]] | Sequence[str] = (),
    bullet_size: float = 11.2,
    bullet_color: RGBColor = CYAN,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    shape.line.color.rgb = border_rgb
    shape.line.width = Pt(border_pt)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.14)
    tf.margin_bottom = Inches(0.12)

    first = True

    def next_para(space_before: float = 0, space_after: float = 4):
        nonlocal first
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_before = Pt(space_before)
        p.space_after = Pt(space_after)
        return p

    if tag:
        p = next_para(0, 4)
        r = p.add_run()
        r.text = tag.upper()
        r.font.name = FONT_MAIN
        r.font.size = Pt(9)
        r.font.bold = True
        r.font.color.rgb = tag_rgb

    if title:
        p = next_para(0, 5)
        r = p.add_run()
        r.text = title
        r.font.name = FONT_MAIN
        r.font.size = Pt(title_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    if body_text:
        p = next_para(0, 5)
        r = p.add_run()
        r.text = body_text
        r.font.name = FONT_MAIN
        r.font.size = Pt(bullet_size)
        r.font.color.rgb = TEXT_MUTED

    for item in bullets:
        p = next_para(1, 3.5)
        rb = p.add_run()
        rb.text = "▸ "
        rb.font.name = FONT_MAIN
        rb.font.size = Pt(bullet_size)
        rb.font.bold = True
        rb.font.color.rgb = bullet_color

        if isinstance(item, tuple):
            lead, rest = item
            rl = p.add_run()
            rl.text = lead + " "
            rl.font.name = FONT_MAIN
            rl.font.size = Pt(bullet_size)
            rl.font.bold = True
            rl.font.color.rgb = WHITE
            rr = p.add_run()
            rr.text = rest
            rr.font.name = FONT_MAIN
            rr.font.size = Pt(bullet_size)
            rr.font.color.rgb = TEXT_MUTED
        else:
            rr = p.add_run()
            rr.text = item
            rr.font.name = FONT_MAIN
            rr.font.size = Pt(bullet_size)
            rr.font.color.rgb = TEXT_MUTED

    return shape


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    accent: RGBColor,
    fill_rgb: RGBColor = BG_CARD,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.adjustments[0] = 0.06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.2)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.15)
    tf.margin_top = Inches(0.1)
    tf.margin_bottom = Inches(0.1)

    p1 = tf.paragraphs[0]
    p1.space_after = Pt(2)
    r1 = p1.add_run()
    r1.text = value
    r1.font.name = FONT_MAIN
    r1.font.size = Pt(26)
    r1.font.bold = True
    r1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(10.5)
    r2.font.color.rgb = TEXT_MAIN
    return shape


def add_banner(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    lead: str,
    body: str,
    accent: RGBColor = CYAN,
    fill_rgb: RGBColor = BG_CYAN,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    shape.adjustments[0] = 0.12
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.0)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.2)
    tf.margin_right = Inches(0.2)
    p = tf.paragraphs[0]
    r1 = p.add_run()
    r1.text = lead + "  "
    r1.font.name = FONT_MAIN
    r1.font.size = Pt(11.5)
    r1.font.bold = True
    r1.font.color.rgb = accent
    r2 = p.add_run()
    r2.text = body
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(11.5)
    r2.font.color.rgb = TEXT_MAIN
    return shape


def add_arrow(slide, left: float, top: float, width: float = 0.26, height: float = 0.22, color: RGBColor = CYAN):
    arr = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()
    return arr


def add_styled_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float] | None = None,
    right_align_cols: set[int] | None = None,
    row_highlights: dict[int, tuple[RGBColor, RGBColor]] | None = None,
    font_size: float = 10.2,
):
    right_align_cols = right_align_cols or set()
    row_highlights = row_highlights or {}

    tbl_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = tbl_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

    # Header row
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0x0D, 0x1A, 0x33)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.09)
        cell.margin_right = Inches(0.09)
        cell.margin_top = Inches(0.05)
        cell.margin_bottom = Inches(0.05)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if c_idx in right_align_cols else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size - 0.5)
        r.font.bold = True
        r.font.color.rgb = CYAN

    # Data rows
    for r_idx, row in enumerate(rows):
        hl = row_highlights.get(r_idx)
        bg = hl[0] if hl else (BG_CARD if r_idx % 2 == 0 else BG_CARD_ALT)
        txt_col = hl[1] if hl else TEXT_MAIN
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.09)
            cell.margin_right = Inches(0.09)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if c_idx in right_align_cols else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = bool(hl) or (c_idx == 0)
            r.font.color.rgb = WHITE if (c_idx == 0 and not hl) else txt_col

    return tbl_shape


# ---------------------------------------------------------------------------
# Slide Builders (14 Detailed Slides)
# ---------------------------------------------------------------------------
def build_deck(out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    TOTAL = 14

    # =======================================================================
    # SLIDE 1: COVER
    # =======================================================================
    s1 = new_slide(
        prs,
        "Opening slide. Position QaaS Engine as the bridge from Python deep-learning prototypes "
        "to production edge NPUs and deterministic C++17/20 embedded binaries. Highlight verified "
        "COCO val2017 metrics (99.97% YOLOv8n, 99.51% YOLO11n, +0.89 AP pure A8W8) alongside "
        "the full Python-to-C++ application porting vision.",
    )

    # Kicker + Pill tags
    kt = s1.shapes.add_textbox(Inches(0.6), Inches(0.55), Inches(8.0), Inches(0.35))
    kp = kt.text_frame.paragraphs[0]
    kr = kp.add_run()
    kr.text = "━━  EDGEAILABZ  ·  EMBEDDED AI & EDGE SYSTEMS PLATFORM"
    kr.font.name = FONT_MAIN
    kr.font.size = Pt(11)
    kr.font.bold = True
    kr.font.color.rgb = CYAN

    # Hero Title
    ht = s1.shapes.add_textbox(Inches(0.6), Inches(1.15), Inches(7.4), Inches(2.4))
    htf = ht.text_frame
    htf.word_wrap = True
    for idx_line, (txt, col) in enumerate([
        ("Ship Python AI to", WHITE),
        ("Embedded Silicon", CYAN),
        ("in Weeks, Not Quarters.", EMERALD_LT),
    ]):
        p = htf.paragraphs[0] if idx_line == 0 else htf.add_paragraph()
        p.space_after = Pt(2)
        r = p.add_run()
        r.text = txt
        r.font.name = FONT_MAIN
        r.font.size = Pt(44)
        r.font.bold = True
        r.font.color.rgb = col

    # Hero Subtitle
    st = s1.shapes.add_textbox(Inches(0.6), Inches(3.85), Inches(7.2), Inches(1.35))
    stf = st.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    r1 = sp.add_run()
    r1.text = "QaaS Engine "
    r1.font.name = FONT_MAIN
    r1.font.size = Pt(16)
    r1.font.bold = True
    r1.font.color.rgb = WHITE
    r2 = sp.add_run()
    r2.text = (
        "is a hardware-agnostic deep-learning quantization, sensitivity diagnostics, and "
        "automated Python-to-C++ embedded porting platform—turning cloud AI prototypes into "
        "accuracy-verified NPU models and deterministic real-time C++ edge binaries."
    )
    r2.font.name = FONT_MAIN
    r2.font.size = Pt(15)
    r2.font.color.rgb = TEXT_MUTED

    # Value badges row
    badges = [
        ("Deep Learning Quantization", CYAN, BG_CYAN),
        ("Pure A8W8 & A16W8", EMERALD, BG_EMERALD),
        ("Full Python → C++17 Porting", VIOLET, BG_VIOLET),
        ("Zero Vendor Lock-In", AMBER, BG_AMBER),
    ]
    bx = 0.6
    for label, col, bg in badges:
        bw = 2.05 if len(label) < 22 else 2.45
        b = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(5.45), Inches(bw), Inches(0.42))
        b.adjustments[0] = 0.45
        b.fill.solid()
        b.fill.fore_color.rgb = bg
        b.line.color.rgb = col
        b.line.width = Pt(1.0)
        bp = b.text_frame.paragraphs[0]
        bp.alignment = PP_ALIGN.CENTER
        br = bp.add_run()
        br.text = label
        br.font.name = FONT_MAIN
        br.font.size = Pt(10.5)
        br.font.bold = True
        br.font.color.rgb = WHITE
        bx += bw + 0.14

    # Right-side 2x2 Verified KPI Grid
    add_kpi_card(s1, 8.25, 1.15, 2.25, 1.9, "99.97%", "FP32 COCO mAP50 retained on YOLOv8n (A16W8, 2.48× smaller)", EMERALD, BG_EMERALD)
    add_kpi_card(s1, 10.65, 1.15, 2.13, 1.9, "99.51%", "FP32 COCO mAP50 retained on YOLO11n (A16W8, 3.15× smaller)", CYAN, BG_CYAN)
    add_kpi_card(s1, 8.25, 3.22, 2.25, 1.9, "+0.89 AP", "Pure INT8 (A8W8) mAP50-95 gain via safe-tail p99.99 (0 extra FP32 layers)", AMBER, BG_AMBER)
    add_kpi_card(s1, 10.65, 3.22, 2.13, 1.9, "100% C++", "Production edge target: zero-GIL, <50 MB RAM & golden numerical parity", VIOLET, BG_VIOLET)

    # Bottom cover footer
    cf = s1.shapes.add_textbox(Inches(0.6), Inches(6.9), Inches(12.1), Inches(0.35))
    cfp = cf.text_frame.paragraphs[0]
    cfr = cfp.add_run()
    cfr.text = "EdgeAILabz  ·  QaaS Engine  ·  edgeailabz@gmail.com  ·  github.com/gtsubash/qaas_engine"
    cfr.font.name = FONT_MAIN
    cfr.font.size = Pt(10)
    cfr.font.color.rgb = TEXT_DIM

    # =======================================================================
    # SLIDE 2: EXECUTIVE SUMMARY & MARKET OPPORTUNITY
    # =======================================================================
    s2 = new_slide(
        prs,
        "Frame the commercial opportunity cleanly for executives and investors: AI prototyping happens "
        "in Python, while edge silicon runs INT8/INT16 NPUs and real-time C++. That mismatch creates "
        "a costly 3-6 month porting tax across industrial vision, robotics, smart retail, and automotive.",
    )
    add_header(
        s2,
        "Executive Summary",
        "Closing the Prototype-to-Production Chasm in Embedded AI",
        "AI teams innovate in Python, but production edge devices demand quantized NPU models and deterministic C++.",
        2,
        TOTAL,
    )

    add_card(
        s2, 0.55, 1.65, 5.95, 3.65,
        fill_rgb=BG_CARD, border_rgb=CYAN,
        tag="The Commercial Thesis", tag_rgb=CYAN,
        title="Why Now: Edge Silicon Is Cheap, Porting Software Is Expensive",
        bullets=[
            ("Proliferation of Edge NPUs:", "Hailo-8/10, Jetson Orin, Qualcomm QNN, TI TDA4/TIDL, and RK3588 deliver 10–100+ TOPS at <15W—making edge AI economically viable everywhere."),
            ("Severe Engineering Bottleneck:", "Rare cross-disciplinary engineers (ML quantization + NPU compilers + embedded C++17/NEON) cost $200k+/yr and take 3–6 months per product port."),
            ("Two-Step Friction:", "First, naive quantization destroys detector accuracy. Second, the entire surrounding Python app (camera, preproc, NMS, tracker, business rules) must be rewritten in C++."),
            ("QaaS Engine Advantage:", "Automates surgical quantization today with verified COCO accuracy, and extends the same golden-parity engine to port full Python apps to native C++."),
        ],
        bullet_size=11.0,
    )

    # Right column: 4 impact metrics + ideal customer profile
    add_kpi_card(s2, 6.72, 1.65, 2.95, 1.45, "3–6 Mo → 2–4 Wk", "Compression of prototype-to-edge delivery cycle", EMERALD, BG_EMERALD)
    add_kpi_card(s2, 9.83, 1.65, 2.95, 1.45, "2.5× – 3.15×", "Verified ONNX model footprint reduction (near-FP32 mAP)", CYAN, BG_CYAN)
    add_kpi_card(s2, 6.72, 3.25, 2.95, 1.45, "10× Lower RAM", "Target footprint moving from Python stack to native C++17", VIOLET, BG_VIOLET)
    add_kpi_card(s2, 9.83, 3.25, 2.95, 1.45, "0 Lock-In", "Single hardware-agnostic workflow across NPU vendors", AMBER, BG_AMBER)

    add_card(
        s2, 6.72, 4.85, 6.06, 1.95,
        fill_rgb=BG_CARD_ALT, border_rgb=BORDER_SUBTLE,
        tag="Ideal Customer Profile (ICP)", tag_rgb=EMERALD,
        title="Who Buys QaaS Engine",
        bullets=[
            ("Mid-Market & Enterprise OEMs:", "Building smart cameras, factory vision, AMRs, drones, or medical edge devices with Python ML teams."),
            ("NPU & SOM Vendors:", "Seeking turnkey onboarding accelerators so customers reach production FPS and accuracy faster on their silicon."),
        ],
        bullet_size=10.8, bullet_color=EMERALD,
    )

    add_banner(
        s2, 0.55, 5.5, 5.95, 1.3,
        "Core Positioning:",
        "We don't just quantize ONNX weights—we provide the auditable engineering bridge from a working Python AI repo to a ship-ready, parity-verified Embedded C++ product.",
        accent=EMERALD, fill_rgb=BG_EMERALD,
    )

    # =======================================================================
    # SLIDE 3: PROBLEM DEEP-DIVE
    # =======================================================================
    s3 = new_slide(
        prs,
        "Walk through the three technical failure modes with real data we observed empirically: "
        "(1) Naive INT8 YOLO drops to 0.000 mAP50; YOLO11n attention layer hits 5.97e10 bias-scale ratio; "
        "(2) Multi-silicon vendor SDKs fragment opsets and precision support; "
        "(3) The Python Wall blocks real-time embedded deployment.",
    )
    add_header(
        s3,
        "Problem Deep-Dive",
        "Three Technical Failure Modes Blocking Embedded AI Deployment",
        "Every edge AI rollout hits the same accuracy, silicon fragmentation, and Python runtime walls.",
        3,
        TOTAL,
    )

    add_card(
        s3, 0.55, 1.65, 3.92, 4.35,
        fill_rgb=BG_ROSE, border_rgb=ROSE,
        tag="Failure Mode 01 · Model Accuracy", tag_rgb=ROSE_LT,
        title="Silent Quantization Collapse",
        body_text="Black-box PTQ breaks modern object detectors and attention architectures:",
        bullets=[
            ("Decode Tail Wipeout:", "Quantizing post-Conv DFL/Sigmoid tails collapsed YOLOv8n/YOLO11n to 0.000 mAP50."),
            ("Dead-Channel Explosions:", "YOLO11n attention qkv Conv exhibits a 5.97×10¹⁰ bias-to-scale ratio, wrecking INT8 scales."),
            ("Sparse Logit Clamping:", "Standard p99.9 percentile clipping cuts <0.05% positive YOLO logits to 0.0, costing 2 pts mAP50."),
            ("Fusion-Breaking Policies:", "Excluding fused activations (Relu/SiLU) breaks Conv+Act fusion and worsens latency."),
        ],
        bullet_size=10.8, bullet_color=ROSE_LT,
    )

    add_card(
        s3, 4.70, 1.65, 3.92, 4.35,
        fill_rgb=BG_AMBER, border_rgb=AMBER,
        tag="Failure Mode 02 · Silicon Lock-In", tag_rgb=AMBER_LT,
        title="Fragmented NPU Toolchains",
        body_text="Every chip vendor forces a proprietary compiler, opset, and precision dialect:",
        bullets=[
            ("5+ Incompatible SDKs:", "Hailo DFC, NVIDIA TensorRT, Qualcomm QNN, TI TIDL, and Rockchip RKNN share no common diagnostic workflow."),
            ("Precision Asymmetry:", "Premium NPUs run A16W8 (opset 21 QUInt16), while cost-optimized edge chips only support pure INT8 (A8W8)."),
            ("BOM Re-Port Penalty:", "Supply-chain or BOM chip swaps force teams to restart calibration, layer tuning, and QA from scratch."),
            ("No Split Governance:", "Vendor scripts rarely enforce calibration/test separation—masking overfitting until field failure."),
        ],
        bullet_size=10.8, bullet_color=AMBER_LT,
    )

    add_card(
        s3, 8.85, 1.65, 3.93, 4.35,
        fill_rgb=BG_VIOLET, border_rgb=VIOLET,
        tag="Failure Mode 03 · Application Runtime", tag_rgb=VIOLET_LT,
        title="The 'Python Wall' on Edge",
        body_text="Porting the ONNX model leaves 70% of the edge application stuck in Python:",
        bullets=[
            ("Memory Bloat:", "Python + PyTorch/OpenCV/NumPy stacks consume 500 MB–2 GB RAM, disqualifying sub-$50 BOM hardware."),
            ("Non-Deterministic p99:", "Python GIL contention and garbage-collection pauses break real-time robotics and industrial timing."),
            ("Manual C++ Rewrite Risk:", "Hand-porting letterbox, NMS, trackers, and state machines takes months and introduces silent numerical drift."),
            ("Ops & Security Fragility:", "Shipping Python virtualenvs to factory floors or vehicles increases attack surface and boot times."),
        ],
        bullet_size=10.8, bullet_color=VIOLET_LT,
    )

    add_banner(
        s3, 0.55, 6.18, 12.23, 0.72,
        "Market Gap:",
        "No existing tool combines hardware-agnostic quantization diagnostics, dual A16W8 / pure-A8W8 accuracy optimization, AND parity-verified Python-to-C++ full application porting.",
        accent=CYAN, fill_rgb=BG_CYAN,
    )

    # =======================================================================
    # SLIDE 4: TWO-PILLAR SOLUTION
    # =======================================================================
    s4 = new_slide(
        prs,
        "Clearly delineate Pillar 1 (live, tested, verified on COCO val2017 today) and Pillar 2 "
        "(our strategic extension to full Python-to-C++ embedded application porting). Emphasize that "
        "both pillars share the same contract-first numerical parity verification philosophy.",
    )
    add_header(
        s4,
        "Platform Vision",
        "QaaS Engine: Two-Pillar Embedded Deep Learning & C++ Porting Suite",
        "Start with proven hardware-agnostic quantization today; scale seamlessly to complete native C++ embedded applications.",
        4,
        TOTAL,
    )

    add_card(
        s4, 0.55, 1.65, 5.98, 4.45,
        fill_rgb=BG_EMERALD, border_rgb=EMERALD, border_pt=1.5,
        tag="Pillar 1 · Production Ready Today (42/42 Contract Tests Passing)", tag_rgb=EMERALD_LT,
        title="QaaS Core — Deep Learning Quantization & Diagnostics",
        body_text="Automated pre-compilation, sensitivity analysis, and multi-NPU export readiness:",
        bullets=[
            ("ONNX Graph & Risk Audit:", "Validates opsets, dynamic axes, initializer sizes, and risky ops (Einsum, GridSample, NMS, Resize)."),
            ("Deterministic Stratified Calibration:", "Brightness × density × class bucketing, 64-bit dHash dedup, SHA-256 manifest & split hygiene."),
            ("Topology-Safe QDQ Sensitivity:", "Single-pass float64 NMSE/SQNR, YOLO Box vs. Class breakdown, and automatic weight/bias outlier scan."),
            ("Two-Stage Pareto Optimizer:", "Sweeps A8W8, A8W8 p99.99 Safe, and A16W8 + semantic block exclusions (cv3, attn, SiLU) with rollback."),
            ("Isolated NPU IPC Bridges:", "Subprocess worker boundary (Hailo DFC contract v1.0 built) keeps core engine 100% vendor-clean."),
        ],
        bullet_size=10.8, bullet_color=EMERALD_LT,
    )

    add_card(
        s4, 6.80, 1.65, 5.98, 4.45,
        fill_rgb=BG_VIOLET, border_rgb=VIOLET, border_pt=1.5,
        tag="Pillar 2 · Strategic Extension (AppPort C++ Suite)", tag_rgb=VIOLET_LT,
        title="QaaS AppPort — Full Python-to-C++ Embedded Porting",
        body_text="Extends QaaS from neural weights to translating and verifying the entire Python edge app:",
        bullets=[
            ("Full-Pipeline Decomposition:", "Analyzes Python AST, NumPy/OpenCV kernels, inference calls, post-processing, and business state machines."),
            ("Idiomatic Modern C++17/20 Synthesis:", "Maps vision primitives to pre-verified ARM NEON/AVX kernels and generates readable, RAII C++ app glue."),
            ("Zero-Copy Edge Runtime:", "Direct bindings to V4L2/GStreamer DMA ring buffers and native NPU C++ APIs (ORT C++, HailoRT, TRT, QNN)."),
            ("Golden Numerical Parity Gate:", "Reuses QaaS tensor-drift & mAP harness to prove Python Reference == Native C++ Binary frame-by-frame."),
            ("Embedded Packaging & HIL Telemetry:", "Emits CMake / Yocto / ROS2 build bundles with p50/p95/p99 latency and peak RSS regression gates."),
        ],
        bullet_size=10.8, bullet_color=VIOLET_LT,
    )

    add_banner(
        s4, 0.55, 6.26, 12.23, 0.65,
        "Shared Moat:",
        "Contract-first Golden Parity Verification — whether quantizing FP32 → INT8 or porting Python → C++, every transformation is mathematically audited before touching hardware.",
        accent=CYAN, fill_rgb=BG_CYAN,
    )

    # =======================================================================
    # SLIDE 5: INSIDE QaaS CORE (5-STAGE PIPELINE ARCHITECTURE)
    # =======================================================================
    s5 = new_slide(
        prs,
        "Walk technical buyers through the exact 5-stage pipeline running in qaas_engine today, "
        "including CLI commands and generated audit artifacts. Emphasize zero vendor dependencies "
        "in qaas/quant/ and constant-RAM streaming calibration for low-memory CI/edge hosts.",
    )
    add_header(
        s5,
        "Core Architecture",
        "Inside QaaS Core: Auditable 5-Stage Quantization Pipeline",
        "Every stage runs deterministically on CPU ONNX Runtime and emits machine-readable JSON & Markdown audit trails.",
        5,
        TOTAL,
    )

    stages = [
        (
            "STAGE 01", "ONNX Audit", CYAN, BG_CYAN,
            ["Opset & IR validation", "Shape & dynamic axes", "Risky-op flagging", "Weight/bias outlier scan", "CLI: qaas analyze"],
        ),
        (
            "STAGE 02", "Stratified Calib", CYAN, BG_CYAN,
            ["Brightness × density", "Category coverage", "64-bit dHash dedup", "Streaming O(bins) hist", "SHA-256 manifest"],
        ),
        (
            "STAGE 03", "QDQ Sensitivity", EMERALD, BG_EMERALD,
            ["3-tier Q/DQ tracing", "float64 NMSE & SQNR", "Box vs. Class split", "Fusion-safe producer", "sensitivity_rows.json"],
        ),
        (
            "STAGE 04", "2-Stage Optimizer", EMERALD, BG_EMERALD,
            ["A8W8 / p99.99 / A16W8", "Semantic block groups", "cv3 / attn / SiLU sets", "Patience & rollback", "CLI: qaas optimize"],
        ),
        (
            "STAGE 05", "Verify & Export", VIOLET, BG_VIOLET,
            ["Held-out COCO mAP", "Thread-pinned p50/p99", "Hailo DFC IPC v1.0", "Multi-NPU ready export", "C++ Parity Handoff"],
        ),
    ]

    sx = 0.55
    box_w = 2.18
    for i, (st_tag, st_title, col, bg, items) in enumerate(stages):
        add_card(
            s5, sx, 1.65, box_w, 3.05,
            fill_rgb=bg, border_rgb=col, border_pt=1.25,
            tag=st_tag, tag_rgb=col,
            title=st_title, title_size=13.5,
            bullets=items, bullet_size=10.3, bullet_color=col,
        )
        if i < len(stages) - 1:
            add_arrow(s5, sx + box_w + 0.04, 3.05, 0.24, 0.22, col)
        sx += box_w + 0.33

    # Bottom artifact inventory table
    add_styled_table(
        s5, 0.55, 4.92, 12.23, 1.98,
        headers=["Audit Artifact", "Producer Module", "Commercial & Engineering Value"],
        rows=[
            ["calib_manifest.json + calib_sha256.txt", "scripts/sample_calib.py", "Cryptographic calibration provenance; enforces zero data leakage into evaluation splits"],
            ["sensitivity_rows.json + diagnostics.json", "qaas/quant/sensitivity.py", "Per-tensor float64 NMSE/SQNR, topology linearity flags & YOLO Box/Class head breakdown"],
            ["policy_best.json + optimization_report.md", "qaas/quant/optimizer.py", "Pareto recipe comparison, detected outliers, block exclusions & revert-on-regression log"],
            ["model_best.onnx + eval_map.json", "qaas/cli.py + eval_coco_map.py", "Ship-ready QDQ ONNX artifact paired with reproducible held-out COCO mAP50 / mAP50-95"],
        ],
        col_widths=[3.25, 2.55, 6.43],
        font_size=9.8,
    )

    # =======================================================================
    # SLIDE 6: VERIFIED COCO VAL2017 BENCHMARKS (NATIVE CHART + TABLE)
    # =======================================================================
    s6 = new_slide(
        prs,
        "Data slide with a native editable PowerPoint chart and full verified metrics table. "
        "Every number comes from 500 strictly held-out COCO val2017 images (seed=42, excluding 64 calib IDs). "
        "Point out both the A16W8 near-lossless result (99.97% / 99.51%) and the pure-A8W8 p99.99 Safe gain.",
    )
    add_header(
        s6,
        "Verified Accuracy Benchmarks",
        "Proven COCO val2017 Accuracy Across Both A16W8 & Pure-A8W8 Targets",
        "Evaluated on 500 strictly held-out COCO val2017 images (seed=42, excluding all 64 calibration IDs; CPU ONNX Runtime).",
        6,
        TOTAL,
    )

    # Native Editable PowerPoint Bar Chart (Left)
    chart_data = CategoryChartData()
    chart_data.categories = [
        "YOLOv8n FP32",
        "YOLOv8n A8W8 MinMax",
        "YOLOv8n A8W8 p99.99 Safe",
        "YOLOv8n v2 A16W8",
        "YOLO11n FP32",
        "YOLO11n A8W8 MinMax",
        "YOLO11n A8W8 p99.99 Safe",
        "YOLO11n v2 A16W8",
    ]
    chart_data.add_series("mAP50", (0.53229, 0.48835, 0.49279, 0.53215, 0.57273, 0.49439, 0.50311, 0.56995))
    chart_data.add_series("mAP50-95", (0.38734, 0.34613, 0.35336, 0.38611, 0.41958, 0.34894, 0.35781, 0.41608))

    chart_bg = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.62), Inches(6.05), Inches(5.25))
    chart_bg.adjustments[0] = 0.03
    chart_bg.fill.solid()
    chart_bg.fill.fore_color.rgb = BG_CARD
    chart_bg.line.color.rgb = BORDER_SUBTLE

    chart_shape = s6.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.68), Inches(1.75), Inches(5.80), Inches(5.00), chart_data
    )
    chart = chart_shape.chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.TOP
    chart.legend.include_in_layout = False
    chart.legend.font.size = Pt(10)
    chart.legend.font.color.rgb = TEXT_MAIN
    chart.has_title = True
    chart.chart_title.text_frame.text = "Held-Out COCO val2017 mAP (500 Images)"
    chart.chart_title.text_frame.paragraphs[0].font.size = Pt(12)
    chart.chart_title.text_frame.paragraphs[0].font.bold = True
    chart.chart_title.text_frame.paragraphs[0].font.color.rgb = WHITE

    plot = chart.plots[0]
    plot.gap_width = 85
    plot.series[0].format.fill.solid()
    plot.series[0].format.fill.fore_color.rgb = CYAN
    plot.series[1].format.fill.solid()
    plot.series[1].format.fill.fore_color.rgb = EMERALD

    val_axis = chart.value_axis
    val_axis.minimum_scale = 0.0
    val_axis.maximum_scale = 0.65
    val_axis.tick_labels.font.size = Pt(9)
    val_axis.tick_labels.font.color.rgb = TEXT_MUTED
    val_axis.major_gridlines.format.line.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    cat_axis = chart.category_axis
    cat_axis.tick_labels.font.size = Pt(9)
    cat_axis.tick_labels.font.color.rgb = TEXT_MAIN
    cat_axis.reverse_order = True

    # Right side: Detailed Metrics Table + Takeaways
    add_styled_table(
        s6, 6.78, 1.62, 6.00, 3.68,
        headers=["Model & Recipe", "mAP50", "mAP50-95", "Size", "Box / Cls SQNR"],
        rows=[
            ["YOLOv8n FP32 Ref", "0.53229", "0.38734", "12.23 MB", "—"],
            ["YOLOv8n Naive INT8", "0.00000", "0.00000", "3.43 MB", "26.8 / 0.0 dB"],
            ["YOLOv8n A8W8 MinMax", "0.48835", "0.34613", "3.50 MB", "28.9 / 13.2 dB"],
            ["YOLOv8n A8W8 p99.99 Safe", "0.49279", "0.35336", "3.50 MB", "32.2 / 12.9 dB"],
            ["YOLOv8n v2 A16W8 + cv3", "0.53215", "0.38611", "4.94 MB", "38.9 / 25.3 dB"],
            ["YOLO11n FP32 Ref", "0.57273", "0.41958", "10.24 MB", "—"],
            ["YOLO11n A8W8 MinMax", "0.49439", "0.34894", "3.15 MB", "27.8 / 13.9 dB"],
            ["YOLO11n A8W8 p99.99 Safe", "0.50311", "0.35781", "3.15 MB", "28.8 / 16.2 dB"],
            ["YOLO11n v2 A16W8 + attn", "0.56995", "0.41608", "3.26 MB", "40.3 / 21.7 dB"],
        ],
        col_widths=[2.12, 0.85, 0.92, 0.85, 1.26],
        right_align_cols={1, 2, 3},
        row_highlights={
            1: (BG_ROSE, ROSE_LT),
            3: (BG_AMBER, AMBER_LT),
            4: (BG_EMERALD, EMERALD_LT),
            7: (BG_AMBER, AMBER_LT),
            8: (BG_EMERALD, EMERALD_LT),
        },
        font_size=9.2,
    )

    add_card(
        s6, 6.78, 5.44, 6.00, 1.43,
        fill_rgb=BG_EMERALD, border_rgb=EMERALD,
        tag="Commercial Takeaway", tag_rgb=EMERALD_LT,
        bullets=[
            ("A16W8 NPUs:", "99.97% (YOLOv8n) & 99.51% (YOLO11n) FP32 mAP50 retained at 2.48×–3.15× smaller model footprint."),
            ("Pure-INT8 (A8W8) NPUs:", "+0.44 to +0.87 pts mAP50 & +0.72 to +0.89 pts mAP50-95 over MinMax at identical 3.15–3.50 MB size."),
        ],
        bullet_size=10.3, bullet_color=EMERALD_LT,
    )

    # =======================================================================
    # SLIDE 7: DEEP-TECH MOAT (PURE A8W8 DISCOVERY + OUTLIER GUARD)
    # =======================================================================
    s7 = new_slide(
        prs,
        "Deep-tech credibility slide for CTOs and ML architects. Walk through our real empirical "
        "breakthrough comparing global p99.9 vs p99.99 Safe on pure A8W8, plus automatic detection "
        "of YOLO11n's 5.97e10 attention weight/bias outlier and fusion-safe policy resolution.",
    )
    add_header(
        s7,
        "Technical Moat",
        "Diagnostic Quantization Intelligence: Why QaaS Outperforms Black-Box PTQ",
        "Root-cause layer diagnostics replace weeks of trial-and-error across both A16W8 and pure-INT8 (A8W8) silicon.",
        7,
        TOTAL,
    )

    add_card(
        s7, 0.55, 1.65, 6.02, 3.35,
        fill_rgb=BG_AMBER, border_rgb=AMBER, border_pt=1.3,
        tag="Breakthrough 01 · Pure-INT8 (A8W8) NPUs", tag_rgb=AMBER_LT,
        title="Safe-Tail p99.99 Clipping (Zero Extra FP32 Layers)",
        bullets=[
            ("Why Naive p99.9 Fails:", "Across all three YOLO cv3.*.2 classification heads, <0.05% of anchor×class logits are positive (>0.0). Global p99.9 clamped upper bounds from +2.17…+3.73 down to 0.0—degrading mAP50 by 1.9–2.1 pts."),
            ("Attention Softmax Clipping:", "On YOLO11n, global p99.9 also crushed attn/Softmax from [0, 0.864] to [0, 0.116] (7.4× clip)."),
            ("Surgical QaaS Solution:", "a8w8_p9999_safe uses 4096-bin 99.99% clipping on backbone/neck while preserving exact Pass-1 MinMax bounds on sparse cv3, Softmax & /attn/ tensors."),
            ("Measured Gain:", "Cuts mAP50-95 loss by 12.6%–17.5% vs. MinMax with zero size or FP32 overhead."),
        ],
        bullet_size=10.5, bullet_color=AMBER_LT,
    )

    add_card(
        s7, 6.76, 1.65, 6.02, 3.35,
        fill_rgb=BG_CYAN, border_rgb=CYAN, border_pt=1.3,
        tag="Breakthrough 02 · Attention & Block Grouping", tag_rgb=CYAN,
        title="Weight/Bias Outlier Detection & Semantic Blocks",
        bullets=[
            ("Automatic Outlier Scan:", "detect_weight_bias_outliers() mirrors ORT bias-scale heuristics and automatically flagged YOLO11n's /model.10/m/m.0/attn/qkv/conv/Conv at ratio 5.97×10¹⁰."),
            ("Coherent Block Exclusions:", "Instead of isolating single nodes (which breaks adjacent Q/DQ scale alignment), Stage 3 excludes coherent blocks: cls_head_cv3, */attn, and SiLU triplets."),
            ("Fusion-Safe Producer Mapping:", "Resolves quant_producer_node so fused activations (Conv+Relu/SiLU) exclude the compute op instead of shattering graph fusion."),
            ("Revert-on-Regression:", "Every candidate block is validated against end-to-end composite drift with patience=3 rollback."),
        ],
        bullet_size=10.5, bullet_color=CYAN,
    )

    # Bottom A8W8 ablation mini-table
    add_styled_table(
        s7, 0.55, 5.18, 12.23, 1.72,
        headers=["Pure-A8W8 Ablation (YOLOv8n / YOLO11n)", "YOLOv8n mAP50", "YOLOv8n mAP50-95", "YOLO11n mAP50", "YOLO11n mAP50-95", "Key Takeaway"],
        rows=[
            ["a8w8_minmax PTQ (Baseline)", "0.48835", "0.34613", "0.49439", "0.34894", "Solid pure-INT8 baseline, wide activation scales"],
            ["a8w8_p999 PTQ (Global Clip)", "0.46965 (-1.87)", "0.32995 (-1.62)", "0.47305 (-2.13)", "0.32496 (-2.40)", "Clips positive cv3 logits to 0.0 & Softmax 7.4×"],
            ["a8w8_p9999_safe PTQ (QaaS)", "0.49279 (+0.44)", "0.35336 (+0.72)", "0.50311 (+0.87)", "0.35781 (+0.89)", "Best pure-INT8 accuracy at identical 3.50 / 3.15 MB"],
        ],
        col_widths=[2.75, 1.38, 1.52, 1.38, 1.52, 3.68],
        right_align_cols={1, 2, 3, 4},
        row_highlights={
            1: (BG_ROSE, ROSE_LT),
            2: (BG_EMERALD, EMERALD_LT),
        },
        font_size=9.5,
    )

    # =======================================================================
    # SLIDE 8: LATENCY, FOOTPRINT & ENGINEERING GOVERNANCE
    # =======================================================================
    s8 = new_slide(
        prs,
        "Highlight operational readiness: real CPU latency & footprint numbers, 4 GB RAM constant-memory "
        "calibration (critical for CI runners and edge workstations), strict split hygiene, and 42 automated tests.",
    )
    add_header(
        s8,
        "Performance & Governance",
        "Footprint Reduction, Latency Telemetry & Enterprise QA Governance",
        "Built for repeatable CI/CD pipelines, low-RAM engineering hosts, and regulated customer handoffs.",
        8,
        TOTAL,
    )

    add_styled_table(
        s8, 0.55, 1.65, 7.15, 2.75,
        headers=["Model", "FP32 Size → Quant Size", "Compression", "CPU ORT p50 (FP32 → INT8)", "Accuracy Status"],
        rows=[
            ["YOLOv8n (v2 A16W8)", "12.23 MB → 4.94 MB", "2.48× smaller", "110.4 ms → 62.4 ms*", "99.97% FP32 mAP50"],
            ["YOLOv8n (A8W8 Safe)", "12.23 MB → 3.50 MB", "3.50× smaller", "110.4 ms → 62.4 ms*", "+0.72 AP vs MinMax"],
            ["YOLO11n (v2 A16W8)", "10.24 MB → 3.26 MB", "3.15× smaller", "77.2 ms → 54.4 ms*", "99.51% FP32 mAP50"],
            ["YOLO11n (A8W8 Safe)", "10.24 MB → 3.15 MB", "3.25× smaller", "77.2 ms → 54.4 ms*", "+0.89 AP vs MinMax"],
        ],
        col_widths=[1.75, 1.65, 1.05, 1.55, 1.15],
        row_highlights={0: (BG_EMERALD, EMERALD_LT), 2: (BG_EMERALD, EMERALD_LT)},
        font_size=9.5,
    )

    # Footnote for table
    fn = s8.shapes.add_textbox(Inches(0.55), Inches(4.44), Inches(7.15), Inches(0.32))
    fnp = fn.text_frame.paragraphs[0]
    fnr = fnp.add_run()
    fnr.text = "*Measured on 4-thread CPU ORT (WSL2 baseline, runs/yolov8n_real & runs/yolo11n_real); dedicated NPUs deliver 5–30× higher speedup."
    fnr.font.name = FONT_MAIN
    fnr.font.size = Pt(8.8)
    fnr.font.italic = True
    fnr.font.color.rgb = TEXT_DIM

    # Right column: Governance cards
    add_card(
        s8, 7.92, 1.65, 4.86, 2.48,
        fill_rgb=BG_CARD, border_rgb=CYAN,
        tag="Enterprise QA Rigor", tag_rgb=CYAN,
        title="Audit-Ready Reproducibility",
        bullets=[
            ("Cryptographic Provenance:", "calib_manifest.json + calib_sha256.txt lock exact calibration images; eval_coco_map.py strictly excludes them."),
            ("Full Distribution Telemetry:", "Reports min, mean, std, p50, p95, p99, IQR, ORT/ONNX versions, and thread counts in schema v0.2 JSON."),
            ("42 Automated Contract Tests:", "Verifies topology linearity, multi-hop QDQ tracing, fusion safety, streaming headers, and Hailo IPC round-trips."),
        ],
        bullet_size=10.3,
    )

    add_card(
        s8, 7.92, 4.28, 4.86, 2.58,
        fill_rgb=BG_CARD_ALT, border_rgb=EMERALD,
        tag="Systems Engineering", tag_rgb=EMERALD_LT,
        title="Engineered for Real Constraints",
        bullets=[
            ("Constant-Memory Calibration:", "Two-pass streaming histograms use O(num_bins) RAM—running 640×640 models cleanly on 4 GB WSL2/CI VMs."),
            ("Zero Temp Leakage:", "Unique per-run scratch directories cleaned in finally blocks; safe for concurrent CI jobs."),
            ("Clean Subprocess Isolation:", "Heavy vendor SDKs (Hailo DFC, QNN, TIDL) run in separate venvs behind versioned JSON IPC contracts."),
        ],
        bullet_size=10.3, bullet_color=EMERALD_LT,
    )

    # Bottom-left highlight card
    add_card(
        s8, 0.55, 4.84, 7.15, 2.02,
        fill_rgb=BG_CYAN, border_rgb=CYAN,
        tag="Opset & Target Portability Note", tag_rgb=CYAN,
        title="Transparent Hardware Trade-Off Guidance",
        bullets=[
            ("A16W8 (QUInt16/QInt8):", "ORT auto-upgrades opset 17 → 21; ideal for Hailo a16_w8, Qualcomm QNN, TI TIDL, and TensorRT targets supporting 16-bit activations."),
            ("Pure A8W8 (QUInt8/QInt8):", "Stays standard INT8 across opset 17+ NPUs; use --no-include-a16w8 with a8w8_p9999_safe for maximum pure-INT8 accuracy."),
        ],
        bullet_size=10.4,
    )

    # =======================================================================
    # SLIDE 9: STRATEGIC EXPANSION — FULL PYTHON -> C++ STACK TRANSFORMATION
    # =======================================================================
    s9 = new_slide(
        prs,
        "Pivot to the major platform expansion: porting the ENTIRE Python-based deep-learning "
        "application to native embedded C++17/20. Contrast the fragile Python prototype stack "
        "against the zero-copy, deterministic C++ embedded architecture.",
    )
    add_header(
        s9,
        "Strategic Expansion · Python → C++",
        "Beyond Model Weights: Full Python-to-C++ Embedded Application Porting",
        "Turning complete Python vision & AI repositories into zero-GIL, single-binary C++17/20 edge deployments.",
        9,
        TOTAL,
    )

    # Top Band Label: Python Prototype
    add_banner(
        s9, 0.55, 1.62, 12.23, 0.42,
        "BEFORE · PYTHON PROTOTYPE STACK:",
        "High RAM (500 MB–2 GB) · GIL contention · GC latency spikes · Fragile pip/conda dependencies · Unshippable on RTOS / small Linux SOMs",
        accent=ROSE, fill_rgb=BG_ROSE,
    )

    py_blocks = [
        ("1. Video / Sensor I/O", ["cv2.VideoCapture / PIL", "CPU frame copies", "GIL-bound threads"]),
        ("2. NumPy Pre-Proc", ["Letterbox & resize", "RGB & HWC→CHW", "Temp heap allocs"]),
        ("3. Python DL Runtime", ["PyTorch / ORT-Python", "FP32 or naive PTQ", "High runtime overhead"]),
        ("4. Post-Proc & Logic", ["Python NMS & decode", "Tracker & alert rules", "Slow loops & GC pauses"]),
        ("5. Edge Footprint", ["500 MB – 2 GB RAM", "3–10s cold startup", "Unbounded p99 jitter"]),
    ]
    px = 0.55
    for i, (t, bl) in enumerate(py_blocks):
        add_card(
            s9, px, 2.12, 2.18, 1.52,
            fill_rgb=BG_CARD, border_rgb=ROSE,
            title=t, title_size=11.5, bullets=bl, bullet_size=9.8, bullet_color=ROSE_LT,
        )
        if i < 4:
            add_arrow(s9, px + 2.22, 2.78, 0.24, 0.20, ROSE)
        px += 2.51

    # Transformation Bridge Banner
    add_banner(
        s9, 1.35, 3.82, 10.63, 0.48,
        "▼  QaaS AppPort Engine:",
        "Automated Quantization (A16W8 / A8W8 Safe)  +  Python → C++17 Synthesis  +  Golden Numerical Parity Verification  ▼",
        accent=CYAN, fill_rgb=BG_CYAN,
    )

    # Bottom Band Label: Native C++ Embedded
    add_banner(
        s9, 0.55, 4.46, 12.23, 0.42,
        "AFTER · QaaS-PORTED NATIVE C++17/20 STACK:",
        "Zero-GIL · Pre-allocated arena memory · Deterministic real-time p99 · Native NPU C++ SDKs · Single auditable binary",
        accent=EMERALD, fill_rgb=BG_EMERALD,
    )

    cpp_blocks = [
        ("1. Zero-Copy Ingest", ["V4L2 / GStreamer DMA", "Lock-free ring buffer", "Multi-camera C++ threads"]),
        ("2. SIMD C++ Kernels", ["ARM NEON / AVX2 ops", "Fused letterbox + norm", "Zero malloc in hot loop"]),
        ("3. Native NPU C++ API", ["HailoRT / TRT / QNN", "ORT C++ / TIDL / RKNN", "QaaS verified QDQ/HEF"]),
        ("4. Native C++17 App", ["Fast DFL & class NMS", "ByteTrack / Kalman C++", "ROS2 / CAN / MQTT / gRPC"]),
        ("5. Edge Outcome", ["< 50 MB target RSS", "< 200 ms cold boot", "Golden parity verified"]),
    ]
    cx = 0.55
    for i, (t, bl) in enumerate(cpp_blocks):
        add_card(
            s9, cx, 4.96, 2.18, 1.85,
            fill_rgb=BG_EMERALD, border_rgb=EMERALD,
            title=t, title_size=11.5, bullets=bl, bullet_size=9.8, bullet_color=EMERALD_LT,
        )
        if i < 4:
            add_arrow(s9, cx + 2.22, 5.78, 0.24, 0.20, EMERALD)
        cx += 2.51

    # =======================================================================
    # SLIDE 10: HOW PYTHON-TO-C++ PORTING WORKS (4-STAGE ENGINE)
    # =======================================================================
    s10 = new_slide(
        prs,
        "Explain the disciplined engineering behind Python-to-C++ porting. Avoid 'magic AI transpiler' "
        "hype: show the 4-stage pipeline combining AST/runtime profiling, pre-verified SIMD vision "
        "kernels, clean RAII C++17 synthesis, and our Golden Numerical Parity Harness.",
    )
    add_header(
        s10,
        "Python → C++ Porting Architecture",
        "Contract-First Python-to-C++ Porting With Automated Golden Parity",
        "Extending QaaS Engine's rigorous tensor-verification methodology from neural networks to complete applications.",
        10,
        TOTAL,
    )

    port_stages = [
        (
            "STEP 01 · ANALYZE", "App Profiling & Partitioning", CYAN, BG_CYAN,
            [
                ("AST & Call-Graph Scan:", "Traces Python entrypoints, OpenCV/NumPy/PIL ops, and ONNX/PyTorch model boundaries."),
                ("Hotspot & Memory Audit:", "Identifies frame-rate bottlenecks, temporary allocations, and dynamic typing hazards."),
                ("Porting Contract Spec:", "Outputs typed I/O schemas (FrameIn, TensorBuf, DetectionsOut, AppEvents)."),
            ],
        ),
        (
            "STEP 02 · SYNTHESIZE", "C++17 Code & Kernel Mapping", EMERALD, BG_EMERALD,
            [
                ("Verified Kernel Library:", "Maps letterbox, color space, DFL decode, NMS, and trackers to hand-tuned NEON/AVX C++."),
                ("Idiomatic C++17 Glue:", "Generates clean RAII classes, span views, and zero-copy pipelines engineers can maintain."),
                ("Unified Backend API:", "Binds ORT C++, HailoRT, TensorRT, or QNN behind one swappable InferenceSession interface."),
            ],
        ),
        (
            "STEP 03 · VERIFY", "Golden Numerical Parity", VIOLET, BG_VIOLET,
            [
                ("Reference Capture:", "Records golden tensors, decoded boxes, class scores, track IDs & alerts from Python app."),
                ("Frame-by-Frame Diff:", "Runs identical test videos/images through the compiled C++17 binary."),
                ("Automated Pass Gates:", "Enforces SQNR/NMSE, box IoU >= 0.99, and end-to-end mAP delta tolerances in CI."),
            ],
        ),
        (
            "STEP 04 · PACKAGE", "Cross-Compile & HIL Gates", AMBER, BG_AMBER,
            [
                ("Embedded Build Kits:", "Generates CMake, Yocto/BitBake recipes, ROS2 C++ packages, and cross-compile toolchains."),
                ("Target Silicon Profiling:", "Measures p50/p95/p99 end-to-end latency, peak RSS, CPU/NPU load, and FPS/watt on board."),
                ("Release Sign-Off:", "Produces customer-ready binary + source + parity report suitable for OEM & ISO audits."),
            ],
        ),
    ]

    px = 0.55
    pw = 2.86
    for i, (tg, tt, col, bg, bl) in enumerate(port_stages):
        add_card(
            s10, px, 1.65, pw, 4.45,
            fill_rgb=bg, border_rgb=col, border_pt=1.25,
            tag=tg, tag_rgb=col,
            title=tt, title_size=13.5,
            bullets=bl, bullet_size=10.3, bullet_color=col,
        )
        if i < 3:
            add_arrow(s10, px + pw + 0.03, 3.75, 0.20, 0.20, col)
        px += pw + 0.26

    add_banner(
        s10, 0.55, 6.26, 12.23, 0.65,
        "Ownership Promise:",
        "Customers receive clean, human-readable C++17/20 source code with unit tests and CMake targets—zero proprietary black-box runtime lock-in.",
        accent=EMERALD, fill_rgb=BG_EMERALD,
    )

    # =======================================================================
    # SLIDE 11: GENERATED C++ REFERENCE ARCHITECTURE & REAL-TIME BUDGET
    # =======================================================================
    s11 = new_slide(
        prs,
        "Give VP Engineering and Embedded Leads a concrete view of what a QaaS-ported C++ deliverable "
        "actually looks like: modular CMake project layout, zero-allocation hot loop, swappable NPU "
        "backends, and hard latency/memory engineering budgets.",
    )
    add_header(
        s11,
        "C++ Deliverable Blueprint",
        "Inside a QaaS-Ported Embedded C++17 Project",
        "Clean, modular C++ architecture engineered for deterministic latency, minimal RAM, and effortless hardware swaps.",
        11,
        TOTAL,
    )

    # Left: Code tree card
    tree_card = s11.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(1.65), Inches(5.35), Inches(5.20))
    tree_card.adjustments[0] = 0.03
    tree_card.fill.solid()
    tree_card.fill.fore_color.rgb = RGBColor(0x0B, 0x13, 0x24)
    tree_card.line.color.rgb = CYAN
    tree_card.line.width = Pt(1.2)

    ttf = tree_card.text_frame
    ttf.word_wrap = True
    ttf.margin_left = Inches(0.22)
    ttf.margin_top = Inches(0.18)

    p0 = ttf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "GENERATED EMBEDDED C++17 REPOSITORY LAYOUT"
    r0.font.name = FONT_MAIN
    r0.font.size = Pt(9.5)
    r0.font.bold = True
    r0.font.color.rgb = CYAN

    code_lines = [
        "",
        "customer_edge_app_cpp/",
        "├── CMakeLists.txt           # aarch64 / x86_64 cross-build",
        "├── include/qaas_rt/",
        "│   ├── arena_buffer.hpp     # Zero-malloc frame/tensor pool",
        "│   ├── inference_iface.hpp  # Unified NPU backend interface",
        "│   └── parity_logger.hpp    # Golden tensor dump & SHA-256",
        "├── src/",
        "│   ├── ingest/              # V4L2 / GStreamer / RTSP DMA",
        "│   ├── preproc/             # NEON/AVX letterbox & normalize",
        "│   ├── backends/            # ort_cpu | hailort | trt | qnn",
        "│   ├── postproc/            # DFL decode, NMS, ByteTrack C++",
        "│   └── app/                 # Ported business logic & I/O",
        "├── models/                  # QaaS model_best.onnx / .hef",
        "├── tests/",
        "│   └── golden_parity_test.cpp # Python vs C++ CI gate",
        "└── deploy/                  # systemd, Docker, ROS2, Yocto",
    ]
    for line in code_lines:
        p = ttf.add_paragraph()
        p.space_after = Pt(1.5)
        r = p.add_run()
        r.text = line
        r.font.name = FONT_MONO
        r.font.size = Pt(10.0)
        r.font.color.rgb = EMERALD_LT if "#" in line else TEXT_MAIN

    # Right: Real-time engineering pillars + target budget table
    add_card(
        s11, 6.12, 1.65, 6.66, 2.48,
        fill_rgb=BG_CARD, border_rgb=EMERALD,
        tag="Real-Time Systems Design", tag_rgb=EMERALD_LT,
        title="Engineered for Deterministic Embedded Execution",
        bullets=[
            ("Zero Hot-Loop Allocations:", "All input/output tensors and frame rings pre-allocated at startup via fixed memory arenas."),
            ("Pipelined Concurrency:", "Decoupled Ingest → Pre-proc → NPU Infer → Post-proc threads linked by bounded lock-free queues."),
            ("Swappable NPU Backends:", "Change from CPU ORT to Hailo-8, Jetson TensorRT, or QNN via a single CMake flag (-DQAAS_BACKEND=HAILO)."),
            ("Safety & Compliance Path:", "Modern C++17 (no exceptions in hot path, RAII ownership, clang-tidy/MISRA-aligned subset)."),
        ],
        bullet_size=10.4, bullet_color=EMERALD_LT,
    )

    add_styled_table(
        s11, 6.12, 4.30, 6.66, 2.55,
        headers=["Embedded KPI", "Typical Python App", "QaaS-Ported C++17 Target"],
        rows=[
            ["Peak Process RAM (RSS)", "600 MB – 2.0 GB", "< 30 – 60 MB (10–30× lower)"],
            ["Pre/Post-Proc Overhead (640p)", "12 – 35 ms (Python/NumPy)", "1 – 4 ms (ARM NEON / C++)"],
            ["Latency Tail Jitter (p99/p50)", "2.5× – 5× (GIL + GC)", "< 1.15× (deterministic real-time)"],
            ["Cold Start Time", "3 – 12 seconds", "< 200 ms (native binary)"],
            ["Numerical Accuracy vs Python", "Reference (100%)", "Verified parity (IoU/mAP gated)"],
        ],
        col_widths=[2.36, 1.90, 2.40],
        row_highlights={0: (BG_EMERALD, EMERALD_LT), 2: (BG_CYAN, CYAN), 4: (BG_VIOLET, VIOLET_LT)},
        font_size=9.8,
    )

    # =======================================================================
    # SLIDE 12: TARGET VERTICALS & MULTI-SILICON MATRIX
    # =======================================================================
    s12 = new_slide(
        prs,
        "Detail the four highest-willingness-to-pay verticals and our full multi-silicon matrix. "
        "Point out how QaaS handles both A16W8-capable NPUs (Hailo, QNN, TIDL, TRT) and INT8-only "
        "chips (RKNN, low-cost MCUs/NPUs) from one hardware-agnostic codebase.",
    )
    add_header(
        s12,
        "Target Markets & Silicon Ecosystem",
        "High-Value Embedded Verticals & Multi-Silicon Hardware Coverage",
        "Serving OEMs and Edge AI teams across industrial, robotics, smart retail, and regulated automotive/medical markets.",
        12,
        TOTAL,
    )

    verts = [
        ("Industrial Vision", "Smart Factory & QC", CYAN, ["Defect & PCB inspection", "Smart cameras & fanless IPCs", "Zero Python on factory floor"]),
        ("Robotics & UAV", "AMR & Drone Autonomy", EMERALD, ["Low-SWaP aarch64 + NPU", "Native C++ ROS2 nodes", "Deterministic control timing"]),
        ("Smart Edge Boxes", "Retail & Video Analytics", AMBER, ["Multi-stream Hailo / RK3588", "Pure A8W8 + zero-copy DMA", "2×+ streams per watt"]),
        ("Automotive & Med", "Regulated Edge AI", VIOLET, ["ADAS, DMS & imaging", "SHA-256 audit provenance", "MISRA-aligned C++ path"]),
    ]
    vx = 0.55
    for tg, tt, col, bl in verts:
        add_card(
            s12, vx, 1.62, 2.88, 1.88,
            fill_rgb=BG_CARD, border_rgb=col,
            tag=tg, tag_rgb=col, title=tt, title_size=13.0,
            bullets=bl, bullet_size=10.0, bullet_color=col,
        )
        vx += 3.11

    add_styled_table(
        s12, 0.55, 3.68, 12.23, 3.18,
        headers=["Target Silicon / Vendor", "Optimal QaaS Precision", "Compiler / Adapter Status", "Native C++ Runtime", "Key Compatibility Notes"],
        rows=[
            ["CPU ONNX Runtime (x86 / ARM64)", "A16W8 & A8W8 p99.99 Safe", "Verified Today", "ORT C++ API + NEON/AVX", "Baseline golden reference & edge CPU deployment"],
            ["Hailo-8 / Hailo-10 (Hailo DFC)", "A16W8 (a16_w8) / A8W8", "IPC Worker v1.0 Ready", "HailoRT C++ Async API", "Isolated hailo_venv bridge; split-head 6-out export"],
            ["NVIDIA Jetson / Orin (TensorRT)", "INT8 + FP16 Mixed", "Phase 2 Adapter", "TensorRT C++ / DeepStream", "Folded simplify=True ONNX + QDQ explicit precision"],
            ["Qualcomm RB / QCS (QNN / SNPE)", "A16W8 / A8W8 Safe", "Phase 2 Adapter", "QNN C++ Runtime API", "Native QUInt16 activation support on Hexagon NPU"],
            ["Texas Instruments TDA4 (TIDL)", "A16W8 / A8W8 Safe", "Phase 2–3 Adapter", "TIDL / EdgeAI C++ SDK", "Opset & head-tail validation for C7x/MMA DSP"],
            ["Rockchip RK3588 / Cost NPUs", "Pure A8W8 p99.99 Safe", "Phase 3 Adapter", "RKNN C++ API + RGA DMA", "Maximizes pure INT8 accuracy with 0 extra FP32 ops"],
        ],
        col_widths=[2.55, 2.05, 1.75, 2.15, 3.73],
        row_highlights={0: (BG_EMERALD, EMERALD_LT), 1: (BG_CYAN, CYAN)},
        font_size=9.5,
    )

    # =======================================================================
    # SLIDE 13: COMPETITIVE MATRIX, ROADMAP & COMMERCIAL MODEL
    # =======================================================================
    s13 = new_slide(
        prs,
        "Bring together competitive positioning, 3-phase execution roadmap, and commercialization. "
        "Explain the 'Land & Expand' revenue engine: fixed-scope Porting-as-a-Service NRE sprints "
        "drive fast cash flow and build reusable C++ kernels, converting customers into recurring "
        "Enterprise Platform ARR.",
    )
    add_header(
        s13,
        "Competition, Roadmap & Business Model",
        "Competitive Moat, Execution Roadmap & Go-To-Market Monetization",
        "Land with high-ROI quantization & porting sprints; expand into recurring platform ARR and silicon OEM partnerships.",
        13,
        TOTAL,
    )

    # Top: Competitive Comparison Table
    add_styled_table(
        s13, 0.55, 1.62, 12.23, 2.38,
        headers=["Capability", "Manual Porting (In-House / Agencies)", "Vendor NPU SDKs (TRT / DFC / QNN)", "QaaS Engine Platform"],
        rows=[
            ["Time to Production Edge", "3–6 months per model + app", "4–8 weeks (neural graph only)", "2–4 weeks (model + verified C++ app)"],
            ["Multi-Silicon Portability", "Full rewrite per chip", "Locked to a single silicon vendor", "Hardware-agnostic core + isolated bridges"],
            ["Accuracy Root-Cause & Pure A8W8", "Ad-hoc manual tuning", "Black-box MinMax / Entropy failures", "Box/Class SQNR, outlier scan & safe p99.99"],
            ["Full Python → C++ App Porting", "Slow, bug-prone manual C++", "Not covered by silicon vendors", "Automated C++17 synthesis + golden parity"],
            ["Audit & Split Governance", "Rarely standardized", "No built-in calibration split guard", "SHA-256 manifests + held-out mAP reports"],
        ],
        col_widths=[2.50, 2.85, 3.05, 3.83],
        row_highlights={0: (BG_CARD_ALT, WHITE)},
        font_size=9.5,
    )

    # Bottom Left: 3-Phase Roadmap
    add_card(
        s13, 0.55, 4.18, 6.05, 2.68,
        fill_rgb=BG_CARD, border_rgb=CYAN,
        tag="Execution Roadmap", tag_rgb=CYAN,
        title="Phased Delivery From Core to Full AppPort Studio",
        bullets=[
            ("Phase 1 · Live Now (QaaS Core):", "ONNX audit, QDQ sensitivity, outlier detector, A16W8 & pure-A8W8 p99.99 Safe, COCO eval, Hailo IPC v1.0."),
            ("Phase 2 · Q2–Q3 (Multi-NPU + C++ Vision SDK):", "Folded/split-head exports (Hailo, TRT, QNN, TIDL), NEON C++ vision library (letterbox, NMS, trackers), Python-vs-C++ parity CLI."),
            ("Phase 3 · Q4+ (QaaS AppPort C++ Studio):", "Automated Python-to-C++17 app synthesis, V4L2/GStreamer/ROS2 templates, CI/CD HIL latency & thermal gates."),
        ],
        bullet_size=10.2,
    )

    # Bottom Right: 3 Commercial Revenue Streams
    add_card(
        s13, 6.78, 4.18, 6.00, 2.68,
        fill_rgb=BG_EMERALD, border_rgb=EMERALD,
        tag="Commercialization & Revenue", tag_rgb=EMERALD_LT,
        title="Three-Tier Go-To-Market Monetization",
        bullets=[
            ("1. Porting-as-a-Service (Turnkey NRE):", "Fixed-scope 2–4 week sprint to quantize & port a customer's Python AI pipeline to production C++ on their target board."),
            ("2. Enterprise Platform License (Annual ARR):", "On-prem CLI & CI/CD seats for unlimited models, multi-NPU adapters, C++ SDK runtime, and automated regression gates."),
            ("3. Silicon & OEM Partner Bundling:", "Co-sell / white-label onboarding accelerator for NPU & embedded SOM vendors to speed customer design-ins."),
        ],
        bullet_size=10.2, bullet_color=EMERALD_LT,
    )

    # =======================================================================
    # SLIDE 14: CALL TO ACTION — 2-WEEK PROOF-OF-VALUE PILOT
    # =======================================================================
    s14 = new_slide(
        prs,
        "Close with a concrete, low-risk 2-week Proof-of-Value pilot offer. Ask the prospect to bring "
        "one Python deep-learning application, a small validation sample, and their target board specs. "
        "Update the bracketed contact placeholders before sending externally.",
    )
    add_header(
        s14,
        "Call To Action",
        "Start With a Low-Risk 2-Week Embedded Porting Pilot",
        "Prove accuracy retention on your own model and receive a concrete Python-to-C++ embedded blueprint in 14 days.",
        14,
        TOTAL,
    )

    add_card(
        s14, 0.55, 1.68, 6.75, 2.48,
        fill_rgb=BG_CYAN, border_rgb=CYAN, border_pt=1.4,
        tag="What You Bring (Minimal Friction)", tag_rgb=CYAN,
        title="Pilot Inputs",
        bullets=[
            ("1 Python Deep-Learning App:", "Your ONNX/PyTorch model plus the surrounding Python pre/post-processing inference script."),
            ("Representative Data Sample:", "64 calibration frames + held-out validation set (kept strictly separate via SHA-256 manifest)."),
            ("Target Hardware Constraints:", "Target NPU / SoC (e.g., Hailo-8, Jetson, QNN, TIDL, RK3588, ARM64 CPU) and FPS / RAM goals."),
        ],
        bullet_size=11.0,
    )

    add_card(
        s14, 0.55, 4.34, 6.75, 2.52,
        fill_rgb=BG_EMERALD, border_rgb=EMERALD, border_pt=1.4,
        tag="What We Deliver in 14 Days", tag_rgb=EMERALD_LT,
        title="Guaranteed Pilot Deliverables",
        bullets=[
            ("Quantization Audit & Pareto Report:", "Head-to-head A8W8 Safe vs. A16W8 held-out accuracy, Box/Class SQNR, size & latency metrics."),
            ("Ship-Ready Edge Artifact + Policy:", "Optimized ONNX QDQ model, outlier diagnostics, SHA-256 calibration provenance & compiler check."),
            ("Python → C++17 Porting Blueprint:", "Hotspot audit, modular C++17 runtime architecture, golden parity plan & target FPS/RAM projection."),
        ],
        bullet_size=11.0, bullet_color=EMERALD_LT,
    )

    # Right side: Timeline + Contact Box
    add_card(
        s14, 7.55, 1.68, 5.23, 2.72,
        fill_rgb=BG_CARD, border_rgb=VIOLET,
        tag="14-Day Sprint Cadence", tag_rgb=VIOLET_LT,
        title="Pilot Execution Timeline",
        bullets=[
            ("Days 1–3 · Audit & Calib:", "ONNX risky-op scan, weight/bias outlier audit, deterministic stratified calibration setup."),
            ("Days 4–7 · Pareto Optimization:", "Run A8W8 MinMax, A8W8 p99.99 Safe & A16W8 sweeps + Stage-3 semantic block refinement."),
            ("Days 8–11 · Accuracy & App Profile:", "Held-out accuracy sign-off + Python AST/hotspot profiling for C++17 kernel mapping."),
            ("Days 12–14 · Executive Readout:", "Live demo, artifact handoff, and fixed-scope proposal for full C++ production porting."),
        ],
        bullet_size=10.3, bullet_color=VIOLET_LT,
    )

    add_card(
        s14, 7.55, 4.58, 5.23, 2.28,
        fill_rgb=BG_CARD_ALT, border_rgb=AMBER, border_pt=1.4,
        tag="Let's Connect", tag_rgb=AMBER_LT,
        title="Schedule a Technical Demo & Pilot",
        bullets=[
            ("Company:", "EdgeAILabz"),
            ("Product:", "QaaS Engine — Embedded AI & Python-to-C++ Porting"),
            ("Email:", "edgeailabz@gmail.com"),
            ("Repository:", "github.com/gtsubash/qaas_engine"),
        ],
        bullet_size=11.0, bullet_color=AMBER_LT,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved detailed {len(prs.slides)}-slide PPTX to {out_path}")


if __name__ == "__main__":
    build_deck(Path("docs/marketing/qaas_engine_pitch_deck.pptx"))
