#!/usr/bin/env python3
"""Build the six-page admissions portfolio case study."""

from __future__ import annotations

import shutil
from pathlib import Path

from reportlab.graphics import renderPDF
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.fonts import addMapping
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "assets" / "images"
OUTPUT = ROOT / "paper" / "bach-chorale-symbolic-generation-case-study.pdf"
SITE_COPY = ROOT / "docs" / "assets" / "bach-chorale-case-study.pdf"

PAGE_WIDTH = 13.333 * 72
PAGE_HEIGHT = 7.5 * 72
MARGIN = 52

INK = colors.HexColor("#101226")
MUTED = colors.HexColor("#626778")
PAPER = colors.HexColor("#F7F8FC")
WHITE = colors.white
LINE = colors.HexColor("#DFE2EB")
BLUE = colors.HexColor("#4457E7")
BLUE_DARK = colors.HexColor("#2938B7")
CORAL = colors.HexColor("#FF765F")
MINT = colors.HexColor("#5CC8AC")
VIOLET = colors.HexColor("#9B76E8")

SITE_URL = "https://geerai.github.io/Bach-Chorale-Symbolic-Generation/"
REPO_URL = "https://github.com/geerai/Bach-Chorale-Symbolic-Generation"


def register_fonts() -> None:
    fonts = {
        "Arial": "/System/Library/Fonts/Supplemental/Arial.ttf",
        "Arial-Bold": "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "Georgia": "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "Georgia-Bold": "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    }
    for name, path in fonts.items():
        pdfmetrics.registerFont(TTFont(name, path))
    addMapping("Arial", 0, 0, "Arial")
    addMapping("Arial", 1, 0, "Arial-Bold")
    addMapping("Georgia", 0, 0, "Georgia")
    addMapping("Georgia", 1, 0, "Georgia-Bold")


def paragraph(canvas: Canvas, text: str, x: float, y: float, width: float, size=11, color=MUTED, leading=None, font="Arial") -> float:
    style = ParagraphStyle(
        "body",
        fontName=font,
        fontSize=size,
        leading=leading or size * 1.38,
        textColor=color,
        alignment=TA_LEFT,
        spaceAfter=0,
    )
    block = Paragraph(text, style)
    _, height = block.wrap(width, PAGE_HEIGHT)
    block.drawOn(canvas, x, y - height)
    return y - height


def eyebrow(canvas: Canvas, text: str, x: float, y: float, color=BLUE) -> None:
    canvas.setFillColor(color)
    canvas.setFont("Arial-Bold", 8)
    canvas.drawString(x, y, text.upper())


def title(canvas: Canvas, text: str, x: float, y: float, size=32, color=INK, max_width=None) -> float:
    return paragraph(canvas, text, x, y, max_width or (PAGE_WIDTH - x - MARGIN), size=size, color=color, leading=size * 1.03, font="Georgia")


def footer(canvas: Canvas, page_number: int, dark=False) -> None:
    color = colors.HexColor("#AEB4C8") if dark else MUTED
    canvas.setFillColor(color)
    canvas.setFont("Arial", 7.5)
    canvas.drawString(MARGIN, 22, "BACH CHORALE SYMBOLIC GENERATION · GEER AI")
    canvas.drawRightString(PAGE_WIDTH - MARGIN, 22, f"{page_number} / 6")


def rounded_card(canvas: Canvas, x, y, width, height, fill=WHITE, stroke=LINE, radius=14) -> None:
    canvas.setFillColor(fill)
    canvas.setStrokeColor(stroke)
    canvas.roundRect(x, y, width, height, radius, fill=1, stroke=1)


def draw_image_fit(canvas: Canvas, path: Path, x, y, width, height, pad=0) -> None:
    image = ImageReader(path)
    source_width, source_height = image.getSize()
    scale = min((width - 2 * pad) / source_width, (height - 2 * pad) / source_height)
    image_width = source_width * scale
    image_height = source_height * scale
    canvas.drawImage(
        image,
        x + (width - image_width) / 2,
        y + (height - image_height) / 2,
        image_width,
        image_height,
        preserveAspectRatio=True,
        mask="auto",
    )


def metric_card(canvas: Canvas, x, y, width, height, label, value, note, fill=WHITE, inverse=False) -> None:
    rounded_card(canvas, x, y, width, height, fill=fill, stroke=fill if inverse else LINE)
    text_color = WHITE if inverse else INK
    note_color = colors.HexColor("#DCE0FF") if inverse else MUTED
    canvas.setFillColor(text_color)
    canvas.setFont("Arial-Bold", 7.5)
    canvas.drawString(x + 14, y + height - 20, label.upper())
    canvas.setFont("Georgia", 25)
    canvas.drawString(x + 14, y + 42, value)
    paragraph(canvas, note, x + 14, y + 32, width - 28, size=7.4, color=note_color, leading=9)


def draw_qr(canvas: Canvas, x, y, size, url=SITE_URL) -> None:
    widget = QrCodeWidget(url)
    bounds = widget.getBounds()
    drawing = Drawing(size, size, transform=[size / (bounds[2] - bounds[0]), 0, 0, size / (bounds[3] - bounds[1]), 0, 0])
    drawing.add(widget)
    renderPDF.draw(drawing, canvas, x, y)
    canvas.linkURL(url, (x, y, x + size, y + size), relative=0)


def page_one(canvas: Canvas) -> None:
    canvas.setFillColor(PAPER)
    canvas.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, fill=1, stroke=0)
    eyebrow(canvas, "CSE 153 · Symbolic music generation", MARGIN, PAGE_HEIGHT - 55)
    title(canvas, "From one melodic line to a four-part chorale.", MARGIN, PAGE_HEIGHT - 88, size=43, max_width=530)
    paragraph(
        canvas,
        "A two-stage LSTM system that composes a soprano melody and generates alto, tenor, and bass conditioned on that melody.",
        MARGIN,
        PAGE_HEIGHT - 235,
        455,
        size=13,
        leading=18,
    )

    stages = [
        (MARGIN, "START", "Random pitch", colors.HexColor("#EDF0F7"), INK),
        (235, "TASK 1", "Melody LSTM", BLUE, WHITE),
        (418, "CONDITION", "Soprano", colors.HexColor("#FFE1DB"), INK),
        (601, "TASK 2", "BiLSTM harmonizer", BLUE, WHITE),
    ]
    card_y, card_w, card_h = 105, 150, 82
    for index, (x, label, name, fill, text_color) in enumerate(stages):
        rounded_card(canvas, x, card_y, card_w, card_h, fill=fill, stroke=fill)
        canvas.setFillColor(text_color)
        canvas.setFont("Arial-Bold", 7)
        canvas.drawString(x + 12, card_y + card_h - 19, label)
        canvas.setFont("Arial-Bold", 12)
        canvas.drawString(x + 12, card_y + 18, name)
        if index < len(stages) - 1:
            canvas.setStrokeColor(INK)
            canvas.line(x + card_w + 8, card_y + card_h / 2, stages[index + 1][0] - 8, card_y + card_h / 2)
    for offset, label in enumerate(("Alto", "Tenor", "Bass")):
        rounded_card(canvas, 790, 153 - offset * 27, 112, 21, fill=INK, stroke=INK, radius=5)
        canvas.setFillColor(WHITE)
        canvas.setFont("Arial-Bold", 7.5)
        canvas.drawCentredString(846, 160 - offset * 27, label)

    canvas.setFillColor(MUTED)
    canvas.setFont("Arial", 8)
    canvas.drawString(MARGIN, 64, "368 four-part chorales  ·  48-token shared vocabulary  ·  PyTorch + music21")
    footer(canvas, 1)


def page_two(canvas: Canvas) -> None:
    canvas.setFillColor(WHITE)
    canvas.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, fill=1, stroke=0)
    eyebrow(canvas, "Data and representation", MARGIN, PAGE_HEIGHT - 48)
    title(canvas, "A simple aligned grid", MARGIN, PAGE_HEIGHT - 76, size=32, max_width=430)
    paragraph(
        canvas,
        "Each SATB voice is quantized to eighth-note steps. Every frame stores the MIDI pitch currently sounding, which gives the models a compact, aligned sequence.",
        MARGIN,
        PAGE_HEIGHT - 125,
        430,
        size=10.2,
    )

    grid_x, grid_y = MARGIN, 210
    cell_w, cell_h = 58, 34
    rows = [("S", [67, 67, 69, 71, 71, 72], BLUE), ("A", [64, 64, 65, 67, 67, 67], CORAL), ("T", [60, 60, 60, 62, 62, 64], MINT), ("B", [48, 48, 53, 55, 55, 48], VIOLET)]
    for index in range(7):
        canvas.setFillColor(colors.HexColor("#EEF0F5"))
        canvas.setStrokeColor(LINE)
        canvas.rect(grid_x + index * cell_w, grid_y + 4 * cell_h, cell_w, 24, fill=1, stroke=1)
        if index:
            canvas.setFillColor(MUTED)
            canvas.setFont("Arial", 7)
            canvas.drawCentredString(grid_x + index * cell_w + cell_w / 2, grid_y + 4 * cell_h + 8, str(index - 1))
    for row_index, (voice, pitches, color) in enumerate(rows):
        y = grid_y + (3 - row_index) * cell_h
        canvas.setFillColor(color)
        canvas.setStrokeColor(LINE)
        canvas.rect(grid_x, y, cell_w, cell_h, fill=1, stroke=1)
        canvas.setFillColor(WHITE)
        canvas.setFont("Arial-Bold", 9)
        canvas.drawCentredString(grid_x + cell_w / 2, y + 12, voice)
        for column, pitch in enumerate(pitches, start=1):
            canvas.setFillColor(WHITE)
            canvas.rect(grid_x + column * cell_w, y, cell_w, cell_h, fill=1, stroke=1)
            canvas.setFillColor(INK)
            canvas.setFont("Arial", 8)
            canvas.drawCentredString(grid_x + column * cell_w + cell_w / 2, y + 12, str(pitch))

    facts = [("368", "usable chorales"), ("294 / 37 / 37", "train / val / test"), ("0.5", "quarter-note grid"), ("64", "steps per window")]
    for index, (value, label) in enumerate(facts):
        x = 520 + (index % 2) * 185
        y = 325 - (index // 2) * 94
        rounded_card(canvas, x, y, 168, 76, fill=PAPER, stroke=LINE)
        canvas.setFillColor(INK)
        canvas.setFont("Georgia", 20)
        canvas.drawString(x + 13, y + 38, value)
        canvas.setFillColor(MUTED)
        canvas.setFont("Arial", 7.5)
        canvas.drawString(x + 13, y + 14, label)

    rounded_card(canvas, 520, 60, 353, 144, fill=PAPER, stroke=LINE)
    draw_image_fit(canvas, IMAGES / "dataset-exploration.png", 530, 70, 333, 124)
    footer(canvas, 2)


def page_three(canvas: Canvas) -> None:
    canvas.setFillColor(PAPER)
    canvas.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, fill=1, stroke=0)
    eyebrow(canvas, "Task 1 · Unconditional generation", MARGIN, PAGE_HEIGHT - 48)
    title(canvas, "Compose a soprano from scratch", MARGIN, PAGE_HEIGHT - 76, size=31, max_width=520)
    paragraph(
        canvas,
        "A 2-layer LSTM predicts the next soprano token. Temperature-scaled top-k sampling produces a new 192-step melody from a single random start pitch.",
        MARGIN,
        PAGE_HEIGHT - 122,
        500,
        size=10,
    )

    card_y, card_w = 260, 177
    metric_card(canvas, MARGIN, card_y, card_w, 112, "Test perplexity", "2.94", "Unigram baseline: 13.05", fill=BLUE, inverse=True)
    metric_card(canvas, MARGIN + 190, card_y, card_w, 112, "Pitch-class KL", "0.3275", "Generated vs. corpus distribution")
    metric_card(canvas, MARGIN + 380, card_y, card_w, 112, "Repeated 4-grams", "43.7%", "Short local material is reused")

    rounded_card(canvas, MARGIN, 55, 557, 182, fill=WHITE, stroke=LINE)
    draw_image_fit(canvas, IMAGES / "task1-evaluation.png", MARGIN + 12, 67, 533, 158)

    rounded_card(canvas, 648, 155, 255, 217, fill=WHITE, stroke=LINE)
    draw_image_fit(canvas, IMAGES / "task1-generated-soprano.png", 660, 195, 231, 140)
    canvas.setFillColor(INK)
    canvas.setFont("Arial-Bold", 8)
    canvas.drawString(664, 176, "GENERATED SOPRANO")
    paragraph(canvas, "The model learns sequential structure beyond global pitch frequency, but still repeats short patterns.", 664, 165, 220, size=7.8, leading=10)
    draw_qr(canvas, 804, 62, 72)
    paragraph(canvas, "Scan to listen", 684, 96, 105, size=8, color=INK, font="Arial-Bold")
    footer(canvas, 3)


def page_four(canvas: Canvas) -> None:
    canvas.setFillColor(WHITE)
    canvas.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, fill=1, stroke=0)
    eyebrow(canvas, "Task 2 · Soprano-conditioned harmonization", MARGIN, PAGE_HEIGHT - 48)
    title(canvas, "Complete the four-part texture", MARGIN, PAGE_HEIGHT - 76, size=31, max_width=520)
    paragraph(
        canvas,
        "A bidirectional LSTM combines soprano pitch with beat position. Three output heads predict aligned alto, tenor, and bass frames.",
        MARGIN,
        PAGE_HEIGHT - 122,
        500,
        size=10,
    )

    rounded_card(canvas, MARGIN, 225, 490, 150, fill=PAPER, stroke=LINE)
    canvas.setFillColor(MUTED)
    canvas.setFont("Arial-Bold", 7.5)
    canvas.drawString(MARGIN + 18, 348, "FRAME ACCURACY")
    rows = [("Alto", .289, .408), ("Tenor", .291, .374), ("Bass", .223, .303)]
    for index, (voice, baseline, model) in enumerate(rows):
        y = 313 - index * 35
        canvas.setFillColor(INK)
        canvas.setFont("Arial-Bold", 8)
        canvas.drawString(MARGIN + 18, y + 3, voice)
        canvas.setFillColor(colors.HexColor("#D8DCE8"))
        canvas.rect(MARGIN + 83, y, baseline * 390, 9, fill=1, stroke=0)
        canvas.setFillColor(CORAL)
        canvas.rect(MARGIN + 83, y - 12, model * 390, 9, fill=1, stroke=0)
        canvas.setFillColor(MUTED)
        canvas.setFont("Arial", 6.5)
        canvas.drawString(MARGIN + 88 + model * 390, y - 11, f"{model:.3f}")
    canvas.setFillColor(MUTED)
    canvas.setFont("Arial", 6.5)
    canvas.drawString(MARGIN + 326, 236, "grey · majority vote     coral · LSTM")

    metric_card(canvas, 575, 225, 146, 150, "Generated crossing", "0.6%", "Held-out example")
    metric_card(canvas, 735, 225, 146, 150, "Reference crossing", "3.1%", "Same soprano")

    rounded_card(canvas, MARGIN, 55, 829, 148, fill=PAPER, stroke=LINE)
    draw_image_fit(canvas, IMAGES / "task2-reference-vs-generated.png", MARGIN + 14, 67, 510, 124)
    paragraph(
        canvas,
        "<b>Interpretation.</b> The LSTM beats the static baseline for every lower voice. Its lower crossing rate should not be read as 'better than Bach': the generated voices are often more conservative and less active.",
        600,
        180,
        250,
        size=8.7,
        leading=12,
        color=INK,
    )
    footer(canvas, 4)


def page_five(canvas: Canvas) -> None:
    canvas.setFillColor(PAPER)
    canvas.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, fill=1, stroke=0)
    eyebrow(canvas, "Qualitative listening", MARGIN, PAGE_HEIGHT - 48)
    title(canvas, "Reference, prediction, full pipeline", MARGIN, PAGE_HEIGHT - 76, size=31, max_width=610)
    paragraph(
        canvas,
        "The final demonstration connects both tasks: Task 1 creates the condition, and Task 2 completes the SATB arrangement.",
        MARGIN,
        PAGE_HEIGHT - 122,
        570,
        size=10,
    )

    rounded_card(canvas, MARGIN, 108, 570, 290, fill=WHITE, stroke=LINE)
    draw_image_fit(canvas, IMAGES / "full-pipeline-generated-chorale.png", MARGIN + 15, 153, 540, 220)
    canvas.setFillColor(INK)
    canvas.setFont("Arial-Bold", 8)
    canvas.drawString(MARGIN + 18, 129, "FULL PIPELINE · GENERATED SOPRANO + ALTO + TENOR + BASS")

    observations = [
        ("Melody", "The soprano remains within a compact singing range and shows learned local motion."),
        ("Texture", "The lower voices preserve register order, but move less independently than the references."),
        ("Evaluation", "Listening remains necessary because exact-reference accuracy cannot recognize every valid reharmonization."),
    ]
    for index, (label, text) in enumerate(observations):
        y = 338 - index * 92
        rounded_card(canvas, 650, y, 245, 76, fill=WHITE, stroke=LINE)
        canvas.setFillColor(BLUE)
        canvas.setFont("Arial-Bold", 7)
        canvas.drawString(665, y + 55, label.upper())
        paragraph(canvas, text, 665, y + 45, 215, size=7.7, leading=10)
    draw_qr(canvas, 808, 83, 68)
    paragraph(canvas, "Listen to all examples", 650, 111, 145, size=8.4, color=INK, font="Arial-Bold")
    footer(canvas, 5)


def page_six(canvas: Canvas) -> None:
    canvas.setFillColor(BLUE_DARK)
    canvas.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, fill=1, stroke=0)
    eyebrow(canvas, "Critical reflection", MARGIN, PAGE_HEIGHT - 48, color=colors.HexColor("#BBC3FF"))
    title(canvas, "What the representation cannot hear", MARGIN, PAGE_HEIGHT - 76, size=34, color=WHITE, max_width=650)

    limitations = [
        ("01", "Onset vs. sustain", "Repeated pitch tokens cannot distinguish one held note from repeated attacks."),
        ("02", "Quantized rhythm", "The eighth-note grid removes finer rhythm, articulation, dynamics, and timing."),
        ("03", "Single reference", "Frame accuracy rejects valid alternatives that differ from Bach's realization."),
        ("04", "Implicit structure", "Key, chord function, cadence, phrase, and voice-leading rules are not encoded."),
    ]
    x_positions = [MARGIN, 269, 486, 703]
    for x, (number, heading, body) in zip(x_positions, limitations, strict=True):
        canvas.setStrokeColor(colors.HexColor("#6D78D0"))
        canvas.line(x, 376, x + 190, 376)
        canvas.setFillColor(colors.HexColor("#AEB8FF"))
        canvas.setFont("Arial-Bold", 7)
        canvas.drawString(x, 354, number)
        canvas.setFillColor(WHITE)
        canvas.setFont("Georgia", 14)
        canvas.drawString(x, 318, heading)
        paragraph(canvas, body, x, 298, 185, size=8.2, leading=11, color=colors.HexColor("#D7DBF7"))

    canvas.setStrokeColor(colors.HexColor("#6D78D0"))
    canvas.line(MARGIN, 190, PAGE_WIDTH - MARGIN, 190)
    canvas.setFillColor(WHITE)
    canvas.setFont("Arial-Bold", 10)
    canvas.drawString(MARGIN, 159, "NEXT ITERATION")
    paragraph(
        canvas,
        "Event-based pitch-duration tokens · onset-level evaluation · parallel fifth and octave checks · autoregressive lower voices · attention-based sequence modeling",
        215,
        170,
        570,
        size=10,
        leading=14,
        color=colors.HexColor("#E7E9FF"),
    )
    draw_qr(canvas, 814, 97, 66)
    canvas.setFillColor(colors.HexColor("#D7DBF7"))
    canvas.setFont("Arial", 7)
    canvas.drawString(MARGIN, 78, "Code, audio, figures, metrics, and reproducible training scripts")
    canvas.linkURL(REPO_URL, (MARGIN, 65, 400, 90), relative=0)
    footer(canvas, 6, dark=True)


def build() -> None:
    register_fonts()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(OUTPUT), pagesize=(PAGE_WIDTH, PAGE_HEIGHT), pageCompression=1)
    canvas.setTitle("Bach Chorale Symbolic Generation — Case Study")
    canvas.setAuthor("Geer Ai")
    canvas.setSubject("CSE 153 symbolic music generation portfolio case study")
    for page in (page_one, page_two, page_three, page_four, page_five, page_six):
        page(canvas)
        canvas.showPage()
    canvas.save()
    shutil.copy2(OUTPUT, SITE_COPY)
    print(f"wrote {OUTPUT}")
    print(f"wrote {SITE_COPY}")


if __name__ == "__main__":
    build()
