"""Typeset the English Markdown paper with vector charts. Requires ReportLab."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas

from .paper_art import (
    BODY,
    BOLD,
    FAINT,
    FIGURES,
    GOLD,
    GREY,
    HEIGHTS,
    INK,
    LIGHT,
    MINT,
    MONO,
    NAVY,
    TEAL,
    TITLE,
    WHITE,
    WIDTH,
    Numbers,
    Surface,
    fm,
    register,
)

PAGE = (612, 842)
LEFT = (PAGE[0] - WIDTH) / 2
FOOTER = 794
SECTIONS = ["Overview", "Information", "Decay", "Transfer", "Execution", "Capacity"]
PAPER = "The cost of a one-second signal"


def lines(value, font, size, width):
    words = value.split()
    items = []
    line = ""
    for w in words:
        test = f"{line} {w}" if line else w
        if fm.stringWidth(test, font, size) > width:
            if not line:
                raise ValueError(w)
            items.append(line)
            line = w
        else:
            line = test
    if line:
        items.append(line)
    if len(items) > 1 and len(items[-1]) < 13:
        head = items[-2].split()
        if len(head) > 4:
            tail = head[-2:] + [items[-1]]
            items[-2] = " ".join(head[:-2])
            items[-1] = " ".join(tail)
    return items


def paragraph(g, y, value, font=BODY, size=10.4, color=INK, width=WIDTH, leading=15.3):
    content = lines(value, font, size, width)
    for line in content:
        g.text(0, y + size, line, size, color, font, limit=width)
        y += leading
    return y


def table(g, y, block, page):
    headers, _, *values = [
        [w.strip() for w in line.strip("|").split("|")] for line in block.splitlines()
    ]
    if any(len(r) != len(headers) for r in values):
        raise ValueError("Ragged table")
    widths = {
        1: [125, 91, 73, 74, 77, 78],
        2: [218, 70, 73, 80, 77],
        3: [162, 59, 59, 59, 59, 59, 61],
        4: [85, 68, 106, 116, 69, 74],
        5: [111, 67, 78, 76, 93, 93],
    }[page]
    if sum(widths) != WIDTH:
        raise ValueError(f"Wrong table width, page {page}")
    height = 21 if page == 1 else 19
    for i, row in enumerate([headers] + values):
        color = WHITE if i == 0 else INK
        if not i or i % 2:
            g.rect(0, y, WIDTH, height, NAVY if i == 0 else FAINT)
        left = 0
        for k, (txt, w) in enumerate(zip(row, widths, strict=True)):
            size = 8.9 if not i else 9.4
            if i == 0 and page == 4:
                size = 8.4
            font = BOLD if k == 0 or i == 0 else MONO
            g.text(
                left + 7 if k == 0 else left + w - 7,
                y + height * 0.68,
                txt,
                size,
                color,
                font,
                "left" if k == 0 else "right",
                w - 12,
            )
            left += w
        y += height
    g.line(0, y, WIDTH, y, LIGHT)
    return y


def identity(g, page):
    white = page == 1
    color = WHITE if white else NAVY
    muted = MINT if white else TEAL
    if white:
        g.rect(-LEFT, 0, PAGE[0], 317, NAVY)
    for k, n in enumerate([14, 10, 6]):
        g.rect(0, 27 + 5 * k, n, 2.6, muted)
    g.text(22, 38, "MARKET MICROSTRUCTURE", 9.2, color, BOLD)
    g.text(
        WIDTH, 38, "RESEARCH NOTE   /   SPOT MARKETS    2025", 8.5, muted, BOLD, "right"
    )
    g.line(0, 50, WIDTH, 50, "#436071" if white else LIGHT, 0.7)
    g.line(0, FOOTER, WIDTH, FOOTER, LIGHT, 0.7)
    g.text(0, FOOTER + 18, "BTC / USDT     +     ETH / USDT", 8.2, GREY, BOLD)
    g.text(
        WIDTH,
        FOOTER + 18,
        f"{SECTIONS[page - 1].upper()}     /     0{page}    OF    06",
        8.3,
        TEAL,
        BOLD,
        "right",
    )
    for i in range(6):
        g.rect(230 + i * 10, FOOTER + 12, 7, 3, TEAL if i == page - 1 else LIGHT)


def cover(g, title, lead):
    g.text(0, 83, "JUNE - AUGUST 2025      /      BYBIT SPOT", 9.2, MINT, BOLD)
    g.text(0, 130, title, 30, WHITE, TITLE, limit=WIDTH)
    y = paragraph(g, 150, lead, BODY, 12.8, "#D5E8EE", 506, 18)
    if y > 231:
        raise ValueError("Cover lead overflow")
    g.line(0, 237, WIDTH, 237, "#426071")
    for x, num, label, color in [
        (0, "11.03%", "BTC forecast R²", MINT),
        (179, "+0.196 bp", "Gross per completed trade", WHITE),
        (360, "-3.804 bp", "Net per completed trade", GOLD),
    ]:
        g.text(x, 273, num, 22, color, BOLD)
        g.text(x, 293, label, 9.2, "#D5E8EE", BODY)
    return 338


def figures(g, y, n, section, numbers):
    title = section.split(". ", 1)[1]
    g.line(0, y, WIDTH, y, LIGHT, 0.8)
    g.text(0, y + 18, f"FIGURE 0{n}", 8.7, TEAL, BOLD)
    g.text(65, y + 18, title, 10.9, INK, BOLD, limit=WIDTH - 65)
    FIGURES[n - 1](g.child(0, y + 27), numbers)
    return y + 27 + HEIGHTS[n - 1]


def page_body(g, n, body, numbers):
    blocks = body.strip().split("\n\n")
    identity(g, n)
    title = blocks[0].lstrip("# ")
    if n == 1:
        y = cover(g, title, blocks[1])
    else:
        g.text(0, 75, f"0{n - 1}     /     {SECTIONS[n - 1].upper()}", 9.2, TEAL, BOLD)
        g.text(0, 110, title, 24.5, NAVY, TITLE, limit=WIDTH)
        y = paragraph(g, 125, blocks[1], BODY, 11.6, GREY, WIDTH, 16.8) + 13
    for block in blocks[2:]:
        if block.startswith("### Figure"):
            y = figures(g, y, n - 1, block, numbers) + 5
        elif block.startswith("## "):
            g.text(0, y + 15, block[3:], 14.5, NAVY, TITLE, limit=WIDTH)
            y += 24
        elif block.startswith("|"):
            y = table(g, y, block, n) + 9
        elif block.startswith("*"):
            y = paragraph(g, y, block.strip("*"), BODY, 9.1, GREY, WIDTH, 12.7) + 13
        else:
            y = paragraph(g, y, block) + 13
    if y - 12 > FOOTER - 8:
        raise ValueError(f"Overflow page {n} at {y}")
    return y - 12


def create(root, markdown, dest, standalone):
    register()
    study = root / "august" / "verified" / "study.json"
    if (
        hashlib.sha256(study.read_bytes()).hexdigest()
        != "a07917d49646240c23d241a983cd373943e31b296e11bd9a70cded5ad1d19276"
    ):
        raise ValueError("Mismatched static study")
    source = markdown.read_text(encoding="utf8")
    pages = re.split(r"\n---\n", source)
    if len(pages) != 6 or not pages[0].startswith("# " + PAPER):
        raise ValueError("Expected six sections")
    numbers = Numbers(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas = Canvas(str(dest), pagesize=PAGE, pageCompression=1, invariant=1)
    canvas.setTitle(PAPER)
    canvas.setSubject("Order flow imbalance and execution costs on spot BTC and ETH")
    canvas.setAuthor("Market microstructure study")
    for n, body in enumerate(pages, 1):
        canvas.bookmarkPage(str(n))
        canvas.addOutlineEntry(SECTIONS[n - 1], str(n))
        bottom = page_body(Surface(canvas, PAGE[1], LEFT), n, body, numbers)
        print(n, "content ends", round(bottom, 1), flush=True)
        canvas.showPage()
    canvas.save()
    if standalone:
        standalone.mkdir(parents=True, exist_ok=True)
        for i, fig in enumerate(FIGURES, 1):
            file = standalone / f"figure-{i}-{fig.__name__}.pdf"
            height = HEIGHTS[i - 1] + 79
            canvas = Canvas(
                str(file), pagesize=(WIDTH + 42, height), pageCompression=1, invariant=1
            )
            title = next(
                v for v in pages[i].splitlines() if v.startswith("### Figure ")
            )
            canvas.setTitle(title[4:])
            canvas.setAuthor("Market microstructure study")
            g = Surface(canvas, height, 21)
            figures(g, 12, i, title, numbers)
            g.line(0, height - 30, WIDTH, height - 30, LIGHT)
            g.text(0, height - 13, "BYBIT SPOT   /   2025", 8.4, GREY, BOLD)
            g.text(
                WIDTH,
                height - 13,
                "BTC / USDT   +   ETH / USDT" if i in (2, 3, 5) else "BTC / USDT",
                8.4,
                TEAL,
                BOLD,
                "right",
            )
            canvas.showPage()
            canvas.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument(
        "--markdown", type=Path, default=Path("report/lob_ofi_research_report.md")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/paper/Order-book-study.pdf")
    )
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    create(args.root, args.markdown, args.output, args.figures)
