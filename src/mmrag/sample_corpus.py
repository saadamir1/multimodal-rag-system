from __future__ import annotations

from io import BytesIO
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # PyMuPDF 1.24 still exposes fitz
    import fitz
from PIL import Image, ImageDraw, ImageFont


def _figure_png() -> bytes:
    image = Image.new("RGB", (420, 220), (232, 241, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle((16, 16, 404, 204), outline=(20, 70, 130), width=3)
    draw.rectangle((40, 70, 120, 180), fill=(70, 130, 180))
    draw.rectangle((150, 100, 230, 180), fill=(46, 139, 87))
    draw.rectangle((260, 50, 340, 180), fill=(205, 92, 92))
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((40, 28), "Retry flow: fail -> photo -> retry once", fill=(20, 40, 70), font=font)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _write_pdf(
    path: Path,
    pages: list[str],
    table: list[list[str]] | None = None,
    figure: bytes | None = None,
) -> None:
    doc = fitz.open()
    for index, text in enumerate(pages):
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(72, 64, 540, 260), text, fontsize=11)
        if table and index == 0:
            start_y = 280
            row_h = 22
            col_w = 120
            for r, row in enumerate(table):
                for c, cell in enumerate(row):
                    rect = fitz.Rect(
                        72 + c * col_w,
                        start_y + r * row_h,
                        72 + (c + 1) * col_w,
                        start_y + (r + 1) * row_h,
                    )
                    page.draw_rect(rect, color=(0, 0, 0), width=0.6)
                    page.insert_text((rect.x0 + 6, rect.y0 + 15), cell, fontsize=10)
        if figure and index == len(pages) - 1:
            page.insert_image(fitz.Rect(72, 300, 492, 520), stream=figure)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()


def write_sample_corpus(sample_dir: Path) -> list[Path]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    annual = sample_dir / "northline_annual_2024.pdf"
    handbook = sample_dir / "dispatch_handbook.pdf"
    finance = sample_dir / "northline_finance_notes.pdf"
    ops = sample_dir / "northline_ops_review.pdf"
    safety = sample_dir / "depot_safety_brief.pdf"
    _write_pdf(
        annual,
        [
            "Northline Water Annual Report 2024\n\n"
            "Northline Water delivered bottled water to offices across three regions.\n"
            "Full-year revenue was 48.6 million USD, up 12 percent from 2023.\n"
            "The fastest growing region was North, with 31 percent year-on-year growth.\n"
            "Headcount at year end was 214 people.",
            "Operations\n\n"
            "On-time delivery finished at 96.4 percent.\n"
            "The Islamabad depot handled 18 percent of national volume.\n"
            "Average drop size was 6.2 cartons per stop.",
            "Outlook\n\n"
            "Management expects 2025 volume growth of 9 percent if depot capacity holds.\n"
            "The board kept the dividend at 0.40 USD per share.",
        ],
        table=[
            ["Region", "Revenue_m", "YoY"],
            ["North", "21.4", "+31%"],
            ["Central", "16.8", "+6%"],
            ["South", "10.4", "+4%"],
        ],
    )
    _write_pdf(
        handbook,
        [
            "Dispatch Handbook\n\n"
            "Failed delivery retry rule: retry once on the same day, then return the order to the depot.\n"
            "A driver must photograph a failed stop before leaving the site.\n"
            "Cash collection closes at 18:00 local depot time.",
            "Safety\n\n"
            "Vehicles stay under 80 km/h on the ring road.\n"
            "A spill kit stays in every truck.\n"
            "Night routes need a second radio check at 21:00.",
        ],
        figure=_figure_png(),
    )
    _write_pdf(
        finance,
        [
            "Northline Finance Notes\n\n"
            "Gross margin in 2024 was 37 percent.\n"
            "The board approved a 2.1 million USD depot upgrade for 2025.\n"
            "Receivables older than 60 days were 1.4 million USD.",
            "Cash\n\n"
            "Closing cash was 8.7 million USD.\n"
            "Capex in 2024 was 3.3 million USD, mostly fleet replacement.",
        ],
    )
    _write_pdf(
        ops,
        [
            "Northline Ops Review Q4 2024\n\n"
            "Peak day volume was 4,180 orders on 18 December.\n"
            "The Central region missed the on-time target by 1.1 points.\n"
            "Customer complaints fell to 0.7 percent of delivered orders.",
            "Fleet\n\n"
            "Active trucks at quarter end: 46.\n"
            "Average route length was 38 km.\n"
            "Fuel cost per delivered order was 0.84 USD.",
        ],
        table=[
            ["Metric", "Q3", "Q4"],
            ["On-time %", "95.1", "96.4"],
            ["Complaints %", "0.9", "0.7"],
            ["Active trucks", "44", "46"],
        ],
    )
    _write_pdf(
        safety,
        [
            "Depot Safety Brief\n\n"
            "Forklift speed inside the depot is capped at 8 km/h.\n"
            "Spill drills run on the first Monday of each month.\n"
            "Visitors must wear a hi-vis vest past the gate.",
            "Incidents\n\n"
            "Recordable incidents in 2024: 2, both minor.\n"
            "Lost-time injuries: 0.\n"
            "The last fire drill was on 12 November 2024.",
        ],
    )
    return [annual, handbook, finance, ops, safety]
