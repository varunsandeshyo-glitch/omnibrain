"""
Generates the sample multi-modal financial PDF used to demo and test
OmniBrain: narrative text + a data table + an embedded bar-chart image with
on-bar numeric labels (so the Vision Agent's OCR step has real numbers to
extract), matching the project brief's "500-page corporate financial PDF"
use case at demo scale.

Run:  python3 scripts/generate_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image as RLImage, Paragraph, SimpleDocTemplate,
                                 Spacer, Table, TableStyle)

from app.config import SAMPLE_DOCS_DIR

OUT_PDF = SAMPLE_DOCS_DIR / "omnicorp_fy2025_financial_review.pdf"
CHART_PNG = SAMPLE_DOCS_DIR / "_quarterly_revenue_chart.png"

QUARTERS = ["Q1 2025", "Q2 2025", "Q3 2025", "Q4 2025"]
REVENUE_M = [412, 447, 468, 512]  # USD millions
NET_INCOME_M = [58, 63, 71, 84]


def build_chart() -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=150)
    bars = ax.bar(QUARTERS, REVENUE_M, color="#2c5f8a")
    ax.set_title("OmniCorp (OMNI) — Quarterly Revenue, FY2025 ($M)")
    ax.set_ylabel("Revenue (USD Millions)")
    for rect, val in zip(bars, REVENUE_M):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 6,
                 f"${val}M", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(REVENUE_M) * 1.25)
    fig.tight_layout()
    fig.savefig(CHART_PNG)
    plt.close(fig)
    return CHART_PNG


def build_pdf() -> Path:
    chart_path = build_chart()
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=10.5, leading=15)
    h1 = styles["Heading1"]
    h2 = styles["Heading2"]

    doc = SimpleDocTemplate(str(OUT_PDF), pagesize=LETTER,
                             topMargin=0.8 * inch, bottomMargin=0.8 * inch)
    story = []

    # --- Page 1: Executive Summary -----------------------------------
    story.append(Paragraph("OmniCorp Inc. (Ticker: OMNI)", h1))
    story.append(Paragraph("FY2025 Annual Financial Review — Investor Memo", h2))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "OmniCorp delivered a strong FY2025, with full-year revenue of $1,839 million, "
        "up 14.2% year over year, driven by continued momentum in the cloud infrastructure "
        "segment and disciplined operating expense management. Net income for the year "
        "reached $276 million, representing a net margin of 15.0%, compared to 13.1% in "
        "FY2024. The Board approved a $150 million share buyback program in December 2025.",
        body))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Management attributes the acceleration in Q4 2025 to the general availability "
        "launch of the OmniCloud Vector platform in October 2025, which added 340 new "
        "enterprise logos in its first quarter alone. The company ended the fiscal year "
        "with $612 million in cash and cash equivalents and no outstanding long-term debt.",
        body))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Risk Factors: OmniCorp's revenue remains concentrated, with the top 10 customers "
        "accounting for 31% of FY2025 revenue. Foreign-exchange headwinds from a stronger "
        "US dollar reduced international revenue growth by approximately 2.1 percentage "
        "points during the year.",
        body))

    # --- Page 2: Quarterly Financial Table -----------------------------------
    story.append(Spacer(1, 18))
    story.append(Paragraph("Quarterly Financial Summary (FY2025)", h2))
    story.append(Spacer(1, 8))
    table_data = [["Quarter", "Revenue ($M)", "Net Income ($M)", "Net Margin (%)"]]
    for q, rev, ni in zip(QUARTERS, REVENUE_M, NET_INCOME_M):
        table_data.append([q, f"{rev}", f"{ni}", f"{round(ni / rev * 100, 1)}"])
    tbl = Table(table_data, colWidths=[1.4 * inch, 1.4 * inch, 1.6 * inch, 1.5 * inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5f8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
    ]))
    story.append(tbl)

    # --- Page 3: Chart -----------------------------------
    story.append(Spacer(1, 20))
    story.append(Paragraph("Quarterly Revenue Trend", h2))
    story.append(Spacer(1, 8))
    story.append(RLImage(str(chart_path), width=5.6 * inch, height=3.25 * inch))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Figure 1: Quarterly revenue grew every quarter of FY2025, from $412M in Q1 to "
        "$512M in Q4, a 24.3% acceleration across the fiscal year.", body))

    # --- Page 4: Stock performance narrative -----------------------------------
    story.append(Spacer(1, 20))
    story.append(Paragraph("Stock Performance", h2))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "OMNI shares traded between $58.10 and $101.40 during FY2025, closing the year "
        "at $97.85, up 41% year over year. Average daily trading volume was 3.2 million "
        "shares. The historical daily closing price series referenced in this memo is "
        "available in the company's internal market-data warehouse under ticker 'OMNI'.",
        body))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Outlook: Management guided FY2026 revenue growth of 12-15%, with continued "
        "investment in the OmniCloud Vector platform and international expansion in "
        "APAC markets.", body))

    doc.build(story)
    return OUT_PDF


if __name__ == "__main__":
    path = build_pdf()
    print(f"Sample PDF written to: {path}")
