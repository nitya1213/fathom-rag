"""!
@file generate_sample_data.py
@brief Generate the synthetic demo data (deterministic).
@details
* PDF documents rendered from ``scripts/pdf_sources/*.md`` into
  ``data/sample_documents/<category>/`` (exercises PDF ingestion and page-level citations).
* ``data/structured/retail_sales.csv`` - a weekly retail sales dataset for 2025, plus
  ``retail_sales.schema.json`` describing its dimensions, measures and derived measures.

All content is synthetic and company-independent.

Usage: python scripts/generate_sample_data.py
@author nitya
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import fitz
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PDF_SOURCES = ROOT / "scripts" / "pdf_sources"
DOCS_DIR = ROOT / "data" / "sample_documents"
STRUCTURED_DIR = ROOT / "data" / "structured"

## PDF source file stem -> category sub-folder of the generated PDF.
PDF_CATEGORY = {
    "software_architecture_patterns": "technology",
    "model_evaluation_metrics": "ai_ml",
    "revenue_and_profitability_analysis": "business",
    "project_planning_and_delivery": "operations",
}

# ------------------------------------------------------------------ PDF rendering

PAGE_WIDTH, PAGE_HEIGHT = 595, 842  # A4 in points
MARGIN_X, TOP, BOTTOM = 56, 64, 790
BODY_FONT, BOLD_FONT = "helv", "hebo"
BODY_SIZE, H1_SIZE, H2_SIZE = 10.5, 18, 13
LINE_FACTOR = 1.35


def _clean_inline(text: str) -> str:
    """!
    @brief Remove inline Markdown (bold and code markers) and trim the text.
    @param text Markdown text.
    @return Plain text.
    """
    return re.sub(r"`([^`]*)`", r"\1", re.sub(r"\*\*([^*]+)\*\*", r"\1", text)).strip()


def _markdown_blocks(source: str) -> list[tuple[str, str]]:
    """!
    @brief Split a small Markdown subset into (kind, text) blocks: h1, h2, para, bullet, row.
    @details Table separator rows are dropped and indented continuation lines are joined to their bullet.
    @param source Markdown text.
    @return The blocks in document order.
    """
    blocks: list[tuple[str, str]] = []
    paragraph: list[str] = []

    def flush() -> None:
        """! @brief Close the current paragraph, if any, as one "para" block."""
        if paragraph:
            blocks.append(("para", _clean_inline(" ".join(paragraph))))
            paragraph.clear()

    for raw in source.splitlines():
        line = raw.strip()
        if not line:
            flush()
        elif line.startswith("## "):
            flush()
            blocks.append(("h2", line[3:].strip()))
        elif line.startswith("# "):
            flush()
            blocks.append(("h1", line[2:].strip()))
        elif line.startswith("|"):
            flush()
            cells = [_clean_inline(c) for c in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                blocks.append(("row", " | ".join(cells)))
        elif line.startswith("- "):
            flush()
            blocks.append(("bullet", "- " + _clean_inline(line[2:])))
        elif paragraph == [] and blocks and blocks[-1][0] == "bullet" and raw.startswith("  "):
            kind, text = blocks.pop()
            blocks.append((kind, f"{text} {_clean_inline(line)}"))
        else:
            paragraph.append(line)
    flush()
    return blocks


def _wrap(text: str, font: str, size: float, width: float) -> list[str]:
    """!
    @brief Greedy word wrap using the real width of the text in the given font.
    @param text Text to wrap.
    @param font PyMuPDF font name.
    @param size Font size in points.
    @param width Available line width in points.
    @return The wrapped lines.
    """
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and fitz.get_text_length(candidate, fontname=font, fontsize=size) > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def render_pdf(source_path: Path, output_path: Path) -> int:
    """!
    @brief Render one Markdown source to an A4 PDF with page numbers.
    @details Each block is one text object so extraction keeps paragraphs. Headings are kept with the
    lines that follow them. Fixed metadata dates and no new file ID keep the bytes (and document IDs)
    reproducible.
    @param source_path Markdown source file.
    @param output_path PDF file to write; parent folders are created.
    @return Number of pages written.
    """
    blocks = _markdown_blocks(source_path.read_text(encoding="utf-8"))
    title = next((text for kind, text in blocks if kind == "h1"), source_path.stem.replace("_", " ").title())
    doc = fitz.open()
    page = None
    y = BOTTOM
    width = PAGE_WIDTH - 2 * MARGIN_X

    for kind, text in blocks:
        font, size = (
            (BOLD_FONT, H1_SIZE) if kind == "h1" else (BOLD_FONT, H2_SIZE) if kind == "h2" else (BODY_FONT, BODY_SIZE)
        )
        indent = 12 if kind == "bullet" else 0
        lines = _wrap(text, font, size, width - indent)
        height = len(lines) * size * LINE_FACTOR
        space_before = 18 if kind in ("h1", "h2") else 4 if kind == "row" else 8
        keep_with_next = 3 * BODY_SIZE * LINE_FACTOR if kind in ("h1", "h2") else 0
        if page is None or y + space_before + height + keep_with_next > BOTTOM:
            page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
            y = TOP
        else:
            y += space_before
        page.insert_text((MARGIN_X + indent, y + size), lines, fontname=font, fontsize=size, lineheight=LINE_FACTOR)
        y += height

    for number, p in enumerate(doc, start=1):
        p.insert_text((PAGE_WIDTH / 2 - 30, PAGE_HEIGHT - 30), f"Page {number} of {len(doc)}", fontsize=8)
    fixed_date = "D:20250101000000Z"  # fixed dates and file ID keep the bytes (and document IDs) reproducible
    doc.set_metadata(
        {"title": title, "author": "Synthetic demo generator", "creationDate": fixed_date, "modDate": fixed_date}
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path, garbage=3, deflate=True, no_new_id=True)
    pages = len(doc)
    doc.close()
    return pages


def generate_pdfs() -> list[Path]:
    """!
    @brief Render every Markdown file in scripts/pdf_sources/ to data/sample_documents/{category}/{name}.pdf.
    @details The category comes from PDF_CATEGORY ("general" if the file is not listed).
    @return Paths of the written PDFs.
    """
    written = []
    for source in sorted(PDF_SOURCES.glob("*.md")):
        category = PDF_CATEGORY.get(source.stem, "general")
        output = DOCS_DIR / category / f"{source.stem}.pdf"
        pages = render_pdf(source, output)
        print(f"Wrote {output.relative_to(ROOT)} ({pages} pages)")
        written.append(output)
    return written


# ------------------------------------------------------------------ retail dataset

REGIONS = {"North": 1.10, "South": 0.90, "East": 1.00, "West": 1.20}
CHANNELS = {  # channel: (volume multiplier, conversion rate)
    "Online": (1.15, 0.032),
    "In-Store": (0.85, 0.21),
}
SEGMENTS = {  # segment: (volume multiplier, price discount, units per order)
    "Consumer": (1.00, 0.00, 1.2),
    "Small Business": (0.45, 0.05, 2.5),
    "Enterprise": (0.25, 0.12, 6.0),
}
PRODUCTS = {  # product: (category, list price, unit cost, base weekly units per cell)
    "Laptop": ("Electronics", 950.0, 720.0, 14),
    "Smartphone": ("Electronics", 680.0, 500.0, 22),
    "Headphones": ("Electronics", 120.0, 62.0, 40),
    "Office Chair": ("Furniture", 240.0, 150.0, 12),
    "Standing Desk": ("Furniture", 520.0, 340.0, 6),
    "Jacket": ("Apparel", 140.0, 70.0, 26),
    "Running Shoes": ("Apparel", 110.0, 58.0, 30),
    "Coffee Beans": ("Grocery", 18.0, 11.0, 160),
    "Olive Oil": ("Grocery", 14.0, 9.5, 120),
}
SEASONALITY = {  # category: monthly multipliers January..December
    "Electronics": [0.85, 0.80, 0.90, 0.90, 0.95, 0.95, 1.00, 1.05, 1.00, 1.05, 1.40, 1.60],
    "Furniture": [1.20, 1.10, 1.05, 1.00, 0.95, 0.90, 0.85, 1.05, 1.15, 1.00, 0.95, 0.90],
    "Apparel": [0.90, 0.85, 1.00, 1.05, 1.05, 0.95, 0.90, 0.95, 1.05, 1.15, 1.30, 1.35],
    "Grocery": [1.00, 0.98, 1.00, 1.00, 1.02, 1.00, 0.98, 1.00, 1.02, 1.04, 1.08, 1.15],
}
FIRST_WEEK = date(2025, 1, 6)  # first Monday of 2025
WEEKS = 52


def generate_retail_sales(seed: int = 7) -> pd.DataFrame:
    """!
    @brief Generate the weekly retail sales rows for 2025.
    @details One row per week x region x channel x product x segment. Units are Poisson-distributed
    around base units x region x channel x segment x monthly seasonality x a gentle yearly growth trend;
    orders, sessions, price and cost get small random variation. The fixed seed keeps the output deterministic.
    @param seed Random seed.
    @return The dataset (date, dimensions, units_sold, orders, sessions, revenue, cost).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for week in range(WEEKS):
        week_start = FIRST_WEEK + timedelta(weeks=week)
        trend = 1.0 + 0.004 * week  # gentle growth over the year
        for region, region_factor in REGIONS.items():
            for channel, (channel_factor, conversion) in CHANNELS.items():
                for product, (category, price, unit_cost, base_units) in PRODUCTS.items():
                    season = SEASONALITY[category][week_start.month - 1]
                    for segment, (segment_factor, discount, units_per_order) in SEGMENTS.items():
                        expected = base_units * region_factor * channel_factor * segment_factor * season * trend
                        units = int(rng.poisson(max(expected, 0.5)))
                        if units == 0:
                            orders = 0
                        else:
                            orders = max(1, int(round(units / (units_per_order * rng.uniform(0.85, 1.15)))))
                        sessions = int(round(max(orders, 1) / (conversion * rng.uniform(0.8, 1.2))))
                        realised_price = price * (1 - discount) * rng.uniform(0.95, 1.03)
                        revenue = round(units * realised_price, 2)
                        cost = round(units * unit_cost * rng.uniform(0.98, 1.02), 2)
                        rows.append(
                            {
                                "date": week_start.isoformat(),
                                "region": region,
                                "channel": channel,
                                "category": category,
                                "product": product,
                                "customer_segment": segment,
                                "units_sold": units,
                                "orders": orders,
                                "sessions": sessions,
                                "revenue": revenue,
                                "cost": cost,
                            }
                        )
    return pd.DataFrame(rows)


## Schema file content: dimensions, measures and derived measures with labels, units and synonyms.
RETAIL_SCHEMA = {
    "name": "Retail Sales",
    "synthetic": True,
    "description": (
        "Synthetic weekly retail sales for 2025 by region, sales channel, product category, product and "
        "customer segment. Each row is one week of sales for one combination; the date is the Monday that "
        "starts the week, and weeks are assigned to months and quarters by that date."
    ),
    "date_column": "date",
    "granularity": "week",
    "dimensions": {
        "region": {"label": "Region", "synonyms": ["regions", "area", "areas", "territory"]},
        "channel": {"label": "Channel", "synonyms": ["channels", "sales channel"]},
        "category": {"label": "Category", "synonyms": ["categories", "product category", "product line"]},
        "product": {"label": "Product", "synonyms": ["products", "item", "items", "sku"]},
        "customer_segment": {"label": "Customer segment", "synonyms": ["segment", "segments", "customer type"]},
    },
    "measures": {
        "revenue": {"label": "Revenue", "unit": "currency", "synonyms": ["sales", "turnover", "income"]},
        "cost": {"label": "Cost", "unit": "currency", "synonyms": ["costs", "cost of goods", "cogs"]},
        "units_sold": {"label": "Units sold", "unit": "units", "synonyms": ["units", "quantity", "volume"]},
        "orders": {"label": "Orders", "unit": "count", "synonyms": ["order", "transactions", "purchases"]},
        "sessions": {
            "label": "Sessions",
            "unit": "count",
            "synonyms": ["session", "visits", "traffic", "footfall"],
            "description": "Website sessions for the Online channel and store visits for the In-Store channel.",
        },
    },
    "derived_measures": {
        "profit": {
            "label": "Profit",
            "unit": "currency",
            "type": "difference",
            "minuend": "revenue",
            "subtrahend": "cost",
            "synonyms": ["gross profit", "margin amount"],
        },
        "profit_margin": {
            "label": "Profit margin",
            "unit": "percent",
            "type": "ratio",
            "numerator": "profit",
            "denominator": "revenue",
            "synonyms": ["margin", "gross margin", "profitability"],
        },
        "conversion_rate": {
            "label": "Conversion rate",
            "unit": "percent",
            "type": "ratio",
            "numerator": "orders",
            "denominator": "sessions",
            "synonyms": ["conversion", "conversions"],
        },
        "average_order_value": {
            "label": "Average order value",
            "unit": "currency",
            "type": "ratio",
            "numerator": "revenue",
            "denominator": "orders",
            "synonyms": ["aov", "order value", "basket size"],
        },
    },
}


def main() -> None:
    """! @brief Write the sample PDFs, the retail sales CSV and its schema file."""
    generate_pdfs()
    STRUCTURED_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_retail_sales()
    csv_path = STRUCTURED_DIR / "retail_sales.csv"
    df.to_csv(csv_path, index=False)
    print(f"Wrote {len(df)} rows to {csv_path.relative_to(ROOT)}")
    schema_path = STRUCTURED_DIR / "retail_sales.schema.json"
    schema_path.write_text(json.dumps(RETAIL_SCHEMA, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {schema_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
