"""
Render data/pdf_source/company_policies.md into data/sample_docs/company_policies.pdf.

The sample knowledge base ships one PDF so that page-level citations can be
demonstrated (Markdown files have sections, not pages). The PDF is generated
from Markdown so its text stays reviewable in Git. Re-run this script after
editing the Markdown source, then re-run `python ingest.py`.

Usage:
    python scripts/build_sample_pdf.py
"""
import html
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "pdf_source" / "company_policies.md"
TARGET = ROOT / "data" / "sample_docs" / "company_policies.pdf"

PAGE = pymupdf.paper_rect("a4")
MARGIN = 60
CSS = """
* { font-family: sans-serif; }
h1 { font-size: 18px; margin-bottom: 6px; }
h2 { font-size: 14px; margin-top: 14px; margin-bottom: 4px; }
p { font-size: 11px; line-height: 1.45; margin-bottom: 6px; }
"""


def markdown_to_html(text: str) -> str:
    """Tiny Markdown subset (headings + paragraphs) - all the source uses."""
    parts = []
    # Each "## " section starts on a new page pair boundary via page breaks
    # every two sections, so the PDF has several pages to cite.
    section = 0
    for block in re.split(r"\n\s*\n", text.strip()):
        block = block.strip()
        if block.startswith("## "):
            section += 1
            style = ' style="page-break-before: always"' if section > 1 and section % 2 == 1 else ""
            parts.append(f"<h2{style}>{html.escape(block[3:])}</h2>")
        elif block.startswith("# "):
            parts.append(f"<h1>{html.escape(block[2:])}</h1>")
        else:
            parts.append(f"<p>{html.escape(' '.join(block.split()))}</p>")
    return "\n".join(parts)


def build(source: Path = SOURCE, target: Path = TARGET) -> int:
    story = pymupdf.Story(html=markdown_to_html(source.read_text(encoding="utf-8")), user_css=CSS)
    where = PAGE + (MARGIN, MARGIN, -MARGIN, -MARGIN)
    writer = pymupdf.DocumentWriter(str(target))
    more = True
    while more:
        device = writer.begin_page(PAGE)
        more, _ = story.place(where)
        story.draw(device)
        writer.end_page()
    writer.close()

    # Fixed metadata keeps the file stable between rebuilds and gives the
    # metadata chunk (see src/retrieval.py) a meaningful title.
    doc = pymupdf.open(str(target))
    doc.set_metadata({
        "title": "LumenVault Company Policies Handbook (fictional sample)",
        "author": "LumenVault People & Legal Teams (fictional)",
        "subject": "Data retention, privacy, security, acceptable use, and employee policies",
        "keywords": "fictional, sample, policies, handbook",
        "creator": "scripts/build_sample_pdf.py",
        "producer": "PyMuPDF",
        "creationDate": "D:20260301000000Z",
        "modDate": "D:20260301000000Z",
    })
    doc.save(str(target) + ".tmp", garbage=4, deflate=True, no_new_id=True)
    pages = doc.page_count
    doc.close()
    Path(str(target) + ".tmp").replace(target)
    return pages


if __name__ == "__main__":
    n = build()
    print(f"Wrote {TARGET.relative_to(ROOT)} ({n} pages)")
    sys.exit(0)
