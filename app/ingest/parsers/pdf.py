"""PDF parser (pdfplumber). Promotes bold/larger-font heading lines to markdown `#` / `##`
headings so the heading-aware chunker splits PDFs into sections just like markdown and DOCX."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path


def _format_page(page, seen_h1: list[bool]) -> str:
    words = page.extract_words(extra_attrs=["fontname", "size"]) or []
    if not words:
        return (page.extract_text() or "").strip()

    sizes = sorted(float(w.get("size", 0)) for w in words)
    body_size = sizes[len(sizes) // 2]

    lines_by_top: dict[int, list[dict]] = defaultdict(list)
    for w in words:
        lines_by_top[round(float(w["top"]) / 2) * 2].append(w)

    out: list[str] = []
    for top in sorted(lines_by_top):
        row = sorted(lines_by_top[top], key=lambda w: float(w["x0"]))
        text = " ".join(w["text"] for w in row).strip()
        if not text:
            continue
        is_bold = all("bold" in str(w.get("fontname", "")).lower() for w in row)
        max_size = max(float(w.get("size", 0)) for w in row)
        is_heading = (is_bold or max_size > body_size + 0.5) and len(text) <= 100
        if is_heading:
            if not seen_h1[0]:
                seen_h1[0] = True
                out.append(f"# {text}")
            else:
                out.append(f"## {text}")
        else:
            out.append(text)
    return "\n".join(out)


def parse(path: Path) -> str:
    import pdfplumber  # heavy import, only needed when a PDF is actually ingested

    seen_h1 = [False]
    with pdfplumber.open(path) as pdf:
        pages = [_format_page(page, seen_h1) for page in pdf.pages]
    return "\n\n".join(p for p in pages if p)
