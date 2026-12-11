"""Math-aware PDF extraction for TeX-generated course PDFs.

Plain `page.get_text()` follows the PDF content stream, which for TeX output puts
superscripts, dot operators and matrix entries on their own "lines". We instead
collect every span with its font and bounding box, fix glyphs by font (CMSY 'k' is
really the norm bar ‖), then rebuild visual lines by vertical overlap and sort by x.
Matrices come out row by row ("1 4 7") instead of one number per line.
"""

import re

import pymupdf

from .math_text import CMSY_FIX, clean_glyphs

LINE_TOL = 3.5  # points: spans whose vertical centres differ less share a line
CHUNK_CHARS = 1400
MIN_CHUNK_CHARS = 80

# OCW appends a citation/terms footer page to every PDF. It matches almost any
# "about this lecture/course" question and crowds out real content, so drop it.
BOILERPLATE = [
    re.compile(r"MIT OpenCourseWare\s*\n?\s*https?://ocw\.mit\.edu", re.I),
    re.compile(r"For information about citing these materials.*?(ocw\.mit\.edu/terms\s*\.?)", re.I | re.S),
]


def strip_boilerplate(text: str) -> str:
    for pat in BOILERPLATE:
        text = pat.sub("", text)
    return text.strip()


def _span_text(span) -> str:
    t = span["text"]
    if span["font"].startswith("CMSY"):
        t = "".join(CMSY_FIX.get(ch, ch) for ch in t)
    # small "T" / "-1" spans are transpose / inverse superscripts: A T -> A^T
    if span["size"] < 9 and t.strip().replace("−", "-") in {"T", "-1"}:
        t = "^" + t.strip().replace("−", "-")
    return t


def page_lines(page) -> list[str]:
    spans = []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                if s["text"].strip():
                    x0, y0, x1, y1 = s["bbox"]
                    spans.append(((y0 + y1) / 2, x0, _span_text(s)))
    spans.sort()
    lines, cur, cur_y = [], [], None
    for y, x, t in spans:
        if cur_y is not None and abs(y - cur_y) > LINE_TOL:
            lines.append(cur)
            cur = []
        cur.append((x, t))
        cur_y = y if not cur[:-1] else cur_y
    if cur:
        lines.append(cur)
    out = []
    for ln in lines:
        text = " ".join(t for _, t in sorted(ln))
        text = re.sub(r"\s+\^", "^", text)  # attach superscripts
        text = clean_glyphs(text)
        if text and not re.fullmatch(r"\d{1,3}", text):  # drop bare page numbers
            out.append(text)
    return out


def chunk_pdf(path: str) -> list[dict]:
    """One or more chunks per page; chunks never cross pages so citations stay exact."""
    doc = pymupdf.open(path)
    chunks = []
    for pno, page in enumerate(doc, start=1):
        buf = ""
        for line in strip_boilerplate("\n".join(page_lines(page))).splitlines():
            if len(buf) + len(line) > CHUNK_CHARS and buf:
                chunks.append({"page": pno, "text": buf.strip()})
                buf = buf[-200:]  # small overlap within the page
            buf += line + "\n"
        if len(buf.strip()) >= MIN_CHUNK_CHARS:
            chunks.append({"page": pno, "text": buf.strip()})
    return chunks
