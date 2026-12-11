"""Math-aware text normalization.

Two problems this solves:
1. PDF extraction garbles LaTeX math: the norm bars ‖v‖ come out as "kvk" (glyph 'k'
   in the CMSY font), dot products and fractions are split across lines, matrices
   become stacks of single numbers.  Font-aware fixes happen in pdfs.py; this module
   holds the glyph tables.
2. Lectures *speak* math ("A transpose A"), PDFs *write* it (AᵀA), and students type
   either ("A^T A", "A transpose"). `search_text()` adds spoken-word aliases next to
   symbols so lexical search matches across all three forms.
"""

import re
import unicodedata

# CMSY (TeX math symbol font) glyphs that PyMuPDF maps to the wrong Unicode char.
CMSY_FIX = {"k": "‖", "j": "|", "?": "⊥", "�": "", "\u0001": "·", "\u0003": "*"}

# Bracket pieces from CMEX (big delimiters) carry no meaning once flattened to text.
BRACKET_PIECES = set("⎡⎢⎣⎤⎥⎦⎛⎜⎝⎞⎟⎠⎧⎨⎩⎫⎬⎭⎪")

# symbol -> spoken words appended for search
SYMBOL_ALIASES = [
    (re.compile(r"‖[^‖]{1,20}‖"), " norm length "),
    (re.compile(r"(\^T|ᵀ|\^\{T\})"), " transpose "),
    (re.compile(r"(\^-1|⁻¹|\^\{-1\})"), " inverse "),
    (re.compile(r"·"), " dot product "),
    (re.compile(r"⊥"), " perpendicular orthogonal "),
    (re.compile(r"λ"), " lambda eigenvalue "),
    (re.compile(r"√"), " square root "),
    (re.compile(r"\bdet\b"), " determinant "),
    (re.compile(r"\bR\^?n\b"), " R n space "),
]

# spoken form -> canonical token (used for both chunks and queries)
SPOKEN = [
    (re.compile(r"\b([A-Za-z])\s*\^\s*T\b"), r"\1 transpose"),
    (re.compile(r"\b([A-Za-z])\s*\^\s*\(?-1\)?"), r"\1 inverse"),
    (re.compile(r"\blambdas?\b", re.I), "lambda"),
    (re.compile(r"\beigen ?values?\b", re.I), "eigenvalue"),
    (re.compile(r"\beigen ?vectors?\b", re.I), "eigenvector"),
    (re.compile(r"\bnull ?space\b", re.I), "nullspace"),
    (re.compile(r"\bgram[- ]schmidt\b", re.I), "gram-schmidt"),
    (re.compile(r"\bsvd\b", re.I), "singular value decomposition"),
    (re.compile(r"\blu\b(?= (factorization|decomposition))", re.I), "A = LU"),
]


def clean_glyphs(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\xad", "")  # soft hyphen from TeX line breaks
    text = "".join(ch for ch in text if ch == "\n" or ch.isprintable() or ch == "\t")  # NUL etc. break Postgres
    text = "".join(ch for ch in text if ch not in BRACKET_PIECES)
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def canonicalize(text: str) -> str:
    for pat, rep in SPOKEN:
        text = pat.sub(rep, text)
    return text


def search_text(text: str) -> str:
    """Text used for indexing: canonical spoken forms + aliases for math symbols."""
    text = canonicalize(text)
    extra = []
    for pat, words in SYMBOL_ALIASES:
        if pat.search(text):
            extra.append(words.strip())
    return text + ("\n[math: " + "; ".join(dict.fromkeys(extra)) + "]" if extra else "")
