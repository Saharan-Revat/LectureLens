"""Turn WebVTT captions into timestamped chunks.

Caption cues are 2-5 s fragments that cut sentences in half. We merge cues into
windows of ~TARGET_WORDS, end windows on a sentence boundary where possible, and
keep OVERLAP_WORDS from the previous window so an explanation that straddles a
boundary is still retrievable. Each chunk keeps the start time of its first cue so
the UI can jump the video player there.
"""

import re
from dataclasses import dataclass

import webvtt

TARGET_WORDS = 220
MAX_WORDS = 300
OVERLAP_WORDS = 40


@dataclass
class Cue:
    start: float
    end: float
    text: str


def _secs(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def read_cues(path: str) -> list[Cue]:
    cues = []
    for c in webvtt.read(path):
        text = re.sub(r"\s+", " ", c.text).strip()
        if text:
            cues.append(Cue(_secs(c.start), _secs(c.end), text))
    return cues


def chunk_cues(cues: list[Cue]) -> list[dict]:
    chunks, buf = [], []
    words = 0

    def flush():
        nonlocal buf, words
        text = " ".join(c.text for c in buf)
        chunks.append({"start_sec": round(buf[0].start, 1), "end_sec": round(buf[-1].end, 1), "text": text})
        # overlap: carry trailing cues worth ~OVERLAP_WORDS into the next window
        carry, n = [], 0
        for c in reversed(buf):
            n += len(c.text.split())
            carry.insert(0, c)
            if n >= OVERLAP_WORDS:
                break
        buf, words = carry, n

    for cue in cues:
        buf.append(cue)
        words += len(cue.text.split())
        sentence_end = cue.text.rstrip().endswith((".", "?", "!"))
        if (words >= TARGET_WORDS and sentence_end) or words >= MAX_WORDS:
            flush()
    if buf and words > OVERLAP_WORDS:
        flush()
    return chunks
