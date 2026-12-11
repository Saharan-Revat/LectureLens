"""Build data/processed/chunks.jsonl from the unzipped OCW course.

Run:  uv run python scripts/build_chunks.py
"""

import glob
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lecturelens.ingest.math_text import search_text  # noqa: E402
from lecturelens.ingest.pdfs import chunk_pdf  # noqa: E402
from lecturelens.ingest.transcripts import chunk_cues, read_cues  # noqa: E402

COURSE = "mit-18.06-s10"
ROOT = "data/raw/ocw"
OUT = "data/processed/chunks.jsonl"
STATIC = f"{ROOT}/static_resources"


def chunk_id(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def lecture_sort_key(title: str):
    m = re.match(r"Lecture (\d+)(b?)", title)
    return (int(m.group(1)), m.group(2)) if m else (999, "")


def main():
    resources = [json.load(open(f)) for f in glob.glob(f"{ROOT}/resources/*/data.json")]
    out = []

    # 1. lecture captions
    lectures = [r for r in resources if r.get("resourcetype") == "Video" and r["title"].startswith("Lecture")]
    for r in sorted(lectures, key=lambda r: lecture_sort_key(r["title"])):
        caps = [c for c in r["video_files"]["video_captions_resources"] if c["language"] == "en"]
        vtt = f"{STATIC}/{caps[0]['file'].split('/')[-1]}"
        yt = r["video_metadata"]["youtube_id"]
        lec = r["title"].split(":")[0].replace("Lecture ", "")
        for i, c in enumerate(chunk_cues(read_cues(vtt))):
            out.append({
                "id": chunk_id(COURSE, yt, i),
                "course_id": COURSE,
                "source_type": "video",
                "source_title": r["title"],
                "lecture": lec,
                "youtube_id": yt,
                "start_sec": c["start_sec"],
                "end_sec": c["end_sec"],
                "page": None,
                "url": f"https://www.youtube.com/watch?v={yt}&t={int(c['start_sec'])}s",
                "text": c["text"],
                "search_text": search_text(c["text"]),
            })

    # 2. course PDFs (problem sets, exams, notes); skip transcript PDFs, captions cover them
    pdf_titles = {}
    for r in resources:
        f = r.get("file") or ""
        if f.endswith(".pdf"):
            pdf_titles[f.split("/")[-1]] = r["title"]
    for path in sorted(glob.glob(f"{STATIC}/*.pdf")):
        name = os.path.basename(path)
        if re.search(r"_L\d+b?\.pdf$|transcript\.pdf$", name) or re.search(r"_[A-Za-z0-9_-]{11}\.pdf$", name) and "MIT18" not in name:
            continue
        title = pdf_titles.get(name, name.split("_", 1)[-1])
        for i, c in enumerate(chunk_pdf(path)):
            out.append({
                "id": chunk_id(COURSE, name, i),
                "course_id": COURSE,
                "source_type": "pdf",
                "source_title": title,
                "lecture": None,
                "youtube_id": None,
                "start_sec": None,
                "end_sec": None,
                "page": c["page"],
                "url": f"https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/{name}#page={c['page']}",
                "text": c["text"],
                "search_text": search_text(c["text"]),
            })

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_vid = sum(r["source_type"] == "video" for r in out)
    print(f"wrote {len(out)} chunks ({n_vid} video, {len(out) - n_vid} pdf) -> {OUT}")


if __name__ == "__main__":
    main()
