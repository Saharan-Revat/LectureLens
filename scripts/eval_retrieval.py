"""Retrieval eval: hit@5 and MRR@10 for BM25, dense (Gemini) and hybrid (RRF).

Run:  uv run python scripts/eval_retrieval.py            (BM25 only, no key needed)
      uv run python scripts/eval_retrieval.py --dense    (adds dense + hybrid; needs GEMINI_API_KEY)
Gold labels are lecture ids ("L16") or PDF titles; a hit = any top-k chunk from a gold source.
Out-of-scope questions are excluded here (they test answer refusal on Day 2).
"""

import argparse
import json
import os
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lecturelens.ingest.math_text import canonicalize  # noqa: E402

K = 5


def tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", canonicalize(s).lower())


def source_key(c) -> str:
    return f"L{c['lecture']}" if c["source_type"] == "video" else c["source_title"]


def rrf(*rankings, k=60, weights=None):
    score = {}
    for r, w in zip(rankings, weights or [1] * len(rankings)):
        for rank, i in enumerate(r):
            score[i] = score.get(i, 0) + w / (k + rank + 1)
    return sorted(score, key=score.get, reverse=True)


def metrics(ranked_sources, gold):
    hit = any(s in gold for s in ranked_sources[:K])
    rr = next((1 / (i + 1) for i, s in enumerate(ranked_sources[:10]) if s in gold), 0)
    return hit, rr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", action="store_true")
    args = ap.parse_args()

    chunks = [json.loads(l) for l in open("data/processed/chunks.jsonl")]
    qs = [json.loads(l) for l in open("eval/questions.jsonl")]
    qs = [q for q in qs if q["gold"]]
    keys = [source_key(c) for c in chunks]
    bm25 = BM25Okapi([tok(c["search_text"]) for c in chunks])

    methods = {"bm25": []}
    if args.dense:
        from lecturelens.embeddings import embed_documents, embed_query
        D = np.array(embed_documents([c["search_text"] for c in chunks]))
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        methods |= {"dense": [], "hybrid": [], "hyb_w.5": [], "hyb_w.25": []}

    for q in qs:
        b = list(np.argsort(-bm25.get_scores(tok(q["q"])))[:50])
        runs = {"bm25": b}
        if args.dense:
            v = np.array(embed_query(q["q"]))
            d = list(np.argsort(-(D @ (v / np.linalg.norm(v))))[:50])
            runs |= {"dense": d, "hybrid": rrf(b, d), "hyb_w.5": rrf(b, d, weights=[0.5, 1]),
                     "hyb_w.25": rrf(b, d, weights=[0.25, 1])}
        for m, r in runs.items():
            hit, rr = metrics([keys[i] for i in r], set(q["gold"]))
            methods[m].append((q, hit, rr))

    print(f"{len(qs)} in-scope questions\n")
    print(f"{'method':8} {'hit@5':>7} {'MRR@10':>7}   hit@5 en / multilingual")
    for m, res in methods.items():
        en = [h for q, h, _ in res if q["lang"] == "en"]
        ml = [h for q, h, _ in res if q["lang"] != "en"]
        print(f"{m:8} {np.mean([h for _, h, _ in res]):7.2f} {np.mean([r for _, _, r in res]):7.2f}"
              f"   {np.mean(en):.2f} / {np.mean(ml):.2f}")
    print("\nmisses (" + ", ".join(methods) + "):")
    for i, q in enumerate(qs):
        miss = [m for m in methods if not methods[m][i][1]]
        if miss:
            print(f"  {q['id']} [{','.join(miss)}] {q['q']}")


if __name__ == "__main__":
    main()
