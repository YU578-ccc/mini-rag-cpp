#!/usr/bin/env python3
"""Freeze eval/questions.jsonl from the human-reviewed draft file.

Input : eval/drafts/questions_draft.jsonl  (one object per line; no ids yet)
Output: eval/questions.jsonl                (ids + gold_groups + gold_chunk_ids)

Checks (fails loudly, never silently drops a question):
  * every evidence string is found verbatim in >= 1 chunk of the stated source file
  * unanswerable questions have no evidence
  * duplicate questions
Prints a type distribution and any evidence that matches > 2 chunks (ambiguity warning).
This script only reads chunks.jsonl; it never calls the retriever, so gold labels are
independent of retrieval results.
"""
import argparse
import collections
import json
import sys

from gold import evidence_groups, load_chunks, sha256_file

TYPES = ["single_fact", "paraphrase", "keyword", "multi_hop", "unanswerable"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default="eval/drafts/questions_draft.jsonl")
    ap.add_argument("--chunks", default="data/chunks.jsonl")
    ap.add_argument("--out", default="eval/questions.jsonl")
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()

    chunks = load_chunks(args.chunks)
    drafts = [json.loads(l) for l in open(args.draft, encoding="utf-8") if l.strip()]
    errors, warnings, out, seen = [], [], [], set()

    for n, q in enumerate(drafts, 1):
        qid = f"q{n:03d}"
        if q["type"] not in TYPES:
            errors.append(f"{qid}: bad type {q['type']}")
        key = q["question"].strip().lower()
        if key in seen:
            errors.append(f"{qid}: duplicate question")
        seen.add(key)
        groups = evidence_groups(q, chunks)
        if q["type"] == "unanswerable":
            if q.get("evidence"):
                errors.append(f"{qid}: unanswerable question must not have evidence")
        else:
            if not q.get("evidence"):
                errors.append(f"{qid}: answerable question has no evidence")
            if q["type"] == "multi_hop" and len(q["evidence"]) < 2:
                errors.append(f"{qid}: multi_hop needs >= 2 evidence strings")
            for ev, ids in zip(q["evidence"], groups):
                if not ids:
                    errors.append(f"{qid}: evidence not found verbatim: {ev!r}")
                elif len(ids) > 2:
                    warnings.append(f"{qid}: evidence matches {len(ids)} chunks: {ev!r}")
        gold_ids = sorted({cid for g in groups for cid in g})
        out.append({
            "id": qid,
            "question": q["question"],
            "type": q["type"],
            "source": q.get("source", ""),
            "evidence": q.get("evidence", []),
            "gold_groups": groups,
            "gold_chunk_ids": gold_ids,
            "answer_notes": q["answer_notes"],
            "version": args.version,
        })

    for w in warnings:
        print("WARN ", w)
    if errors:
        for e in errors:
            print("ERROR", e)
        sys.exit(1)

    with open(args.out, "w", encoding="utf-8") as f:
        for q in out:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    dist = collections.Counter(q["type"] for q in out)
    total = len(out)
    print(f"wrote {total} questions -> {args.out}")
    print(f"chunks.jsonl sha256 = {sha256_file(args.chunks)}")
    for t in TYPES:
        print(f"  {t:13s} {dist[t]:3d}  ({dist[t] / total:.0%})")


if __name__ == "__main__":
    main()
