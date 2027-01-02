#!/usr/bin/env python3
"""One-command evaluation of MiniRAG-C++ through the local `mini-rag serve` API.

Retrieval (always):   POST /api/search (top_k = max(k_list)), compute per question
                      Hit@k, Recall@k, MRR@10, nDCG@10 against evidence-derived gold.
Generation (--answers): POST /api/ask (top_k=5, prompt_budget=3000, temperature 0),
                      automatic proxies: refusal, has-citation, cited-gold rate.
Manual scores (RUBRIC.md) are aggregated separately by score_manual.py.

Usage (from mini-rag/, with 8080 / 8081 llama-server and `mini-rag serve` running):
    python3 eval/run_eval.py --name baseline --answers
Writes eval/results/<name>.json with config, per-question ranks and summary tables.
Numbers in docs must be copied from that JSON, never typed by hand.
"""
import argparse
import datetime
import json
import math
import os
import re
import statistics
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gold import evidence_groups, load_chunks, sha256_file  # noqa: E402

REFUSAL_RE = re.compile(r"资料不足|无法回答|没有(相关)?(信息|资料)|not (mentioned|provided)|cannot answer", re.I)
CITE_RE = re.compile(r"\[(\d+)\]")


def http_json(url, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def git(*args):
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except Exception:
        return "unknown"


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))
    return s[idx]


def retrieval_metrics(ranked_ids, groups, ks):
    """ranked_ids: retrieved chunk ids (rank 1 first). groups: list of sets (one per fact)."""
    gold_all = set().union(*groups) if groups else set()
    m = {}
    for k in ks:
        top = ranked_ids[:k]
        covered = [any(cid in g for cid in top) for g in groups]
        m[f"hit@{k}"] = 1.0 if any(covered) else 0.0
        m[f"recall@{k}"] = sum(covered) / len(groups)
    first = next((i + 1 for i, cid in enumerate(ranked_ids[:10]) if cid in gold_all), None)
    m["mrr@10"] = 1.0 / first if first else 0.0
    m["first_gold_rank"] = first
    # nDCG@10 with binary gain per evidence group (a group counts once, at its first hit)
    dcg, used = 0.0, set()
    for i, cid in enumerate(ranked_ids[:10]):
        for gi, g in enumerate(groups):
            if gi not in used and cid in g:
                used.add(gi)
                dcg += 1.0 / math.log2(i + 2)
                break
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(groups), 10)))
    m["ndcg@10"] = dcg / idcg if idcg else 0.0
    return m


def mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="result file name, e.g. baseline")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--chunks", default="data/chunks.jsonl", help="must match the index loaded by serve")
    ap.add_argument("--index-meta", default="data/index/meta.json")
    ap.add_argument("--serve-url", default="http://127.0.0.1:8090")
    ap.add_argument("--embed-url", default="http://127.0.0.1:8081")
    ap.add_argument("--chat-url", default="http://127.0.0.1:8080")
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--mode", default="dense", choices=["dense", "bm25", "hybrid", "hnsw"])
    ap.add_argument("--ef-search", type=int, default=50)
    ap.add_argument("--rrf-k", type=float, default=60.0)
    ap.add_argument("--rrf-candidates", type=int, default=20)
    ap.add_argument("--answers", action="store_true", help="also run /api/ask for every question")
    ap.add_argument("--ask-top-k", type=int, default=5)
    ap.add_argument("--prompt-budget", type=int, default=3000)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out-dir", default="eval/results")
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",")]
    chunks = load_chunks(args.chunks)
    questions = [json.loads(l) for l in open(args.questions, encoding="utf-8") if l.strip()]
    meta = json.load(open(args.index_meta, encoding="utf-8"))
    chunks_sha = sha256_file(args.chunks)
    default_index = chunks_sha == meta.get("chunks_sha256") and meta.get("chunk_size") == 400

    def model_id(url):
        try:
            return [m["id"] for m in http_json(url + "/v1/models")["data"]]
        except Exception as e:  # noqa: BLE001
            return f"unavailable: {e}"

    config = {
        "name": args.name,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "questions_file": args.questions,
        "questions_sha256": sha256_file(args.questions),
        "question_count": len(questions),
        "chunks_file": args.chunks,
        "chunks_sha256": chunks_sha,
        "index_meta": meta,
        "retriever": f"{args.mode} (mini-rag serve /api/search)",
        "mode": args.mode,
        "ef_search": args.ef_search if args.mode == "hnsw" else None,
        "rrf_k": args.rrf_k if args.mode == "hybrid" else None,
        "rrf_candidates": args.rrf_candidates if args.mode == "hybrid" else None,
        "embedding_models": model_id(args.embed_url),
        "chat_models": model_id(args.chat_url),
        "ks": ks,
        "answers": args.answers,
        "ask": {"top_k": args.ask_top_k, "prompt_budget": args.prompt_budget,
                "max_tokens": args.max_tokens, "temperature": 0.0, "seed": "not set"},
        "gold_rule": "evidence string verbatim in chunk text (restricted to stated source file)",
    }

    search_k = max(ks)
    rows = []
    for q in questions:
        groups = [set(g) for g in evidence_groups(q, chunks)]
        if default_index and q["type"] != "unanswerable":
            frozen = set(q["gold_chunk_ids"])
            derived = set().union(*groups)
            if frozen != derived:
                sys.exit(f"{q['id']}: frozen gold ids differ from evidence-derived ids; rebuild questions")
        search_req = {
            "question": q["question"],
            "top_k": search_k,
            "mode": args.mode,
            "ef_search": args.ef_search,
            "rrf_k": args.rrf_k,
            "rrf_candidates": args.rrf_candidates,
        }
        res = http_json(args.serve_url + "/api/search", search_req)
        ranked = [h["chunk_id"] for h in res["hits"]]
        row = {
            "id": q["id"], "type": q["type"], "question": q["question"],
            "gold_groups": [sorted(g) for g in groups],
            "retrieved": [{"rank": h["rank"], "chunk_id": h["chunk_id"], "source": h["source"],
                           "lines": [h["line_start"], h["line_end"]], "score": round(h["score"], 6),
                           "is_gold": any(h["chunk_id"] in g for g in groups)} for h in res["hits"]],
            "top1_score": round(res["hits"][0]["score"], 6) if res["hits"] else None,
            "search_ms": round(res["elapsed_ms"], 3),
            "index_search_ms": round(res.get("index_search_ms", res["elapsed_ms"]), 4),
        }
        if q["type"] != "unanswerable":
            if any(len(g) == 0 for g in groups):
                sys.exit(f"{q['id']}: an evidence group maps to no chunk in {args.chunks}")
            row.update(retrieval_metrics(ranked, groups, ks))
        if args.answers:
            a = http_json(args.serve_url + "/api/ask", {
                "question": q["question"], "top_k": args.ask_top_k,
                "mode": args.mode, "ef_search": args.ef_search,
                "rrf_k": args.rrf_k, "rrf_candidates": args.rrf_candidates,
                "prompt_budget": args.prompt_budget, "max_tokens": args.max_tokens})
            used = [h for h in a["hits"] if "citation" in h]
            cites = sorted({int(n) for n in CITE_RE.findall(a["answer"])})
            valid = [n for n in cites if 1 <= n <= len(used)]
            gold_all = set().union(*groups) if groups else set()
            cited_gold = [n for n in valid if used[n - 1]["chunk_id"] in gold_all]
            row["answer"] = {
                "text": a["answer"],
                "finish_reason": a["finish_reason"],
                "used_count": a["used_count"],
                "used_chunk_ids": [h["chunk_id"] for h in used],
                "gold_in_context": any(h["chunk_id"] in gold_all for h in used),
                "prompt_tokens": a["prompt_tokens"],
                "completion_tokens": a["usage"]["completion_tokens"],
                "timings_ms": {k: round(v, 1) for k, v in a["timings"].items()},
                "auto_refusal": bool(REFUSAL_RE.search(a["answer"])),
                "auto_has_citation": bool(cites),
                "citations": cites,
                "invalid_citations": [n for n in cites if n not in valid],
                "cited_gold": cited_gold,
            }
        rows.append(row)
        status = f"mrr={row.get('mrr@10', '-')}" if q["type"] != "unanswerable" else f"top1={row['top1_score']}"
        print(f"{q['id']} [{q['type']:12s}] {status}", flush=True)

    answerable = [r for r in rows if r["type"] != "unanswerable"]
    metric_keys = [f"hit@{k}" for k in ks] + [f"recall@{k}" for k in ks] + ["mrr@10", "ndcg@10"]

    def summarize(rs):
        return {"n": len(rs), **{k: mean(rs, k) for k in metric_keys}}

    by_type = {}
    for t in ["single_fact", "paraphrase", "keyword", "multi_hop"]:
        rs = [r for r in answerable if r["type"] == t]
        if rs:
            by_type[t] = summarize(rs)

    summary = {
        "retrieval_overall": summarize(answerable),
        "retrieval_by_type": by_type,
        "misses_at_5": [r["id"] for r in answerable if r["hit@5"] == 0],
        "top1_score": {
            "answerable_mean": mean(answerable, "top1_score"),
            "unanswerable_mean": mean([r for r in rows if r["type"] == "unanswerable"], "top1_score"),
            "answerable_min": min((r["top1_score"] for r in answerable), default=None),
            "unanswerable_max": max((r["top1_score"] for r in rows if r["type"] == "unanswerable"), default=None),
        },
        "search_latency_ms": {
            "p50": pct([r["search_ms"] for r in rows], 50),
            "p95": pct([r["search_ms"] for r in rows], 95),
            "index_only_p50": pct([r["index_search_ms"] for r in rows], 50),
            "index_only_p95": pct([r["index_search_ms"] for r in rows], 95),
            "note": "search_ms includes query embedding HTTP call (for dense/hybrid/hnsw) + index scan; index_only excludes embedding HTTP",
        },
    }
    if args.answers:
        ans = [r for r in rows if "answer" in r]
        ansable = [r for r in ans if r["type"] != "unanswerable"]
        unans = [r for r in ans if r["type"] == "unanswerable"]
        cited_total = sum(len(r["answer"]["citations"]) for r in ansable)
        total_ms = [r["answer"]["timings_ms"]["total_ms"] for r in ans]
        summary["generation_auto"] = {
            "answerable_n": len(ansable),
            "gold_in_context_rate": round(sum(r["answer"]["gold_in_context"] for r in ansable) / len(ansable), 4),
            "answerable_refusal_rate": round(sum(r["answer"]["auto_refusal"] for r in ansable) / len(ansable), 4),
            "answerable_has_citation_rate": round(sum(r["answer"]["auto_has_citation"] for r in ansable) / len(ansable), 4),
            "citation_precision_vs_gold": round(sum(len(r["answer"]["cited_gold"]) for r in ansable) / cited_total, 4) if cited_total else None,
            "invalid_citation_count": sum(len(r["answer"]["invalid_citations"]) for r in ans),
            "unanswerable_n": len(unans),
            "unanswerable_refusal_rate": round(sum(r["answer"]["auto_refusal"] for r in unans) / len(unans), 4) if unans else None,
            "ask_total_ms_p50": pct(total_ms, 50),
            "ask_total_ms_p95": pct(total_ms, 95),
            "note": "automatic proxies only (regex refusal, citation -> gold chunk). Correctness / faithfulness are manual, see RUBRIC.md",
        }

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"config": config, "summary": summary, "per_question": rows}, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
