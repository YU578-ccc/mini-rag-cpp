#!/usr/bin/env python3
"""P4 ablation experiments:
1) Top-k ablation (k=1, 3, 5, 10) under Hybrid RRF on a fixed 12-question stratified subset
   (3 per answerable type) + full 53-question retrieval metrics from p3_hybrid_rrf.json.
2) Context budget truncation test (k=10, prompt_budget=3000 vs 1500).
3) Evidence ordering test (k=5, reorder=none vs lost_in_middle).
4) Refusal threshold sweep (Dense & Hybrid RRF over all 60 questions).
Saves raw JSON to eval/results/p4_ablation.json.
"""
import json
import math
import os
import re
import urllib.request

SERVE = "http://127.0.0.1:8090"
SUBSET_IDS = [
    "q001", "q014", "q016",  # single_fact
    "q025", "q029", "q032",  # paraphrase
    "q037", "q042", "q043",  # keyword
    "q046", "q047", "q051",  # multi_hop
]
CITE_RE = re.compile(r"\[(\d+)\]")


def post_json(path, payload):
    req = urllib.request.Request(
        SERVE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


def pct(vals, p):
    s = sorted(vals)
    return round(s[min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))], 1)


def run_ask_cfg(qs, top_k, prompt_budget=3000, reorder="none", mode="hybrid"):
    rows = []
    for q in qs:
        res = post_json("/api/ask", {
            "question": q["question"],
            "top_k": top_k,
            "mode": mode,
            "prompt_budget": prompt_budget,
            "max_tokens": 512,
            "dedup": True,
            "reorder": reorder,
        })
        used = [h for h in res["hits"] if "citation" in h]
        gold_all = set(q["gold_chunk_ids"])
        cites = sorted({int(n) for n in CITE_RE.findall(res["answer"])})
        valid = [n for n in cites if 1 <= n <= len(used)]
        cited_gold = [n for n in valid if used[n - 1]["chunk_id"] in gold_all]
        rows.append({
            "id": q["id"],
            "type": q["type"],
            "used_count": res["used_count"],
            "dropped_by_budget": top_k - res["used_count"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["usage"]["completion_tokens"],
            "gold_in_context": any(h["chunk_id"] in gold_all for h in used),
            "all_gold_groups_in_context": all(
                any(h["chunk_id"] in set(g) for h in used) for g in q["gold_groups"]
            ),
            "has_citation": bool(cites),
            "citations": cites,
            "cited_gold": cited_gold,
            "total_ms": round(res["timings"]["total_ms"], 1),
            "gen_ms": round(res["timings"]["generation_ms"], 1),
        })
    n = len(rows)
    total_cites = sum(len(r["citations"]) for r in rows)
    return {
        "config": {"mode": mode, "top_k": top_k, "prompt_budget": prompt_budget, "reorder": reorder, "n": n},
        "summary": {
            "avg_used_count": round(sum(r["used_count"] for r in rows) / n, 2),
            "truncated_queries": sum(1 for r in rows if r["dropped_by_budget"] > 0),
            "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / n, 1),
            "gold_in_context_rate": round(sum(r["gold_in_context"] for r in rows) / n, 4),
            "all_groups_in_context_rate": round(sum(r["all_gold_groups_in_context"] for r in rows) / n, 4),
            "has_citation_rate": round(sum(r["has_citation"] for r in rows) / n, 4),
            "citation_precision_vs_gold": round(sum(len(r["cited_gold"]) for r in rows) / total_cites, 4) if total_cites else 0.0,
            "ask_total_ms_p50": pct([r["total_ms"] for r in rows], 50),
            "ask_total_ms_p95": pct([r["total_ms"] for r in rows], 95),
        },
        "per_question": rows,
    }


def main():
    all_qs = {q["id"]: q for q in (json.loads(l) for l in open("eval/questions.jsonl", encoding="utf-8"))}
    subset = [all_qs[qid] for qid in SUBSET_IDS]

    out = {"subset_ids": SUBSET_IDS, "top_k_ablation": {}, "budget_ablation": {}, "reorder_ablation": {}}
    for k in [1, 3, 5, 10]:
        print(f"running top_k={k} (budget=3000)...", flush=True)
        out["top_k_ablation"][f"k{k}"] = run_ask_cfg(subset, top_k=k, prompt_budget=3000, reorder="none")

    print("running budget=1500 (top_k=10)...", flush=True)
    out["budget_ablation"]["k10_budget3000"] = out["top_k_ablation"]["k10"]
    out["budget_ablation"]["k10_budget1500"] = run_ask_cfg(subset, top_k=10, prompt_budget=1500, reorder="none")

    print("running reorder=lost_in_middle (top_k=5)...", flush=True)
    out["reorder_ablation"]["k5_desc"] = out["top_k_ablation"]["k5"]
    out["reorder_ablation"]["k5_lost_in_middle"] = run_ask_cfg(subset, top_k=5, prompt_budget=3000, reorder="lost_in_middle")

    # Refusal threshold sweep over all 60 questions from P3 results
    sweep = {}
    for name, ths in [
        ("p3_dense_flat", [0.65, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80]),
        ("p3_hybrid_rrf", [0.028, 0.030, 0.031, 0.032, 0.0325]),
    ]:
        d = json.load(open(f"eval/results/{name}.json", encoding="utf-8"))
        ans = [r for r in d["per_question"] if r["type"] != "unanswerable"]
        unans = [r for r in d["per_question"] if r["type"] == "unanswerable"]
        sweep[name] = []
        for th in ths:
            tp = sum(1 for r in unans if (r["top1_score"] or 0) < th)
            fp = sum(1 for r in ans if (r["top1_score"] or 0) < th)
            sweep[name].append({
                "threshold": th,
                "unans_refused": tp,
                "unans_total": len(unans),
                "unans_refusal_rate": round(tp / len(unans), 4),
                "ans_false_refused": fp,
                "ans_total": len(ans),
                "ans_false_refusal_rate": round(fp / len(ans), 4),
            })
    out["refusal_threshold_sweep"] = sweep

    # Disk / meta sizes
    meta = json.load(open("data/index/meta.json", encoding="utf-8"))
    out["system_footprint"] = {
        "vectors_f32_bytes": os.path.getsize("data/index/vectors.f32"),
        "chunks_jsonl_bytes": os.path.getsize("data/chunks.jsonl"),
        "meta_json_bytes": os.path.getsize("data/index/meta.json"),
        "chunk_count": meta["chunk_count"],
        "dim": meta["dim"],
    }

    with open("eval/results/p4_ablation.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("=== TOP-K SUMMARY ===")
    for k, v in out["top_k_ablation"].items():
        print(k, v["summary"])
    print("=== BUDGET SUMMARY ===")
    for k, v in out["budget_ablation"].items():
        print(k, v["summary"])
    print("=== REORDER SUMMARY ===")
    for k, v in out["reorder_ablation"].items():
        print(k, v["summary"])


if __name__ == "__main__":
    main()
