#!/usr/bin/env python3
"""Helper to initialize and aggregate manual grading (RUBRIC.md).

Subcommands:
  init      --run eval/results/baseline.json --out eval/results/baseline_manual.jsonl
            Creates a blank grading template (never overwrites unless --force).
  summarize --run eval/results/baseline.json --manual eval/results/baseline_manual.jsonl
            Validates every question is graded and prints summary JSON + updates
            <run>.json with a "manual_summary" block if --write-back is passed.
"""
import argparse
import collections
import json
import os
import sys


def cmd_init(args):
    if os.path.exists(args.out) and not args.force:
        sys.exit(f"{args.out} already exists (use --force to overwrite)")
    run = json.load(open(args.run, encoding="utf-8"))
    with open(args.out, "w", encoding="utf-8") as f:
        for row in run["per_question"]:
            rec = {
                "id": row["id"],
                "type": row["type"],
                "correctness": None,
                "faithful": None,
                "citation_correct": None,
                "refused": None,
                "error_layer": None,
                "note": "",
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"initialized {len(run['per_question'])} rows -> {args.out}")


def cmd_summarize(args):
    run = json.load(open(args.run, encoding="utf-8"))
    manual = {
        r["id"]: r
        for r in (json.loads(l) for l in open(args.manual, encoding="utf-8") if l.strip())
    }
    expected_ids = [r["id"] for r in run["per_question"]]
    missing = [qid for qid in expected_ids if qid not in manual]
    if missing:
        sys.exit(f"missing manual scores for: {missing}")

    ansable = [manual[r["id"]] for r in run["per_question"] if r["type"] != "unanswerable"]
    unans = [manual[r["id"]] for r in run["per_question"] if r["type"] == "unanswerable"]

    for r in ansable:
        if r["correctness"] not in (0, 1, 2) or r["faithful"] not in (0, 1):
            sys.exit(f"{r['id']}: invalid correctness/faithful values")
    for r in unans:
        if r["refused"] not in (0, 1) or r["faithful"] not in (0, 1):
            sys.exit(f"{r['id']}: invalid refused/faithful values")

    cite_denom = [r for r in ansable if r["citation_correct"] in (0, 1)]
    err_counts = collections.Counter(
        r["error_layer"] for r in manual.values() if r.get("error_layer")
    )

    by_type = {}
    for t in ["single_fact", "paraphrase", "keyword", "multi_hop"]:
        rs = [r for r in ansable if r["type"] == t]
        if rs:
            cd = [r for r in rs if r["citation_correct"] in (0, 1)]
            by_type[t] = {
                "n": len(rs),
                "correctness_mean": round(sum(r["correctness"] for r in rs) / len(rs), 4),
                "exact_correct_rate": round(sum(r["correctness"] == 2 for r in rs) / len(rs), 4),
                "faithful_rate": round(sum(r["faithful"] for r in rs) / len(rs), 4),
                "citation_correct_rate": round(sum(r["citation_correct"] for r in cd) / len(cd), 4) if cd else None,
            }

    summary = {
        "answerable_n": len(ansable),
        "correctness_mean": round(sum(r["correctness"] for r in ansable) / len(ansable), 4),
        "exact_correct_rate": round(sum(r["correctness"] == 2 for r in ansable) / len(ansable), 4),
        "partial_or_better_rate": round(sum(r["correctness"] >= 1 for r in ansable) / len(ansable), 4),
        "answerable_faithful_rate": round(sum(r["faithful"] for r in ansable) / len(ansable), 4),
        "citation_graded_n": len(cite_denom),
        "citation_correct_rate": round(sum(r["citation_correct"] for r in cite_denom) / len(cite_denom), 4) if cite_denom else None,
        "unanswerable_n": len(unans),
        "unanswerable_refusal_rate": round(sum(r["refused"] for r in unans) / len(unans), 4) if unans else None,
        "unanswerable_faithful_rate": round(sum(r["faithful"] for r in unans) / len(unans), 4) if unans else None,
        "overall_faithful_rate": round(sum(r["faithful"] for r in manual.values()) / len(manual), 4),
        "error_layers": dict(err_counts),
        "by_type": by_type,
    }

    if args.write_back:
        run["summary"]["generation_manual"] = summary
        with open(args.run, "w", encoding="utf-8") as f:
            json.dump(run, f, ensure_ascii=False, indent=2)
        print(f"updated {args.run} with generation_manual")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("init")
    p1.add_argument("--run", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--force", action="store_true")
    p1.set_defaults(func=cmd_init)

    p2 = sub.add_parser("summarize")
    p2.add_argument("--run", required=True)
    p2.add_argument("--manual", required=True)
    p2.add_argument("--write-back", action="store_true")
    p2.set_defaults(func=cmd_summarize)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
