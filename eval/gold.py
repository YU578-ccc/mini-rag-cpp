"""Shared helpers: map verbatim evidence strings to chunk ids.

Gold is defined by *evidence text*, not by a fixed chunk id, so the same question set
still works after re-chunking (P4 chunk-size ablation). For the default index
(chunk 400 / overlap 80) the derived ids are also frozen in questions.jsonl.
"""
import hashlib
import json


def load_chunks(path):
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def evidence_groups(question, chunks):
    """One group per evidence string: the set of chunk ids whose text contains it.

    A question is answered when every group has at least one chunk retrieved
    (Recall), and "hit" when any group does. Restricting by source file avoids
    accidental matches of short strings in unrelated files.
    """
    sources = [s for s in question.get("source", "").split("+") if s]
    groups = []
    for i, ev in enumerate(question.get("evidence", [])):
        src = sources[i] if len(sources) == len(question["evidence"]) else None
        ids = [
            c["chunk_id"]
            for c in chunks
            if ev in c["text"] and (src is None or c["source"] == src)
        ]
        groups.append(ids)
    return groups
