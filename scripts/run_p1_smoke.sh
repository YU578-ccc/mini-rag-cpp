#!/usr/bin/env bash
# Re-run the five P1 smoke questions. Requires both llama-server processes and a built index.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

QUESTIONS=(
  "What does the llama-retrieval example demonstrate?"
  "How do I install llama.cpp with Homebrew?"
  "What is the main goal of llama.cpp?"
  "What does the llama-server /health endpoint return?"
  "What does the /tokenize endpoint do?"
)

mkdir -p artifacts/p1/smoke
for i in "${!QUESTIONS[@]}"; do
  n=$(printf '%02d' "$((i + 1))")
  out="artifacts/p1/smoke/q${n}.txt"
  ./build/mini-rag ask "${QUESTIONS[$i]}" --top-k 5 >"$out" 2>&1
  if ! grep -Eq '\[[0-9]+\]' "$out"; then
    echo "FAIL: Q$((i + 1)) has no [n] citation" >&2
    exit 1
  fi
  echo "OK   Q$((i + 1)) -> $out"
done

echo "Note: this overwrites qNN.txt but writes new timestamped prompt logs in artifacts/p1/ask-logs/."
echo "After running, copy the latest accepted logs to qNN.json and regenerate summary.json."
