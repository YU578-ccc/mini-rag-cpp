# Corpus Source

`data/corpus/` 是 MiniRAG-C++ 使用的**冻结语料快照**（2026-12-27）。

| 字段 | 值 |
|---|---|
| 来源仓库 | <https://github.com/ggml-org/llama.cpp> |
| 上游 commit | `a7309679fed956cbe27856a5e013835b8c658db5` |
| commit 时间 | 2026-12-27T06:30:21+01:00 |
| 快照日期 | 2026-12-27 |
| 许可证 | MIT（Copyright (c) 2023-2026 The ggml authors；完整文本见来源仓库的 `LICENSE`） |
| 文件数 | 25 个 `.md` 文件 |
| 体积 | 约 460 KB |

## 组成

- **21 个**上游 `docs/` 顶层的 `.md` 文件；
- **4 个**从上游复制的 README：

| 本地文件名 | 上游路径 |
|---|---|
| `server-README.md` | `tools/server/README.md` |
| `retrieval-README.md` | `examples/retrieval/README.md` |
| `embedding-README.md` | `examples/embedding/README.md` |
| `llama.cpp-README.md` | `README.md` |

未包含：`docs/` 子目录里的 Markdown、代码、图片、模型权重。图片引用在纯文本检索中没有影响。

## 快照是怎么来的

上游源码已保存在 `/Users/liyufeng/My_RAG_Project/repos/llama.cpp`（浅克隆，commit 与
`project-plan/upstream-lock.json` 一致）。在 `mini-rag/` 下执行：

```bash
mkdir -p data/corpus
cp ../repos/llama.cpp/docs/*.md data/corpus/
cp ../repos/llama.cpp/tools/server/README.md data/corpus/server-README.md
cp ../repos/llama.cpp/examples/retrieval/README.md data/corpus/retrieval-README.md
cp ../repos/llama.cpp/examples/embedding/README.md data/corpus/embedding-README.md
cp ../repos/llama.cpp/README.md data/corpus/llama.cpp-README.md
find data/corpus -name '*.md' | wc -l   # 25
```

## 使用规则

1. **冻结后再评测**：不要直接修改 `data/corpus/` 中的文件；评测集（后面的 `eval/questions.jsonl`）
   的 gold chunk 引用依赖这个快照。
2. 如果要更新语料，必须新建一个快照目录/记录新 commit、更新本文件，并**重新跑所有评测**。
3. 语料里的路径（如 `server-README.md`）是后面 chunk 的 `source` 字段的值。
4. 许可证是 MIT；保留来源与版权信息即可。

## 文件数校验

```bash
find data/corpus -maxdepth 1 -type f -name '*.md' | wc -l   # 25
```
