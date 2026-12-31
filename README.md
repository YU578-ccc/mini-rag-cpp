# MiniRAG-C++

A small, evaluable local document RAG engine written in C++ on top of llama.cpp.
It answers questions over a frozen snapshot of llama.cpp documentation, with numbered citations.

> 目标：把 RAG 的每个环节做对、量出来、讲清楚；为 7–8 分钟专业问答提供可验证的项目材料（无现场演示）。

## 当前状态（2026-12-31）

- ✅ **P0 完成**：环境、模型、两个 llama-server（8080 chat / 8081 embedding）、语料冻结、设计文档。
- ✅ **P1 完成**：Markdown chunker → `/v1/embeddings` → Flat 余弦检索 → prompt → chat → 带引用回答 → CLI。
- ⏳ **P2 尚未开始**：正式评测集（60 题）与定量指标。
- 验收记录：[artifacts/p1/verification.md](artifacts/p1/verification.md)。llama.cpp 在 `../build/llama.cpp/bin/`，模型在 `../models/`（均不进 git）。

## 快速开始

以下命令在 `mini-rag/` 目录执行。需要两个本机 llama-server 已运行（端口 8081 / 8080）。

```bash
# 终端 A：embedding（从工作区根目录启动）
../build/llama.cpp/bin/llama-server -m ../models/bge-base-en-v1.5-f16.gguf \
  --embedding --pooling cls --host 127.0.0.1 --port 8081 -ngl 99

# 终端 B：chat
../build/llama.cpp/bin/llama-server -m ../models/qwen2.5-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 -c 4096 -ngl 99

# 构建与测试
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure

# 建索引：25 个 Markdown -> 581 chunks / 768 维
./build/mini-rag index --corpus data/corpus --out data/index --chunks data/chunks.jsonl

# 检索（不生成）
./build/mini-rag search "How is llama-retrieval used?" --top-k 5

# 完整 RAG，带引用；日志默认写入 artifacts/p1/ask-logs/
./build/mini-rag ask "What does the llama-retrieval example demonstrate?" --top-k 5
```

`ask` 输出示例（真实 smoke 结果）：

```text
根据资料[1]，llama-retrieval 示例演示了基于余弦相似度的简单检索技术。

--- Sources ---
[1] chunk=5496db8fc231976a | 来源: retrieval-README.md | 标题: llama.cpp/examples/retrieval | 行: 1-6 | score=0.8146
...
```

## 可视化检验台（mini-rag serve）

```bash
# 需要 8081 embedding / 8080 chat 已运行，并且已建好 data/index
./build/mini-rag serve --port 8090
# 浏览器打开 http://127.0.0.1:8090
```

这是一个只监听 `127.0.0.1` 的本地 Web 仪表盘，使用原生的 HTML/CSS/JS（无 CDN、无外部依赖），
调用的就是与 CLI 相同的检索、prompt 与 chat 逻辑：

- **问答实验台**：输入问题或点示例 → 仅检索 Top-K / 生成回答 → 看分数条、来源、行号、token 数；
  展开 chunk 原文；查看模型实际看到的 prompt；点击回答里的 `[n]` 定位到来源卡片。
- **Chunk 浏览器**：按来源筛选、文本搜索、分页；展开看每个 chunk 的原文、chunk_id、行号、token。
- **索引 / 语料**：P1 流程图、索引参数、25 个来源的 chunk 数分布（点击来源跳到过滤后的 chunk 列表）。

API：`GET /api/meta`、`GET /api/health`、`GET /api/chunks?source=&q=&limit=&offset=`、
`POST /api/search`（`{"question":"...","top_k":5}`）、`POST /api/ask`（额外 `prompt_budget`）。

![问答实验台](artifacts/p1/dashboard-ask.png)

## P1 实现与结果

| 模块 | 文件 | 说明 |
|---|---|---|
| Chunker | `src/chunker.{h,cpp}` | ATX 标题路径、fence 保护、token 滑窗；长行按 token 再切；chunk_id + content_sha256 |
| Embedding | `src/embedding_client.{h,cpp}` | `/v1/embeddings` 批量请求、L2 归一化、`/tokenize` 计数缓存 |
| 检索 | `src/vector_index.{h,cpp}` | Flat 余弦 top-k，f32 磁盘读写 |
| Prompt | `src/prompt.{h,cpp}` | 只据资料回答、来源编号、按 chat tokenizer 预算裁剪 |
| Chat | `src/chat_client.{h,cpp}` | `/v1/chat/completions` |
| CLI | `src/main.cpp` | `index` / `search` / `ask` |
| 测试 | `tests/` | `ctest` 2/2 通过 |
| 依赖 | `third_party/` | cpp-httplib、nlohmann/json、SHA-256（vendored，走 `vendor/` 离线构建） |

**Index 数字**：25 个语料文件 → 581 chunks；dim=768；chunk_size=400 / overlap=80；
总 token 150,909，平均 259.7，最大 400；chunks.jsonl 619 KB、vectors.f32 1.7 MB。
`SOURCE.md` 是元数据，不参与切块。

**P1 smoke**：5 题（top_k=5）全部有依据回答且 `[1]` 引用命中 gold chunk。
问题、分数、完整答案与 prompt 日志在 [artifacts/p1/smoke/](artifacts/p1/smoke/)；
详细验收见 [artifacts/p1/verification.md](artifacts/p1/verification.md)。

## 关键设计

- 生成输入只有 `chunk.text`；chunk 文本包含其标题行，`heading_path` 和行号另外存元数据。
- embedding L2 归一化后，Flat 索引直接用内积算余弦；不改用 HNSW（那是 P3 的可选对照）。
- `ask` 的 prompt 由 chat 模型的 `/tokenize` 计 token，默认 budget 3000；超预算时按排名从后往前丢 chunk。
- 引用编号对应 prompt 中的 `[n]`；`--- Sources ---` 列出 chunk_id / source / heading / 行号 / score。
- 任何 prompt/answer 都会保存 JSON 日志（`--log-dir`，默认 `artifacts/p1/ask-logs/`）。

## 可复现性与注意点

- 同一份 chunks 重新生成 SHA 相同：`467897db85232895b3ca6d9d33d8c93ca82617fa380a9bfc8d798ff682eab974`。
- 初次 index 与清理重建后的 vectors 哈希曾不同（GPU/后端数值差异）；重建后连续两次 index 逐位一致
  （`b803ea49...`）。做对照时固定同一份索引。详见 verification.md。
- LLM 生成没有固定 seed：重建前后 5 题来源与 prompt 相同，4 题答案逐字一致，1 题仅措辞差一个词。
  后续评测应对语义/引用评分，不依赖精确文本 hash。
- 这不是形式化评测：5 题是流程 smoke，样本小且问题可回答。P2 会建评测集并跑指标。

## 文档

| 文件 | 内容 |
|---|---|
| [docs/scoping.md](docs/scoping.md) | 目标、做/不做、成功标准 |
| [docs/architecture.md](docs/architecture.md) | 架构图、模块职责、数据契约 |
| [data/corpus/SOURCE.md](data/corpus/SOURCE.md) | 冻结语料：来源 commit、MIT 许可、25 个文件 |
| [artifacts/p1/verification.md](artifacts/p1/verification.md) | P1 验收：index/重建/smoke/限制 |
| [../project-plan/TASKS.md](../project-plan/TASKS.md) | 可勾选任务（下一步 P2） |

## 下一步（P2）

建 `eval/questions.jsonl`（约 60 题，含 gold chunk、题型、不可回答题），实现 Hit@5 / Recall@5 / MRR@10
与人工答案评分，跑 dense baseline 的定量结果，再进入 BM25/RRF/HNSW/rerank 的对照实验。
