# Architecture — MiniRAG-C++ v0

> 状态：**P1 已实现并验收（2026-12-31）**。下面标注 `[P1]` 的模块已经落地，`[P3]` / 可选仍是后续增强；
> 实际实现与验收见 [README](../README.md) 和 [artifacts/p1/verification.md](../artifacts/p1/verification.md)。
> 相关：[scoping.md](scoping.md) · [README](../README.md) · [PROJECT_PLAN.md](../../project-plan/PROJECT_PLAN.md) · [SOURCE.md](../data/corpus/SOURCE.md)

## 1. 上下文

- 语料：25 个冻结的 Markdown 文件（`data/corpus/`，约 460 KB），来自 llama.cpp 的 commit `a7309679fed956cbe27856a5e013835b8c658db5`（缩写 `a730967`）。
- 模型服务（本机，localhost HTTP）：
  - chat：`models/qwen2.5-3b-instruct-q4_k_m.gguf` → `http://127.0.0.1:8080`
  - embedding：`models/bge-base-en-v1.5-f16.gguf` → `http://127.0.0.1:8081`（768 维）
- 本机 llama.cpp 构建没有 OpenSSL（不做对外 HTTPS）也没有 embedded WebUI；**只使用 localhost HTTP**，不影响本设计。
- 16 GB RAM，Apple M5；模型文件不进 git。
- 目标与不做什么见 [scoping.md](scoping.md)。

## 2. 一张图

### 离线（建索引，`index`）

```text
data/corpus/*.md
      │
      ▼
[P1] Markdown 解析 + 标题路径
      │
      ▼
[P1] Chunker：按标题/滑窗切分（初始 400 tokens，overlap 80）
      │
      ▼
data/chunks.jsonl  ← chunk_id / source / heading_path / line_start / line_end / text / token_count
      │
      ├──────► [P1] EmbeddingClient（批量 → /v1/embeddings）
      │                 │ L2 归一化
      │                 ▼
      │          [P1] FlatIndex（向量 + id 映射）──► 磁盘 data/index/
      │
      └──────► [P3] BM25（倒排索引，可选）──► data/index/bm25...
```

### 在线（查询，`search` / `ask`）

```text
question
   │
   ├─► [P1] query embedding ──► 向量 top-k ──┐
   │                                        ├─► [P3] RRF 融合 ──► 候选 top-20
   └─► [P3] BM25 top-k ─────────────────────┘                    │
                                                                ▼
                                            [可选] reranker：top-20 → top-5
                                                                ▼
                                            [P1] PromptBuilder + token 预算 + 编号 [1]…[n]
                                                                ▼
                                            [P1] ChatClient → /v1/chat/completions
                                                                ▼
                                            answer + [n] 引用 + 来源清单（文件/标题/行号）
```

- 坐标之外的横切模块：`[P2/P4] Eval`（读 eval 集、跑全链路、保存 JSON 与汇总）、`[P5]` README / decisions / experiments。
- P1 只实现主链路上的 `[P1]` 方框；P3 的方框先留接口，不提前做。

## 3. 组件职责（计划）

| 模块 | 职责 | 不负责 |
|---|---|---|
| `chunker` | 读 Markdown；识别标题路径；按 token 窗切分；输出 chunk 结构；可重跑 | 不调用 LLM、不访问网络 |
| `embedding_client` | 调 `/v1/embeddings`；批量、重试、超时；L2 归一化 | 不实现模型推理 |
| `vector_index` | 存向量与 chunk_id 映射；Flat 余弦 top-k（后续 HNSW 封装） | 不管文本切分/prompt |
| `bm25` | 自实现 BM25：分词/小写、tf、df、长度归一化 | 不做 dense、不替代 RRF |
| `fusion` | RRF 融合多路排名；按 chunk_id 去重 | 不调模型 |
| `rerank_client` | 把 top-20 送 `/v1/rerank`，得新排名 | 可选，失败不阻塞主线 |
| `prompt` | 只允许依据资料；`[1]…[n]` 编号；token 预算；不把无证据问题交给 LLM 猜 | 不计算检索排名 |
| `chat_client` | `/v1/chat/completions`；保存原始返回；错误处理 | 不改写检索 |
| `eval` | 计算检索/生成指标、保存每问细节 | 不调参看测试集 |
| `main` | CLI 子命令与配置读取 | 不含业务算法 |

## 4. 数据契约（初版）

### 4.1 Chunk（`data/chunks.jsonl`，一行一个 JSON）

```json
{
  "chunk_id": "a1b2c3d4e5f60718",
  "source": "server-README.md",
  "heading_path": ["llama-server"],
  "line_start": 120,
  "line_end": 156,
  "text": "……",
  "token_count": 398,
  "content_sha256": "……"
}
```

- `chunk_id`：确定性、可重建；计划用 `sha256(source + heading_path + line_start + line_end + text)` 的截断前缀。
- `source` 是相对于 `data/corpus/` 的文件名；`line_start/line_end` 用于人工回原文核对引用。
- `heading_path` 是标题层级（如 `["Build llama.cpp", "Quick start"]`），没有标题时为空数组或顶层占位。
- `token_count` 用目标 embedding 模型 tokenizer 计数（P1 先用 llama.cpp tokenizer 接口验证）。

### 4.2 评测题（`eval/questions.jsonl`，P2 写）

```json
{"id":"q001","question":"...","gold_chunk_ids":["a1b2c3d4e5f60718"],"answer_notes":"...","type":"single_fact"}
```

- `gold_chunk_ids` 为空 = 无法从语料回答（类型 `unanswerable`）。
- 至少 50 题（建议 60–80）；题型与人工核验规则见 P2/TASKS。

### 4.3 Server 接口（llama.cpp，OpenAI 兼容）

| 用途 | 方法与路径 | 说明 |
|---|---|---|
| 健康检查 | `GET /health` | 两个端口都应为 ok |
| Embedding | `POST /v1/embeddings` | 输入 `input`（字符串/数组）；返回 `data[i].embedding` |
| 生成 | `POST /v1/chat/completions` | `messages`、`max_tokens` 等；只用本机 |
| （可选）重排 | `POST /v1/rerank` | 需要 reranker 模型与 `--reranking` |
| （可选）非 OAI 接口 | `/embedding`、`/reranking` | 以本地 `repos/llama.cpp/tools/server/README.md` 为准 |

## 5. 关键设计决定（P0 时点）

1. **推理用 llama.cpp 的 server，不在项目里直接链接它的内部 API。** 进程解耦，接口是 OpenAI 风格 HTTP；方便换模型、便于测试；C++ 代码专注 RAG 逻辑。
2. **Flat 余弦是第一版向量检索。** 先有可解释的正确性基线，再用同一评测集判断 HNSW 是否值得（P3）。
3. **embedding 先 L2 归一化，再点积 = 余弦。** 维度/归一化错误会让相似度全错，先固定这个契约。
4. **prompt 必须给编号来源，并允许/鼓励“资料不足，无法回答”。** 引用要能回查到 `source` + `heading_path` + 行号。
5. **先评测，再做增强。** P2 先有 60 题左右的评测集；P3 一次只改一个变量，结果写 `docs/experiments.md`。
6. **P1 不做 BM25/RRF/HNSW/reranker。** 避免同时动多个因素，先让 dense baseline 可复现。
7. **模型、语料、chunk 参数固定版本。** 实验时记录 git commit + 模型 SHA + 语料 commit。

## 6. 计划中的源码结构（P1 创建）

```text
mini-rag/
├── CMakeLists.txt
├── src/
│   ├── main.cpp
│   ├── chunker.{h,cpp}
│   ├── embedding_client.{h,cpp}
│   ├── vector_index.{h,cpp}
│   └── prompt.{h,cpp}
│   └── chat_client.{h,cpp}
├── tests/
├── eval/
│   ├── questions.jsonl
│   └── results/
├── data/
│   ├── corpus/           # 已冻结
│   ├── chunks.jsonl      # 生成物（可重建）
│   └── index/            # 生成物（可重建，不提交）
└── docs/
    ├── architecture.md
    ├── scoping.md
    ├── decisions.md
    └── experiments.md
```

P1 的 HTTP/JSON 用单头文件库（`cpp-httplib` + `nlohmann/json`，CMake FetchContent），不手写网络与 JSON 解析。

## 7. CLI 目标（P1）

```bash
./build/mini-rag index --corpus data/corpus --out data/index
./build/mini-rag search "What is llama-retrieval?" --top-k 5
./build/mini-rag ask "What is llama-retrieval?" --top-k 5
```

- `search`：只打印排名、分数、来源、标题、行号、摘要。
- `ask`：检索 → 拼 prompt → chat → 返回 answer + [n] 引用 + 来源清单。
- 配置（端口、模型名、top-k、chunk 参数）通过命令行/配置文件传入；默认值写进 README。
- 开始时的默认值：`chunk_size=400 tokens`、`overlap=80`、`top_k=5`；这些是起点，P4 用评测说话。

## 8. 现行 prompt 契约（P1 已落地）

```text
请只根据【资料】回答【问题】。如果资料中有相关信息，请用中文给出简洁答案，不要回答“资料不足”。
每条事实后用 [1] 这样的编号标注来源；答案正文中必须出现编号，例如在句末写 [1]，不能省略。
只有当资料完全无关时，才回答“资料不足，无法回答”。

【资料】
[1] (来源: source | 标题: heading path | 行: a-b)
...
[2] ...
【问题】
...
```

- 资料块按编号传给模型；答案里的 `[n]` 回查 prompt 中对应 chunk。
- 超 token 预算时按排名从低到高去掉 chunk，不截断模型提示中的规则；绝不让上下文撑爆窗口。
- 保存每次 `ask` 的 prompt/返回（日志）用于 debug 与失败分析。
- 实际 prompt 中不要把 `[n]` 写成占位符（3B 模型会原样输出）；只写“例如 [1]”。

## 9. P1 实现顺序与退出标准

1. 读 `repos/llama.cpp/examples/retrieval/retrieval.cpp`，确认它的 chunk → embed → cosine 逻辑。
2. 写 chunker（标题路径 + token 窗口 + 元数据 + 边界测试）。
3. 写 embedding 客户端（批量、归一化、落盘）+ Flat 索引。
4. CLI `index` / `search`，先看 top-k 是否正确。
5. prompt builder + chat 客户端 + 引用；CLI `ask`。
6. 5 个手选问题手测，引用能回到原文；记录 prompt 日志。
7. 更新 TASKS.md / PROGRESS.md。

**退出标准**：从干净的 `data/` 能重建 chunks/index；5 个 baseline 问题有依据地回答；搜索结果有分数、来源、行号。

## 10. 后续阶段的架构增量

- **P2**：评测器（Hit@5 / Recall@5 / MRR@10 + 人工答案评分），结果 `eval/results/*.json`。
- **P3**：`bm25`、`fusion`（RRF，k=60）、`hnswlib` 封装、rerank 客户端；在 `docs/experiments.md` 记录对照。
- **P4**：chunk/top-k/上下文消融；无答案拒答；失败案例库。
- **P5**：README / decisions / experiments / interview 材料。
