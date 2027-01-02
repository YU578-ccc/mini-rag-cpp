# MiniRAG-C++

一个基于本地 `llama.cpp`、用 **C++17** 从零实现的小而完整、可定量评测的文档 RAG 引擎。它对 25 篇冻结的 `llama.cpp` Markdown 文档建立索引，支持 **Dense Flat / BM25 / Hybrid (RRF) / HNSW** 四种检索模式，生成带 `[n]` 行内引用且可回溯至「文件 + 标题路径 + 行号」的回答，并在同一套 60 题冻结评测集上量化每个设计选择的收益与代价。

> 项目目标：不堆砌黑盒框架，而是把 RAG 的每个环节做对、量出来、讲清楚——为 **7–8 分钟技术问答**提供可验证的代码、实验数据、架构决策与失败案例。

## 一页架构图

```text
[离线建索引: mini-rag index]
  25 篇冻结 Markdown (460 KB)
    ──► src/chunker (ATX 标题感知 + fence 保护 + UTF-8 安全切长行 + 400/80 tok 滑窗)
    ──► data/chunks.jsonl (581 chunks, 150,909 tokens, SHA 可复现)
    ──► src/embedding_client (/v1/embeddings, bge-base-en-v1.5-f16, CLS pooling, L2 归一化)
    ──► data/index/{vectors.f32 (1.70 MB), meta.json}

[在线检索与生成: mini-rag search / ask / serve]
  User Query
    ├──► Dense 路: src/vector_index (Flat 余弦) 或 src/hnsw_index (hnswlib M=16, efC=200)
    └──► 词法路 : src/bm25_index (内存倒排, k1=1.2, b=0.75, 保留并拆分技术标识符)
    ──► src/hybrid (RRF k=60 融合两路 Top-20 + content_sha256 去重 + 可选 lost-in-middle 重排)
    ──► src/prompt (chat tokenizer 计数, prompt_budget=3000 整条丢弃低分块, [1]..[n] 编号)
    ──► src/chat_client (Qwen2.5-3B-Instruct Q4_K_M, -c 4096, temp=0, max_tokens=512)
    ──► 带 [n] 引用回答 + Sources 溯源清单 + ask-logs / 本地检验台 (:8090)

[离线受控评测: eval/run_eval.py & score_manual.py]
  60 题冻结评测集 (53 可回答 + 7 不可回答, 证据逐字映射) ──► eval/results/*.json ──► docs/experiments.md
```

## 三条核心命令

> 前提：本机已启动 `llama-server` 8081（`bge-base-en-v1.5-f16.gguf --embedding --pooling cls`）与 8080（`qwen2.5-3b-instruct-q4_k_m.gguf -c 4096`）。以下在 `mini-rag/` 目录执行：

```bash
# 1) 构建、单测并建索引（25 篇 Markdown -> 581 chunks / 768 维，离线 vendored 依赖）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 8 && ctest --test-dir build --output-on-failure
./build/mini-rag index --corpus data/corpus --out data/index --chunks data/chunks.jsonl

# 2) 检索与带引用问答（支持 --mode dense|bm25|hybrid|hnsw）
./build/mini-rag search "Which official llama.cpp Docker image tag provides only llama-server compiled with SYCL support?" --mode hybrid --top-k 5
./build/mini-rag ask "What does the llama-retrieval example demonstrate?" --top-k 5

# 3) 启动本地只读检验台并一键重跑 60 题评测
./build/mini-rag serve --port 8090   # 浏览器打开 http://127.0.0.1:8090
python3 eval/run_eval.py --name p3_hybrid_rrf --mode hybrid --rrf-k 60 --rrf-candidates 20
```

## 一屏实验结果表（60 题冻结集，n = 53 可回答 + 7 不可回答）

| 检索配置 | Hit@5 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | 总检索 p95 | 纯索引 p95 | 原始 JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Dense Flat baseline (400/80) | 0.8868 | 0.8491 | 0.9151 | 0.7671 | 0.7852 | 16.56 ms | 0.238 ms | [p3_dense_flat.json](eval/results/p3_dense_flat.json) |
| BM25 (`k1=1.2, b=0.75`) | 0.8868 | 0.8679 | 0.8962 | 0.7574 | 0.7806 | **0.02 ms** | **0.019 ms** | [p3_bm25.json](eval/results/p3_bm25.json) |
| **Hybrid (RRF `k=60, M=20`)** | **0.9434** | **0.9151** | **1.0000** | **0.7867** | **0.8265** | 8.56 ms | 0.227 ms | [p3_hybrid_rrf.json](eval/results/p3_hybrid_rrf.json) |
| HNSW (`M=16, efC=200, efS=10`) | 0.8491 | 0.8113 | 0.8679 | 0.7388 | 0.7511 | 8.52 ms | 0.105 ms | [p3_hnsw_ef10.json](eval/results/p3_hnsw_ef10.json) |
| HNSW (`efS=20`, 恢复 100% Flat 召回) | 0.8868 | 0.8491 | 0.9151 | 0.7671 | 0.7852 | 8.37 ms | 0.096 ms | [p3_hnsw_ef20.json](eval/results/p3_hnsw_ef20.json) |

- **端到端生成（Dense Baseline，按 [eval/RUBRIC.md](eval/RUBRIC.md) 人工评分）**：`Exact = 69.81%`、`Partial+ = 77.36%`、`Faithful = 88.33%`、`Citation = 58.82%`、`Unanswerable Refusal = 85.71% (6/7)`；端到端 `ask p50 = 2162 ms / p95 = 4164 ms`。28 个非完美案例中 **20 个在 3B 生成层**（11 引用错位 + 9 理解/计算错），仅 **8 个在检索层**。
- **P4 消融关键结论**：Chunk 大小呈倒 U 型（`256` 太碎 `0.8491` → `320` Dense 最佳 `0.9245` → **`400/80` Hybrid 最佳 `0.9434`** → `500` 稀释 `0.9245`；`512/1024` 触发 `bge-base-en-v1.5` 512 硬上限）；`top_k=5` 为上下文长度与噪声拐点；Dense 拒答阈值 `0.78` 虽拦 `85.7%` 不可答题却误拒 `41.5%` 可答题。

## 已知限制（Honest Limitations）

1. **语料与评测集规模**：25 篇文档 / 581 chunks、60 道题（`keyword` 9 题、`multi_hop` 8 题、`unanswerable` 7 题样本偏小），单题波动约 11–14 个百分点；评测集在看任何模型输出前冻结，单人核验。
2. **3B 生成层瓶颈**：Qwen2.5-3B 在引用对齐（惯性标 `[1]`）与数值抽取上存在明显能力上限；未固定生成 seed（`temperature=0`），重跑措辞偶有微差。
3. **小规模下 HNSW 收益被 HTTP 主导**：581 条向量下纯扫描仅 `0.238 ms`，端到端延迟 >95% 花在 query embedding HTTP（~8 ms），HNSW 的端到端价值需在 100×–1000× 扩容后显现（详见 [docs/experiments.md](docs/experiments.md) §6）。
4. **Reranker 暂缓**：本地未常驻 Cross-Encoder 模型（见 [docs/decisions.md](docs/decisions.md) ADR-005）；等权 RRF 在个别改写题（如 `q028`）上存在轻微排序稀释。
5. **数值可复现边界**：`chunks.jsonl` SHA 逐位一致；首次建索引与重建曾出现 `vectors.f32` 哈希微差（GPU/后端浮点差异），但检索排名完全一致。

## 项目文档与代码索引

| 文档 / 目录 | 说明 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 离线/在线架构、数据契约与模块边界 |
| [docs/scoping.md](docs/scoping.md) | 范围边界（含本地只读检验台例外说明） |
| [docs/experiments.md](docs/experiments.md) | P2 基线、P3 对照矩阵、P4 消融、5 个失败案例与扩容账本 |
| [docs/decisions.md](docs/decisions.md) | 5 条 ADR 架构决策记录（备选 / 理由 / 代价 / 证据） |
| [docs/interview.md](docs/interview.md) | 复试答辩手册：60 秒版、3 分钟版、20 问答卡、5 个最怕追问 |
| [eval/RUBRIC.md](eval/RUBRIC.md) | 先冻结再打分的人工评分规则 |
| [src/](src/) & [tests/](tests/) | C++17 核心实现与 `ctest` 单元测试 |
| [web/](web/) | MiniRAG Inspector 本地只读检验台（原生 HTML/CSS/JS） |
