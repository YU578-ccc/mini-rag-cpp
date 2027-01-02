# MiniRAG-C++ 架构决策记录（ADR）

> 每个关键工程选择均按「背景 → 备选方案 → 决策与理由 → 代价 → 实测证据」记录，不拍脑袋、不写空话。

---

## ADR-001：Markdown 标题感知切块与 400 / 80 Token 滑窗

- **状态**：已实施（P1），已完成 P4 消融验证（256 / 320 / 400 / 500 + 512 硬上限）
- **备选方案**：
  1. 固定字符/字节滑窗（最简单，但易切断代码块、丢失标题上下文、且无法精确对齐模型 token 上限）。
  2. 语义切块（按句向量余弦突变切分，离线开销大且引入额外超参数）。
  3. **ATX 标题感知 + fenced code 保护 + embedding tokenizer 计数的 400 / 80 token 滑窗**。
- **决策与理由**：选择方案 3（[src/chunker.cpp](../src/chunker.cpp)）。技术文档高度依赖章节层级与代码块完整性；直接复用 `8081 /tokenize` 计数可严格保证单块不超过 `bge-base-en-v1.5` 的 512 token 窗口（实测最大 400 tokens）；超长单行先按 UTF-8 安全边界二分切开再滑窗，避免异常长行撑爆模型。
- **代价**：离线切块依赖 8081 服务运行（已加计数缓存降低 HTTP 往返）；极少数超长行会导致多个 chunk 共享同一源行号（实测 6 个）。
- **证据**：25 篇文档产出 581 chunks（总 150,909 tokens，均 259.7，最大 400），重跑 `chunks.jsonl` SHA-256 逐位一致（`467897db...`）；P4 消融证实 400/80 为 Hybrid 综合最佳（`Hit@5=0.9434, Rec@10=1.0000`），而 `512/102` 触发 `bge-base-en-v1.5` 512 窗口硬上限（`HTTP 400: 513 tokens`）。

---

## ADR-002：本地 Embedding 与 Chat 模型选型（bge-base-en-v1.5 + Qwen2.5-3B）

- **状态**：已实施（P0–P1）
- **备选方案**：
  1. 外部云端 API（OpenAI / 通义等）——违反纯本地、零网络依赖边界，且不可控。
  2. 更大参数量本地模型（如 7B/14B + bge-large）——在 16 GB RAM 笔记本上同时常驻两个服务会压缩内存余量并显著拖慢 60 题批量评测。
  3. **`bge-base-en-v1.5-f16.gguf`（768 维，CLS pooling）+ `qwen2.5-3b-instruct-q4_k_m.gguf`（`-c 4096`）**。
- **决策与理由**：语料为英文 llama.cpp 文档，`bge-base-en-v1.5` 在英文技术检索上口碑稳健且 768 维体积可控（581 条仅 1.7 MB）；Qwen2.5-3B Q4_K_M 在 Apple M5 Metal 下同时常驻两个 `llama-server` 毫无内存压力，且支持中文带引用回答。
- **代价**：3B 小模型在生成层存在明显能力上限——P2 实测暴露其引用对齐率仅 `58.82%`（11 次惯性标 `[1]`），且在个别数值/改写题上出现误算（`q017`）或复读（`q007/q034/q046`）。
- **证据**：[eval/results/baseline.json](../eval/results/baseline.json) 与 [eval/results/baseline_manual.jsonl](../eval/results/baseline_manual.jsonl)（Search p95 `13.83 ms`，Ask p95 `4163.9 ms`，Exact `69.81%`，Faithful `88.33%`）。

---

## ADR-003：手写 C++ BM25 + RRF 混合检索融合

- **状态**：已实施（P3）
- **备选方案**：
  1. 仅用 Dense 向量检索——在精确参数、Docker tag 等稀疏标识符上存在漏检（如 `q042 server-intel` 掉到 #8）。
  2. 线性加权融合（`α·dense_norm + (1-α)·bm25_norm`）——BM25 无上界而余弦在 `[-1, 1]`，归一化方式与权重 `α` 对验证集敏感。
  3. **C++ 内存倒排 BM25（`k1=1.2, b=0.75`，保留并拆分连字符/下划线标识符）+ RRF 融合（`k=60`，每路 Top-20）**。
- **决策与理由**：选择方案 3（[src/bm25_index.cpp](../src/bm25_index.cpp)、[src/hybrid.cpp](../src/hybrid.cpp)）。RRF 只依赖排名不依赖分数尺度，无需调归一化超参；技术文档分词器同时保留完整复合标识符（如 `server-intel`、`spec-draft-p-split`）与其子词，兼顾精确匹配与部分匹配。
- **代价**：启动时增加 `12.90 ms` 内存倒排构建开销；等权 RRF 在“Dense 排 #1 但 BM25 完全漏检”的个别改写题（如 `q028`）上存在排名稀释效应，使 `paraphrase` 的 `MRR@10` 从 `0.6875` 略降至 `0.5973`。
- **证据**：P3 实测（[docs/experiments.md](experiments.md) §3）：`Hit@5` 从 `0.8868 → 0.9434`（+5.66pp），`Recall@5` 从 `0.8491 → 0.9151`（+6.60pp），`Recall@10` 达到 **`1.0000`**，`nDCG@10` 从 `0.7852 → 0.8265`，纯索引 `p95` 仅 `0.227 ms`。

---

## ADR-004：引入 `hnswlib` 对比 Flat，但默认检索保持 Flat / Hybrid(Flat+BM25)

- **状态**：已实施并完成对照实验（P3）
- **备选方案**：
  1. 仅保留 Flat 扫描——无法验证近似最近邻（ANN）的 Recall–Latency 权衡。
  2. 用 HNSW 全面替代 Flat 作为默认——在 581 条规模下增加 `155 ms` 构图耗时且低 `efSearch` 会损失召回。
  3. **vendored `hnswlib`（`InnerProductSpace`，`M=16, efConstruction=200, seed=42`）作为可选模式（`--mode hnsw --ef-search`），默认仍用精确 Flat**。
- **决策与理由**：选择方案 3（[src/hnsw_index.cpp](../src/hnsw_index.cpp)）。581 条 768 维向量的 Flat 精确扫描仅 `0.238 ms`（p95），端到端检索耗时由 ~8 ms 的 query embedding HTTP 主导；因此当前规模下用 Flat 既确定又零召回损失。同时通过扫描 `efSearch ∈ {10, 20, 50, 100}` 完整量化了 HNSW 的纯索引提速与召回拐点，为语料扩大 100×–1000× 做好了可验证的演进路径。
- **代价**：引入了 header-only 第三方库（`third_party/hnswlib/`，Apache-2.0）；`serve` 启动时增加 `155.07 ms` 内存构图开销。
- **证据**：[p3_hnsw_ef10.json](../eval/results/p3_hnsw_ef10.json)（纯索引 `p95=0.105 ms`，但 `Recall@5` 从 `0.8491` 跌至 `0.8113`）与 [p3_hnsw_ef20.json](../eval/results/p3_hnsw_ef20.json)（纯索引 `p95=0.096 ms`，恢复 100% Flat 召回）。

---

## ADR-005：P3 阶段暂缓接入 Cross-Encoder Reranker

- **状态**：暂缓（记录为明确裁剪决策）
- **备选方案**：
  1. 额外下载并常驻第三个 `llama-server`（Cross-Encoder reranker，Top-20 → Top-5）。
  2. **暂缓接入 Reranker，优先投入 P4 消融与生成层/拒答稳健性**。
- **决策与理由**：选择方案 2。基于 P2 + P3 实测数据：Hybrid RRF 已经把 `Recall@10` 推到 `1.0000`、`Hit@5` 推到 `0.9434`，当前系统最严重的短板在 3B 生成层（20/28 个错误）而非粗排；同时在 16 GB 笔记本上常驻第三个模型会增加内存与运维复杂度，投入产出比偏低。
- **代价**：无法测试 Cross-Encoder 是否能修复等权 RRF 在 `paraphrase` 上把 `q028` 从 #1 挤到 #8 的排序稀释问题。
- **后续验证方法**：若后续接入（例如 `bge-reranker-base` GGUF via `llama-server --reranking`），将在同一 60 题集上受控对比 `Hybrid (top-20 → top-5)` vs `Hybrid + Rerank`，重点观测 `paraphrase MRR@10` 增益与 `p95` 延迟代价。
