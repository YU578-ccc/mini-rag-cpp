# MiniRAG-C++ 实验记录（Experiments）

> **纪律**：所有数字均由脚本从原始 JSON（`eval/results/*.json`）生成，不手算、不手改；每次实验只改变一个变量，并在运行前记录 git commit、模型、切块参数、top-k 与随机性设置。

## 0. 评测集与协议（v1）

- **评测集**：[eval/questions.jsonl](../eval/questions.jsonl)（`v1`，共 **60 题**，其中可回答 **53 题**，不可回答 **7 题**；覆盖 25 个语料文件中的 23 个）。
- **题型分布**：`single_fact` 24（40%）、`paraphrase` 12（20%）、`keyword` 9（15%）、`multi_hop` 8（13%，每题 2 条跨 chunk 证据）、`unanswerable` 7（12%）。
- **Gold 定义**：每题绑定来自语料原文的逐字 `evidence` 片段（受 `source` 文件名约束），由 [eval/gold.py](../eval/gold.py) 映射到 `chunks.jsonl` 的 `gold_groups`（因此后续 P4 更改 chunk 大小时，同一套 60 题仍可直接复用，不依赖固定 `chunk_id`）。
- **人工评分规则**：冻结于 [eval/RUBRIC.md](../eval/RUBRIC.md)（先定规则，再打分）；汇总由 [eval/score_manual.py](../eval/score_manual.py) 完成。

### 一键重跑命令

需先启动本地 8081（embedding）、8080（chat）、8090（`./build/mini-rag serve --port 8090`），在 `mini-rag/` 目录执行：

```bash
python3 eval/run_eval.py --name baseline --answers
python3 eval/score_manual.py summarize \
  --run eval/results/baseline.json \
  --manual eval/results/baseline_manual.jsonl
```

---

## 1. P2 Dense-Only Baseline（对照组 #1）

- **运行配置**：
  - Git commit：`48c3e04`（P2 评测脚本新增于同一工作树）
  - 索引：`data/index`（581 chunks，chunk=400 / overlap=80 tokens，`chunks_sha256 = 467897db...`）
  - Embedding：`bge-base-en-v1.5-f16.gguf`（768 维，CLS pooling，L2 归一化）
  - 检索器：Flat 精确余弦相似度（`top_k = 10` 用于检索指标，`top_k = 5` 送入生成）
  - Chat：`qwen2.5-3b-instruct-q4_k_m.gguf`（`-c 4096`，`prompt_budget = 3000`，`max_tokens = 512`，`temperature = 0.0`，未固定 seed）
  - 原始结果：[eval/results/baseline.json](../eval/results/baseline.json) | 人工评分：[eval/results/baseline_manual.jsonl](../eval/results/baseline_manual.jsonl)

### 1.1 检索指标总表（n = 53 可回答题）

| 配置 | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Search p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense Flat baseline | 0.6792 | 0.8113 | 0.8868 | 0.9434 | 0.8491 | 0.9151 | 0.7671 | 0.7852 | 9.23 / 13.83 |

> 注：`Search latency` 包含 query embedding HTTP 调用 + Flat 扫描（在 `serve` 内部测量）。Top-5 漏检（`hit@5 = 0`）共 **6 题**：`q008`、`q019`、`q026`、`q036`、`q042`、`q049`。

### 1.2 检索指标分题型拆解

| 题型 | n | Hit@1 | Hit@5 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `single_fact` | 24 | 0.7083 | 0.9167 | 0.9167 | 0.9583 | 0.7878 | 0.8290 |
| `paraphrase` | 12 | 0.5833 | 0.8333 | 0.8333 | 0.8333 | 0.6875 | 0.7244 |
| `keyword` | 9 | 0.7778 | 0.8889 | 0.8889 | 1.0000 | 0.8194 | 0.8607 |
| `multi_hop` | 8 | 0.6250 | 0.8750 | 0.6250 | 0.8125 | 0.7656 | 0.6601 |

关键观察：
1. `multi_hop` 的 `Hit@5`（0.8750）与 `Recall@5`（0.6250）拉开 25 个百分点——因为单次 dense 检索往往只拉回两条跨段证据中的一条。
2. `paraphrase` 相对最弱（`Hit@1 = 0.5833`，`MRR@10 = 0.6875`）；`keyword` 中 `q042`（精确 Docker tag `server-intel`）掉出 Top-5（rank 8），`q043`（`--spec-draft-p-split`）排 rank 4，验证了后续 P3 引入 BM25 的动机。

### 1.3 余弦相似度分数分布（可回答 vs 不可回答）

| 组别 | n | Top-1 Score 均值 | 区间极值 |
|---|---:|---:|---:|
| 可回答题 | 53 | 0.7814 | min = 0.6128 |
| 不可回答题 | 7 | 0.7575 | max = 0.7915 |

> 可回答题的最低分（0.6128）远低于不可回答题的最高分（0.7915），两者严重重叠——这说明在 dense 余弦空间中，**不能用单一绝对分数阈值直接区分可回答与近义不可回答题**（P4 拒答策略需做权衡分析）。

### 1.4 端到端生成与人工评分（`top_k = 5`，`prompt_budget = 3000`）

| 指标 | 值 | 说明 |
|---|---:|---|
| `gold_in_context_rate`（自动） | 0.8868 (47/53) | 与 `Hit@5` 相同，3000 token 预算未裁掉任何 gold |
| `correctness_mean`（人工，0–2） | 1.4717 | `exact_correct` 69.81% (37/53)，`partial_or_better` 77.36% (41/53) |
| `overall_faithful_rate`（人工） | 0.8833 (53/60) | 可回答 86.79% (46/53)，不可回答 100% (7/7) |
| `citation_correct_rate`（人工） | 0.5882 (30/51) | 自动代理 `citation_precision_vs_gold = 0.5893`，越界引用 0 次 |
| `unanswerable_refusal_rate`（人工） | 0.8571 (6/7) | 自动正则代理为 71.43%（漏检 `q057` 委婉拒答）；仅 `q054` 未干脆拒答 |
| 端到端延迟 `ask_total_ms` p50 / p95 | 2162.0 / 4163.9 ms | 瓶颈在 3B 模型生成（占 >99%），检索仅 ~9–14 ms |

**错误归因分布（共 28 个非完美案例）**：
- `citation_error`：**11**（最主要短板：3B 模型常从 `[2]`/`[4]` 读出正确答案，却惯性标 `[1]` 或漏标）
- `generation_wrong`：**9**（典型如 `q017` 把 `3,1` 拆成 `30%/10%`、`q007/q034/q046` 复述问题、`q028` 误拒）
- `retrieval_miss`：**8**（5 题单证据 Top-5 漏检 + 3 题 `multi_hop` 只召回 1/2 证据；`q008` 虽漏了主 gold chunk，但 `[2]` 中恰好有另一处 `GCC 15.1.0`，故生成层答对但引用错位）

---

## 2. Limitations（诚实边界声明）

- **题量与统计波动**：`n = 60`（可回答 `53`，不可回答 `7`），其中 `keyword`（9 题）、`multi_hop`（8 题）、`unanswerable`（7 题）子集样本较小，单题波动约 11–14 个百分点；小幅差异不应过度解读。
- **评测集构建与标注者**：60 题与 gold 由本项目辅助起草并逐条核对 `data/chunks.jsonl` 原文后冻结（**在首次运行任何检索或生成之前冻结**，未看过模型输出，单人核验，未做多人一致性 Kappa）。
- **人工评分者**：`baseline_manual.jsonl` 为单人按冻结的 `RUBRIC.md` 逐题核验；`qwen2.5-3b-instruct` 未固定随机 seed（`temperature = 0.0`），重跑时个别措辞可能略有差异，因此结论以检索排名指标与语义人工评分为准。
- **检索指标 k 值**：检索指标固定在 `k ∈ {1, 3, 5, 10}`，生成上下文固定 `top_k = 5`、`prompt_budget = 3000`。

---

## 3. P3 检索增强受控对照实验（BM25 / RRF / HNSW）

- **实验假设（控制单变量）**：保持同一冻结语料（581 chunks）、同一 Embedding（`bge-base-en-v1.5-f16`）与同一 60 题评测集（[eval/questions.jsonl](../eval/questions.jsonl)）完全不变，仅切换检索策略：
  1. **H1（BM25）**：在包含精确 CLI 参数、环境变量、Docker tag 的 `keyword` / `single_fact` 题上，BM25（`k1=1.2, b=0.75`）应能命中 Dense 漏检或排后的题目。
  2. **H2（Hybrid RRF）**：合并 Dense Top-20 与 BM25 Top-20（`score(d) = Σ 1/(60 + rank_i(d))`）应同时保留 Dense 的语义能力与 BM25 的精确词能力，抬高整体 `Hit@5` / `Recall@5` / `MRR@10`。
  3. **H3（HNSW）**：用 `hnswlib`（`InnerProductSpace`，`M=16, efConstruction=200, seed=42`）扫 `efSearch ∈ {10, 20, 50, 100}`，验证近似检索的 Recall 与纯索引延迟权衡。

### 一键重跑命令

```bash
python3 eval/run_eval.py --name p3_dense_flat --mode dense
python3 eval/run_eval.py --name p3_bm25 --mode bm25
python3 eval/run_eval.py --name p3_hybrid_rrf --mode hybrid --rrf-k 60 --rrf-candidates 20
python3 eval/run_eval.py --name p3_hnsw_ef10 --mode hnsw --ef-search 10
python3 eval/run_eval.py --name p3_hnsw_ef20 --mode hnsw --ef-search 20
python3 eval/run_eval.py --name p3_hnsw_ef50 --mode hnsw --ef-search 50
python3 eval/run_eval.py --name p3_hnsw_ef100 --mode hnsw --ef-search 100
```

### 3.1 P3 检索对照总表（n = 53 可回答题）

| 配置 | Hit@1 | Hit@5 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | 总检索 p50 / p95 (ms) | 纯索引 p50 / p95 (ms) | 原始 JSON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Dense Flat baseline | 0.6792 | 0.8868 | 0.8491 | 0.9151 | 0.7671 | 0.7852 | 8.53 / 16.56 | 0.2057 / 0.2380 | [p3_dense_flat.json](../eval/results/p3_dense_flat.json) |
| BM25 (`k1=1.2, b=0.75`) | 0.6604 | 0.8868 | 0.8679 | 0.8962 | 0.7574 | 0.7806 | **0.01 / 0.02** | **0.0083 / 0.0190** | [p3_bm25.json](../eval/results/p3_bm25.json) |
| **Hybrid (RRF k=60, M=20)** | **0.6981** | **0.9434** | **0.9151** | **1.0000** | **0.7867** | **0.8265** | 7.83 / 8.56 | 0.2192 / 0.2268 | [p3_hybrid_rrf.json](../eval/results/p3_hybrid_rrf.json) |
| HNSW (`efSearch=10`) | 0.6604 | 0.8491 | 0.8113 | 0.8679 | 0.7388 | 0.7511 | 7.62 / 8.52 | 0.0550 / 0.1047 | [p3_hnsw_ef10.json](../eval/results/p3_hnsw_ef10.json) |
| HNSW (`efSearch=20`) | 0.6792 | 0.8868 | 0.8491 | 0.9151 | 0.7671 | 0.7852 | 7.59 / 8.37 | 0.0766 / 0.0963 | [p3_hnsw_ef20.json](../eval/results/p3_hnsw_ef20.json) |
| HNSW (`efSearch=50`) | 0.6792 | 0.8868 | 0.8491 | 0.9151 | 0.7671 | 0.7852 | 7.64 / 8.44 | 0.1269 / 0.1471 | [p3_hnsw_ef50.json](../eval/results/p3_hnsw_ef50.json) |
| HNSW (`efSearch=100`) | 0.6792 | 0.8868 | 0.8491 | 0.9151 | 0.7671 | 0.7852 | 7.88 / 8.41 | 0.1792 / 0.1983 | [p3_hnsw_ef100.json](../eval/results/p3_hnsw_ef100.json) |

> 离线/启动构建开销实测（581 chunks / 768 维）：BM25 倒排构建 `12.90 ms`（词表 7,881 词，平均长度 103.54）；HNSW 构图 `155.07 ms`（`M=16, efConstruction=200`）；Flat 无需构图。

### 3.2 分题型对比（Recall@5 / MRR@10）

| 题型 (n) | Dense Flat | BM25 | Hybrid (RRF) | HNSW (`ef=10`) |
|---|---:|---:|---:|---:|
| `single_fact` (24) | 0.9167 / 0.7878 | **1.0000 / 0.8819** | 0.9583 / 0.8455 | 0.8750 / 0.7670 |
| `paraphrase` (12) | **0.8333 / 0.6875** | 0.5000 / 0.4147 | 0.8333 / 0.5973 | 0.8333 / 0.6875 |
| `keyword` (9) | 0.8889 / 0.8194 | **1.0000** / 0.7222 | **1.0000** / 0.7815 | 0.7778 / 0.7083 |
| `multi_hop` (8) | 0.6250 / 0.7656 | **0.8750 / 0.9375** | 0.8125 / 0.9000 | 0.6250 / 0.7656 |

### 3.3 P3 验收结论：一个正向提升、一个代价、一个不符合预期的结果

1. **正向提升**：`Dense Flat` → `Hybrid (RRF k=60, M=20)` 带来全面召回跃升——`Hit@5` 从 `0.8868` → **`0.9434`**（+5.66pp，Top-5 漏检从 6 题减半至 3 题），`Recall@5` 从 `0.8491` → **`0.9151`**（+6.60pp），`Recall@10` 从 `0.9151` → **`1.0000`（53/53 全召回）**，`nDCG@10` 从 `0.7852` → **`0.8265`**，而纯索引 `p95` 几乎零额外开销（`0.238 → 0.227 ms`）。具体共有 14 题 BM25 严格优于 Dense（如 `q008` 从漏检→#1、`q019` 从 #8→#1、`q042 server-intel` 从 #8→#4、`q049` 从 #8→#1）。
2. **代价**：
   - **HNSW 构图与低 `efSearch` 掉召回**：HNSW 启动构图增加 `155.07 ms`；当 `efSearch=10` 时纯索引 `p95` 虽压缩 2.3×（`0.238 → 0.105 ms`），但 `Recall@5` 下降 3.78pp（`0.8491 → 0.8113`），`keyword` 题从 `0.8889` 跌至 `0.7778`。`efSearch ≥ 20` 才恢复 100% Flat 召回，但在 581 条规模下端到端延迟仍由 ~8 ms 的 query embedding HTTP 主导。
   - **Reranker 暂缓**：本地未预置 Cross-Encoder GGUF 模型；且 Hybrid 的 `Recall@10` 已达 `1.0000`，当前最大短板在 3B 生成层而非粗排，故按项目优先级暂不上 Reranker（详见 [decisions.md](decisions.md)）。
3. **不符合预期的结果（两个重要发现）**：
   - **纯 BM25 总 `Recall@5`（0.8679）反超纯 Dense（0.8491）**，且总延迟仅 `0.02 ms`（快 >400×）。拆解发现这是因为语料是强技术文档，BM25 在 `single_fact`（1.0000）、`keyword`（1.0000）、`multi_hop`（0.8750）三类上极强；但它在 `paraphrase` 上惨跌到 `0.5000`（6 道漏检全是改写题），验证了必须走 Hybrid 而不是单押 BM25。
   - **等权 RRF 在 `paraphrase` 上拉低了 `MRR@10`（0.6875 → 0.5973）**：例如 `q028`（"mainframe systems" 对应 "IBM Z/s390x"）在 Dense 排 #1，但 BM25 未进 Top-20，导致其它在两路都沾边的噪声 chunk 靠双份 RRF 得分反超，把 `q028` 挤到了 #8。这揭示了等权 RRF 在“一路强命中、另一路完全盲区”时的固有稀释效应。

