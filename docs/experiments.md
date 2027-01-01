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
