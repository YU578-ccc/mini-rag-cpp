# Scope & Non-goals — MiniRAG-C++

> 状态：v1，2026-12-27（P0 结束时冻结）。实现中可以缩小范围，但扩大范围需要更新本文件并记录原因。
> 配套：[architecture.md](architecture.md) · [data/corpus/SOURCE.md](../data/corpus/SOURCE.md) · [project plan](../../project-plan/PROJECT_PLAN.md)

## 1. 一句话目标

在本地 LLM（llama.cpp）之上，用 C++ 实现一个小而完整、**可评测**的文档问答系统：
对冻结的 llama.cpp 文档提问 → 检索相关片段 → 给出带 `[n]` 引用的回答；并用同一套评测集
量化每个设计选择的效果与代价。

项目同时是复试准备载体：目标是在 7–8 分钟专业问答里，能把自己的设计、数据、失败和取舍讲清楚
（不依赖现场演示）。

## 2. 做（In scope）

| 范围 | 内容 | 阶段 |
|---|---|---|
| 语料 | 25 个冻结的 Markdown 文件（`data/corpus/`，来源见 SOURCE.md） | P0 已完成 |
| 切块 | Markdown 标题感知 + token 滑窗；chunk 带 source、heading、行号、token 数 | P1 |
| Embedding | 调本机 `llama-server` 的 `/v1/embeddings`；批量入库；L2 归一化 | P1 |
| 检索 | 先用 Flat 暴力余弦 top-k（正确性基线） | P1 |
| 生成 | 拼 prompt → `/v1/chat/completions` → 带编号引用与来源清单 | P1 |
| 评测 | ≥50 题（含 gold chunk id、无法回答题）；Hit@k、Recall@k、MRR、人工评分 | P2 |
| 对照 | BM25、RRF hybrid、可选 rerank、可选 HNSW；一次只改一个变量 | P3 |
| 消融 | chunk 大小、top-k、上下文预算；时延/内存；失败案例 | P4 |
| 交付 | README、architecture、decisions、experiments、面试问答卡 | P5 |

**可选项**：HNSW（hnswlib）、reranker（bge-reranker-base）、增量索引。时间不足时优先保证
dense baseline + 评测 + 引用 + 失败案例。

## 3. 明确不做（Out of scope）

- **不做前端 / UI**：只用命令行、curl、日志；不做 Web、桌面窗口、浏览器插件。
  - **例外（2026-12-31 追加）**：为了人工检验 P1，增加了本地只读检验台 `mini-rag serve`（`web/`，仅监听 `127.0.0.1:8090`）。
    它是验收/展示工具，不是产品前端，也不改变核心实验范围；证据见 `artifacts/p1/verification.md` 第 9 节与 `../project-plan/PROGRESS.md`。
- **不做通用文档解析**：只处理 Markdown；不做 PDF/DOCX/OCR、图片、扫描件、音视频。（多模态不做。）
- **不训练 / 不微调模型**：不改 LLM 权重、不自训 embedding、不训练 reranker。
- **不做 Agentic RAG**：不引入多 Agent、工具调用、任务规划、复杂 graph RAG。
  （查询改写/多步检索如想尝试，只作为 P4 之后的明确新范围。）
- **不调用外部 LLM / embedding API**：全部走本机 llama.cpp 服务；不出网传文档。
- **不做生产化**：不做认证、多租户、分布式、限流、审计、高可用、线上监控。
- **不追求 SOTA 分数**：目标是把链路、评测和权衡讲清；不刷榜、不把负结果藏起来。
- **不重复实现推理引擎、向量库或分词器**：LLM 用 llama.cpp；HNSW 若做用 hnswlib；不重复造轮子。
- **不把这件事包装成新算法/研究贡献**：这是工程实现 + 实验分析项目；引用他人工作要说明。

## 4. 约束与固定输入

- 机器：Apple M5，16 GB 内存，10 核，macOS；C++17/20 + CMake + Ninja（已就绪）。
- 模型（已校验，2026-12-27）：
  - chat：`models/qwen2.5-3b-instruct-q4_k_m.gguf`（Q4_K_M，Qwen2.5-3B-Instruct）
  - embedding：`models/bge-base-en-v1.5-f16.gguf`（F16，BGE-base-en-v1.5→768 维）
- 服务：embedding `127.0.0.1:8081`；chat `127.0.0.1:8080`；均本机 llama-server。
  - 构建时 OpenSSL 未找到 → llama-server 不支持对外 HTTPS；**我们只用 localhost HTTP**，不影响。
  - 没有 embedded WebUI → 用 CLI/curl，不依赖界面。
- 语料固定为 `a7309679fed956cbe27856a5e013835b8c658db5` 的 25 个 Markdown 文件；
  实验期间不改语料，否则全部重跑。
- 推理与向量计算在本机；模型文件不进 git。
- 时间预算：3 周 × 每天 1.5–2 小时（若只有 10 天，按 PROJECT_PLAN 的压缩版：只做必做项）。
- 代码主链路用 C++；评测脚本/绘图可用 Python，但评测规则与数据必须可复现。

## 5. 成功标准（Definition of Done）

1. 从 `mini-rag/` 能一条命令建索引，一条命令做检索，一条命令问答；答案带 `[n]` 引用，
   能回溯到文件、标题路径、行号。
2. `eval/questions.jsonl` ≥50 题，含 gold chunk ID 与题型；评测命令可一键重跑并输出 JSON。
3. 至少一张对照表（同一评测集、同一模型、同一语料）：dense flat baseline、BM25、RRF hybrid；可选 rerank/HNSW。
4. 至少 3–5 个失败案例：输入、错在哪层、根因假设、验证、下一步。
5. README + architecture + decisions（≥5 条 ADR）+ experiments 完成；所有数字可追溯到 results 文件。
6. 能脱稿 60 秒讲清项目；能接住“为什么这样做、数据呢、如果……怎么办”的追问；
   能明确说清自己写的部分 vs llama.cpp/开源库的部分。

## 6. P0 退出标准（已达成）

- [x] llama.cpp 已构建（`build/llama.cpp/bin/`），两个 server 的 `/health` 返回 ok。
- [x] embedding 返回 768 维；chat 正常回复；两个模型 SHA-256 与 HF 值一致。
- [x] `llama-retrieval` 示例跑通（top-3 + similarity）。
- [x] 语料冻结（25 个文件，460 KB），SOURCE.md 已记录来源 commit 与 MIT 许可。
- [x] scope 与 architecture 文档已写；第一次 git commit 完成。

## 7. P1 的边界（下一阶段）

**只做：** chunker → 批量 embedding → Flat 余弦 top-k → prompt 模板 + 引用 → CLI
`index / search / ask` → 5 个手选问题手测通过。

**不在 P1 做：** BM25、RRF、HNSW、reranker、完整评测集（这些属于 P2/P3）。
先让 baseline 正确、可复现，再谈优化。

## 8. 变更控制

- 缩小范围可直接在 TASKS.md 标记；扩大范围必须写一条决策记录（为什么现在要做、挤掉什么）。
- 任何影响语料、评测集、模型、chunk 参数的改变，都要在 `docs/decisions.md` 与 `PROGRESS.md` 留痕。
- 面试时没做的部分就直说“没做/没测”，不把计划当结果，不编数字。
