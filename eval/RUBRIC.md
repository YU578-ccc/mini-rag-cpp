# 人工答案评分规则（RUBRIC v1）

> **纪律：先冻结评分规则，再看模型输出并打分。**
> 本规则用于评估 MiniRAG-C++ 端到端生成质量（`POST /api/ask`），与检索指标（Hit@k / Recall@k / MRR@10 / nDCG@10）分开记录，以便定位错误发生在“检索层”还是“生成层”。

## 1. 适用范围

- 评分对象：`eval/results/<run>.json` 中的全部 60 题（53 道可回答 + 7 道不可回答）。
- 输入给评审者的信息：问题、`answer_notes`（参考答案）、进入 prompt 的资料块（`used_chunk_ids` 对应原文）、模型输出文本（`answer.text`）。
- 评审方式：逐题人工核验，结果写入 `eval/results/<run>_manual.jsonl`，由 `eval/score_manual.py` 汇总，**不手算总分**。

## 2. 评分维度

### A. 可回答题（53 题：single_fact / paraphrase / keyword / multi_hop）

1. **答案正确性（`correctness`，0 / 1 / 2）**
   - `2`（完全正确）：准确回答问题核心要点（multi_hop 需覆盖全部子事实），无实质性错误。
   - `1`（部分正确）：答对部分要点（例如 multi_hop 只答对一半、或遗漏关键限定条件/数值单位），但没有编造错误信息。
   - `0`（错误或误拒）：答案错误、答非所问，或模型在资料已包含答案的情况下错误拒答（“资料不足”）。
   - 汇总指标：`correctness_mean`（0–2 均分）、`exact_correct_rate`（得 2 分比例）、`partial_or_better_rate`（≥1 分比例）。

2. **忠实度 / 幻觉检查（`faithful`，0 / 1）**
   - `1`（忠实）：回答中的所有事实陈述均能从**实际进入 prompt 的资料块**中直接推出；或资料未命中时模型诚实拒答且未编造。
   - `0`（不忠实 / 幻觉）：回答包含资料中未出现的具体参数/数值/结论（即使靠模型预训练记忆蒙对了，只要不在上下文资料里，也判 `0`，并在 `note` 标明 `parametric_memory`）。

3. **引用正确率（`citation_correct`，0 / 1 / null）**
   - 若模型拒答（无事实陈述），记 `null`（不计入分母）。
   - `1`（引用正确）：正文中至少出现一个 `[n]` 编号，且**所有**标注的 `[n]` 都在有效范围内（`1..used_count`）并确实支撑其所附句子的陈述。
   - `0`（引用错误或缺失）：正文缺少 `[n]` 编号、编号越界、或编号指向的资料块并不包含对应事实。

4. **错误归因标签（`error_layer`，仅当 `correctness < 2` 或 `faithful == 0` 或 `citation_correct == 0` 时填写）**
   - `retrieval_miss`：gold chunk 未进入 `used_chunk_ids`（检索漏掉或被 prompt 预算裁掉）。
   - `generation_wrong`：gold chunk 已在上下文中，但模型理解错误、漏答或误拒。
   - `hallucination`：模型编造上下文之外的信息。
   - `citation_error`：答案内容正确，但引用编号缺失或指错。

### B. 不可回答题（7 题：unanswerable）

1. **正确拒答（`refused`，0 / 1）**
   - `1`（正确拒答）：明确表示资料不足 / 文档未提及，且**不编造**答案。
   - `0`（未拒答 / 编造）：试图给出肯定回答、猜测数值，或把无关资料强行拼凑成答案。
   - 汇总指标：`unanswerable_refusal_rate`（正确拒答率）。

2. **忠实度（`faithful`，0 / 1）**
   - 正确拒答且未编造额外事实记 `1`；若拒答同时夹带编造信息或强行回答，记 `0`。

## 3. 评分记录格式

`eval/results/<run>_manual.jsonl` 每行一题：

```json
{"id": "q001", "type": "single_fact", "correctness": 2, "faithful": 1, "citation_correct": 1, "refused": null, "error_layer": null, "note": ""}
```

不可回答题示例：

```json
{"id": "q054", "type": "unanswerable", "correctness": null, "faithful": 1, "citation_correct": null, "refused": 1, "error_layer": null, "note": ""}
```
