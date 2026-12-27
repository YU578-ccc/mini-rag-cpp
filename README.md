# MiniRAG-C++

A small, evaluable local document RAG engine written in C++ on top of llama.cpp.
It answers questions over a frozen snapshot of llama.cpp documentation, with numbered citations.

> 目标：把 RAG 的每个环节做对、量出来、讲清楚；为 7–8 分钟专业问答提供可验证的项目材料（无现场演示）。

## 当前状态（2026-12-27）

- ✅ **P0 完成**：环境、模型、两个 llama-server（8080 chat / 8081 embedding）、语料冻结、设计文档。
- ⏳ **P1 尚未实现**：还没有应用代码；下一步是 chunker → embedding → Flat 检索 → 引用回答。
- 已构建的 llama.cpp 在 `../build/llama.cpp/bin/`；模型在 `../models/`（不进 git）。

## 文档

| 文件 | 内容 |
|---|---|
| [docs/scoping.md](docs/scoping.md) | 目标、做/不做、成功标准（P1 边界） |
| [docs/architecture.md](docs/architecture.md) | v0 架构图、模块职责、数据契约、CLI 目标 |
| [data/corpus/SOURCE.md](data/corpus/SOURCE.md) | 冻结语料：来源 commit、MIT 许可、25 个文件 |
| [../project-plan/TASKS.md](../project-plan/TASKS.md) | 接下来的可勾选任务（当前在 P1） |
| [../project-plan/PROJECT_PLAN.md](../project-plan/PROJECT_PLAN.md) | 完整三周路线、评测与复试设计 |

## 环境（已验证）

- 语料：`data/corpus/`，25 个 Markdown 文件，约 460 KB。
- 有效模型：
  - `../models/qwen2.5-3b-instruct-q4_k_m.gguf`（chat，8080）
  - `../models/bge-base-en-v1.5-f16.gguf`（embedding，8081，768 维）
- 服务验证：`curl http://127.0.0.1:8081/health`、`curl http://127.0.0.1:8080/health` 均为 `{"status":"ok"}`。
- 本机构建没有 OpenSSL（不做对外 HTTPS）也没有 embedded WebUI；只用 localhost HTTP，不依赖它们。

## P1 下一步（摘要）

1. `src/chunker`：Markdown 标题路径 + token 滑窗（初始 400 tokens / overlap 80）；
2. `/v1/embeddings` 批量入库，L2 归一化，Flat 余弦 top-k；
3. prompt（编号 + 来源）→ `/v1/chat/completions` → `[n]` 引用与来源清单；
4. CLI：`index` / `search` / `ask`；5 个手选问题验收。

详细任务见 [TASKS.md](../project-plan/TASKS.md) 的 P1。做实验时记住：先 baseline，后增强；没测的数字不写。
