# P0 验收记录

记录时间：2026-12-27T16:21:13+08:00

## 1. 两个 llama-server

| 服务 | 地址 | /health |
|---|---|---|
| embedding | http://127.0.0.1:8081 | {"status": "ok"} |
| chat | http://127.0.0.1:8080 | {"status": "ok"} |

## 2. Embedding

`POST /v1/embeddings` with `{"input":"hello"}` -> 向量维度 **768**（bge-base-en-v1.5 期望 768）。

## 3. Chat

`POST /v1/chat/completions` with `"用一句话解释 RAG，不要超过30字。"` -> finish_reason=`stop`:

> RAG：利用检索相关资料辅助回答问题。

## 4. 模型文件 SHA-256 校验

| 文件 | bytes | SHA-256 | 期望 |
|---|---:|---|---|
| qwen2.5-3b-instruct-q4_k_m.gguf | 2104932768 | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` | 与 HF 一致 ✅ |
| bge-base-en-v1.5-f16.gguf | 218789984 | `88360fdf8521af0ac08d43818bd272da679ab97c685d9b273c48efd01a4187c2` | 与 HF 一致 ✅ |

（SHA 值来自 HF-Mirror API；已用 `shasum -a 256` 本地核对通过。）

## 5. 官方 retrieval 示例

命令见 `retrieval-smoke.log`。输入 query：`How is llama-retrieval used?`
输出 top-3 的 similarity：0.743649, 0.729611, 0.562850。

- 原始日志：[retrieval-smoke.log](retrieval-smoke.log)
- 它只做检索，不生成答案；下一步 P1 才是带引用的生成。

## 6. 结论

P0 验收通过：环境可跑、语料冻结（25 个 Markdown，见 [SOURCE.md](../../data/corpus/SOURCE.md)）、
scope 与 architecture 文档已写、第一次 commit 完成。
