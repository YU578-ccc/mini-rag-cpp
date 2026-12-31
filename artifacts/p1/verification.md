# P1 验收记录 — Dense baseline

日期：2026-12-31（Asia/Shanghai）
状态：**P1 完成**。下一步进入 P2（评测集）。

## 1. 本次实现

- `src/chunker.{h,cpp}`：Markdown ATX 标题路径、fenced code 保护、token 滑窗（400 / overlap 80）、超长行按 token 再切、`chunk_id` / `content_sha256`。
- `src/embedding_client.{h,cpp}`：`/v1/embeddings` 批量客户端 + L2 归一化；`/tokenize` 计数缓存。
- `src/vector_index.{h,cpp}`：Flat 余弦 top-k、二进制 f32 读写。
- `src/prompt.{h,cpp}`：带来源编号的 RAG prompt、按 chat tokenizer 预算裁剪 top-k、保留引用顺序。
- `src/chat_client.{h,cpp}`：`/v1/chat/completions` 客户端。
- `src/main.cpp`：`index` / `search` / `ask` 三个 CLI。
- `third_party/`：从 llama.cpp vendor 复制的 cpp-httplib、nlohmann/json、SHA-256（离线可构建）。
- `tests/`：chunker / retrieval 单元测试。

## 2. 构建与测试

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

- 构建成功，0 个编译 warning（自有代码用了 `-Wall -Wextra`）。见 [build.log](build.log)。
- `ctest`：2/2 通过（`chunker`, `retrieval`）。见 [ctest.log](ctest.log)。

## 3. Index（Dense baseline）

```bash
./build/mini-rag index --corpus data/corpus --out data/index --chunks data/chunks.jsonl
```

- 输入：25 个 Markdown（`SOURCE.md` 被排除，不当语料）。
- 输出：**581 chunks**，**dim=768**，`chunks.jsonl` 619 KB、`vectors.f32` 1.7 MB。
- token：total 150,909，avg 259.7，min 13，max 400；超长单行自动按 token 拆分（有 6 个 chunk 共享同一源行号）。
- 所有 581 个 chunk_id 唯一；所有向量 L2 归一化（第 2 次重建后最大范数误差 3e-8）。
- 记录见 [index.log](index.log)、[index-rebuild.log](index-rebuild.log)；`data/index/meta.json` 是生成物（已 gitignore）。

## 4. 可复现性

```bash
sha256sum data/chunks.jsonl data/index/vectors.f32
rm -rf data/index data/chunks.jsonl
./build/mini-rag index --corpus data/corpus --out data/index --chunks data/chunks.jsonl
```

- **chunks.jsonl 完全确定**：首次与清理重建后 SHA-256 相同：
  `467897db85232895b3ca6d9d33d8c93ca82617fa380a9bfc8d798ff682eab974`
- 向量文件：首次 index 的 SHA 与重建后不同（GPU/后端数值差异）；重建后**连续两次** index 得到相同 SHA：
  `b803ea4916f62e1938256ffe4ee190e50e1bc36d7a184fcce27dafdf92cd1e6f`。
  后续对照实验应固定使用的这个索引文件（不要重新生成后混着比）。
- 重建前后各跑一次 5 题：5 题使用的 top-5 chunk 与 prompt 完全相同；Q1–Q4 答案逐字一致，
  Q5 只是措辞差一个词（“可能如” vs “可能是”），没有固定 seed，生成文本不是逐字可复现的。
- 因此：**评测看来源/指标/语义；不要用生成文本的精确 hash 做验收**。P2 固定 seed/记录设置。

哈希记录见 [index-hashes-before.txt](index-hashes-before.txt)、[index-hashes-after.txt](index-hashes-after.txt)。

## 5. Search 抽样

```bash
./build/mini-rag search "How is llama-retrieval used?" --top-k 5
```

Top-1：`5496db8fc231976a`，score **0.763762**，`retrieval-README.md`（标题 `llama.cpp/examples/retrieval`，行 1–6）。
完整输出见 [search-demo.txt](search-demo.txt)。

> 说明：第二次检索中的 `Usage` 标题块等高相似 chunk 也进入了 top-5；3B 小而 dense baseline 的检索噪声是真实观察，
> 不是 bug。P2 会系统量化 Recall/MRR，P3 再比较 BM25/hybrid/rerank。

## 6. 5 题端到端 smoke（top_k=5、prompt budget=3000、temperature=0）

每题的完整输出：[smoke/q01.txt](smoke/q01.txt) … [q05.txt](smoke/q05.txt)；完整 prompt/answer/score 的 JSON：
[smoke/q01.json](smoke/q01.json) … [q05.json](smoke/q05.json)；机器可读汇总：[smoke/summary.json](smoke/summary.json)。

| # | 问题 | top-1 chunk | score | 回答摘要 | 行内引用 |
|---|---|---|---:|---|---|
| 1 | What does the llama-retrieval example demonstrate? | `5496db8fc231976a` | 0.8146 | 说明基于余弦相似度的简单检索技术 | ✅ `[1]` |
| 2 | How do I install llama.cpp with Homebrew? | `57138c83171b9ee7` | 0.8714 | 给出 `brew install llama.cpp` | ✅ `[1]` |
| 3 | What is the main goal of llama.cpp? | `5adb8628a4ace2e4` | 0.8763 | 最少配置、广泛硬件上做 LLM/MLLM 推理 | ✅ `[1]` |
| 4 | What does the llama-server /health endpoint return? | `d1674af16930ae46` | 0.7488 | 503 Loading model / 200 `{"status":"ok"}` | ✅ `[1]`（在句首） |
| 5 | What does the /tokenize endpoint do? | `c0100bfe6aacae4f` | 0.7391 | 把文本转成 token，并列出参数 | ✅ `[1]` |

**验收：5/5 回答正确、5/5 含 `[n]` 引用、5/5 top-1 是能支持答案的 gold chunk。**

已知小毛病（留到 P2/后续）：
- Q4 的引用落在句首（`[1] llama-server...`），不是句末；Q5 引用在末尾。3B 模型的格式服从不是 100% 稳定。
- Q5 回答较长，包含细节；不代表质量指标，只是 smoke。
- 没有固定随机 seed，所以重跑时措辞可能微变（语义相同）。
- 这 5 题是为“流程正确性”选的可回答问题，**不是评测集**，不能当 Recall/准确率。

## 7. 备注：Prompt 迭代

试了 4 个模板后，最终采用“有相关资料就直接回答；正文必须出现来源编号；只有完全无关才拒答”的简洁版本。
详见 `ask-logs/` 里的历史 prompt 快照；`smoke/q*.json` 是最终接受版本。之前出现过：
- 示例句被 3B 模型照抄到其他问题 → 删示例；
- 改为更强“只许资料”约束后，模型对明显有答案的问题也回答“资料不足” → 改为正面指令；
- `[n]` 占位符被原样输出 → 不在 prompt 中写 `[n]`，只写“例如 [1]”。
这些失败尝试保留在 `artifacts/p1/ask-logs/` 与 `ask-first/second/third.txt`，是本次工程过程的一部分。

## 8. 下一步

**P2**：写 `eval/questions.jsonl`（约 60 题：单事实/改写/关键词/跨段/不可回答），实现 Hit@5、Recall@5、MRR@10 和人工评分规则，
跑 dense baseline 的数值结果。目前 5 题的来源命中只是 smoke，不构成系统评测。

## 9. 可视化检验台（附加验收）

`mini-rag serve --port 8090` 提供本地三页交互仪表盘（问答实验台 / Chunk 浏览器 / 索引与语料），
复用现有 `EmbeddingClient`、`ChatClient`、Flat 检索与 `build_rag_prompt`。API 已用 curl 验证：
`/api/meta` 返回 581 chunks、25 来源、768 维；`/api/search` 的 top-1 与 CLI 一致；
`/api/ask` 返回 prompt、answer、hits、citation 与耗时；非法请求返回 400。

用 WKWebView（macOS WebKit，真实 JS/DOM）加载页面并模拟交互，结果：

- 首页：`statChunks=581`、`statSources=25`、`statDim=768`、embedding/chat 状态 online；
- 点击“生成回答”：出现带 `[1]` 的回答，渲染 5 个 hit-card、1 个可点击引用；
- Chunk 浏览器：20 行/页、显示 1–20 / 581；来源筛选 `install.md` 后显示 6 个 chunk；
- 索引页：25 个来源条渲染，meta 显示 commit/dim/参数。

截图：[首页](dashboard-home.png) · [问答结果](dashboard-ask.png) · [Chunk 浏览器](dashboard-chunks.png) · [索引页](dashboard-index.png)。
（WebKit 的缓存目录没有权限的 warning 只影响它自己的缓存，不影响页面加载和截图。）
