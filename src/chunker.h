#pragma once

#include <functional>
#include <string>
#include <vector>

struct Chunk {
    std::string chunk_id;
    std::string source;
    std::vector<std::string> heading_path;
    int line_start = 0;   // 1-based, inclusive
    int line_end = 0;     // 1-based, inclusive
    std::string text;
    int token_count = 0;
    std::string content_sha256;
};

struct ChunkerOptions {
    int chunk_size = 400;  // target tokens per chunk
    int overlap = 80;      // target overlap tokens between consecutive chunks
};

using TokenCounter = std::function<int(const std::string&)>;

// Split Markdown by ATX heading sections, then by a token-count sliding window.
// Fenced code blocks are never treated as headings. Text includes the heading
// lines that fall inside the window. A single very long line may exceed the
// target on its own; it is kept intact rather than split in the middle.
std::vector<Chunk> chunk_markdown(const std::string& source,
                                  const std::string& content,
                                  const ChunkerOptions& options,
                                  const TokenCounter& count_tokens);
