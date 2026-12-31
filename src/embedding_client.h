#pragma once

#include <memory>
#include <string>
#include <vector>

class EmbeddingClient {
public:
    explicit EmbeddingClient(const std::string& base_url, int read_timeout_seconds = 300);
    ~EmbeddingClient();

    EmbeddingClient(EmbeddingClient&&) noexcept;
    EmbeddingClient& operator=(EmbeddingClient&&) noexcept;
    EmbeddingClient(const EmbeddingClient&) = delete;
    EmbeddingClient& operator=(const EmbeddingClient&) = delete;

    // Calls /v1/embeddings and returns L2-normalized vectors in input order.
    std::vector<std::vector<float>> embed(const std::vector<std::string>& inputs);

    // Calls /tokenize (add_special=false). Cached by text for one process.
    int count_tokens(const std::string& text);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
