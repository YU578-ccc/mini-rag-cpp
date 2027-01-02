#pragma once

#include "chunker.h"
#include "vector_index.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// Tokenizes technical Markdown/English text for BM25:
// - lowercases ASCII
// - extracts alphanumeric/hyphen/underscore identifiers (e.g. "server-intel", "llama_moe_cache")
//   and also emits split sub-tokens for compound identifiers so both exact flags and parts match
// - filters common English stopwords
std::vector<std::string> tokenize_bm25(const std::string& text);

struct BM25Posting {
    std::size_t doc_id = 0;
    std::uint32_t tf = 0;
};

class BM25Index {
public:
    void build(const std::vector<Chunk>& chunks, double k1 = 1.2, double b = 0.75);

    std::vector<SearchHit> search(const std::string& query, std::size_t k) const;

    std::size_t doc_count() const { return doc_lengths_.size(); }
    std::size_t vocab_size() const { return postings_.size(); }
    double avg_doc_length() const { return avgdl_; }
    double k1() const { return k1_; }
    double b() const { return b_; }

private:
    double k1_ = 1.2;
    double b_ = 0.75;
    double avgdl_ = 0.0;
    std::vector<std::uint32_t> doc_lengths_;
    std::unordered_map<std::string, std::vector<BM25Posting>> postings_;
};
