#include "bm25_index.h"
#include "hnsw_index.h"
#include "hybrid.h"
#include "vector_index.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

void test_l2_normalize() {
    std::vector<float> v{3.0F, 4.0F};
    l2_normalize(v);
    require(std::fabs(v[0] - 0.6F) < 1e-6F, "x component");
    require(std::fabs(v[1] - 0.8F) < 1e-6F, "y component");

    bool threw = false;
    try {
        std::vector<float> zero{0.0F, 0.0F};
        l2_normalize(zero);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "zero vector should throw");
}

void test_top_k_order_and_determinism() {
    std::vector<float> vectors{
        1.0F, 0.0F,
        0.0F, 1.0F,
        0.70710678F, 0.70710678F,
    };
    const std::vector<float> query{1.0F, 0.0F};
    const auto top2 = top_k_cosine(query, vectors, 2, 2);
    require(top2.size() == 2, "top-k size");
    require(top2[0].index == 0, "exact match should rank first");
    require(std::fabs(top2[0].score - 1.0) < 1e-6, "exact match score");
    require(top2[1].index == 2, "diagonal vector should rank second");
    require(std::fabs(top2[1].score - 0.70710678) < 1e-5, "diagonal score");

    const auto all = top_k_cosine(query, vectors, 2, 99);
    require(all.size() == 3, "k larger than count is clamped");
    require(all[2].index == 1, "last index should be orthogonal vector");
    require(std::fabs(all[2].score) < 1e-6, "orthogonal score");
}

void test_bm25_tokenizer_and_scoring() {
    const auto toks = tokenize_bm25("Use --spec-draft-p-split and server-intel on the GPU!");
    bool has_full_flag = false;
    bool has_server_intel = false;
    bool has_stopword = false;
    for (const auto& t : toks) {
        if (t == "spec-draft-p-split") has_full_flag = true;
        if (t == "server-intel") has_server_intel = true;
        if (t == "the" || t == "on" || t == "and") has_stopword = true;
    }
    require(has_full_flag, "bm25 tokenizer should preserve hyphenated flag");
    require(has_server_intel, "bm25 tokenizer should preserve server-intel");
    require(!has_stopword, "bm25 tokenizer should filter stopwords");

    std::vector<Chunk> chunks(3);
    chunks[0].text = "ghcr.io/ggml-org/llama.cpp:server-intel provides SYCL support on linux/amd64.";
    chunks[1].text = "llama-server supports HTTP endpoints for chat completions and embeddings.";
    chunks[2].text = "local/llama.cpp:server is a generic docker image without SYCL.";

    BM25Index bm25;
    bm25.build(chunks, 1.2, 0.75);
    require(bm25.doc_count() == 3, "bm25 doc_count");
    const auto hits = bm25.search("Which image tag is server-intel with SYCL?", 3);
    require(!hits.empty() && hits[0].index == 0, "bm25 should rank server-intel doc first");
    require(bm25.search("", 5).empty(), "bm25 empty query should return empty");
}

void test_rrf_fusion() {
    const std::vector<SearchHit> dense{{2, 0.9}, {0, 0.8}, {1, 0.7}};
    const std::vector<SearchHit> bm25{{0, 12.0}, {3, 8.0}};
    const auto fused = rrf_fuse({dense, bm25}, 5, 60.0);
    require(fused.size() == 4, "rrf union size");
    // doc 0 is rank 2 in dense (1/62) + rank 1 in bm25 (1/61) -> highest
    require(fused[0].index == 0, "rrf should boost item appearing in both lists");
    const double expected_0 = 1.0 / 62.0 + 1.0 / 61.0;
    require(std::fabs(fused[0].score - expected_0) < 1e-9, "rrf exact score formula");
}

void test_hnsw_matches_flat() {
    std::vector<float> vectors{
        1.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 1.0F,
        0.70710678F, 0.70710678F, 0.0F,
    };
    HnswIndex hnsw;
    hnsw.build(vectors, 3, 16, 100, 42);
    const std::vector<float> query{1.0F, 0.0F, 0.0F};
    const auto hits = hnsw.search(query, 2, 50);
    require(hits.size() == 2, "hnsw top-2 size");
    require(hits[0].index == 0, "hnsw exact match first");
    require(std::fabs(hits[0].score - 1.0) < 1e-5, "hnsw cosine score");
    require(hits[1].index == 3, "hnsw second nearest match");
}

void test_deduplicate_and_reorder_and_empty() {
    require(rrf_fuse({}, 5, 60.0).empty(), "rrf empty input");
    require(rrf_fuse({{}}, 5, 60.0).empty(), "rrf single empty list");

    std::vector<Chunk> chunks(3);
    chunks[0].content_sha256 = "aaa";
    chunks[1].content_sha256 = "bbb";
    chunks[2].content_sha256 = "aaa";  // duplicate content of chunk 0

    const std::vector<SearchHit> dup_hits{{0, 0.9}, {2, 0.85}, {1, 0.8}};
    const auto deduped = deduplicate_hits(dup_hits, chunks);
    require(deduped.size() == 2, "deduplicate should drop duplicate sha256");
    require(deduped[0].index == 0 && deduped[1].index == 1, "deduplicate preserves highest-ranked order");

    const std::vector<SearchHit> five{{10, 0.9}, {20, 0.8}, {30, 0.7}, {40, 0.6}, {50, 0.5}};
    const auto reordered = reorder_lost_in_middle(five);
    // Expected: [10, 30, 50, 40, 20] -> rank 1 at front, rank 2 at back, lowest in middle
    require(reordered.size() == 5, "reorder size");
    require(reordered[0].index == 10, "rank 1 stays first");
    require(reordered[4].index == 20, "rank 2 placed at end");
    require(reordered[2].index == 50, "lowest rank placed in middle");
}

}  // namespace

int main() {
    test_l2_normalize();
    test_top_k_order_and_determinism();
    test_bm25_tokenizer_and_scoring();
    test_rrf_fusion();
    test_hnsw_matches_flat();
    test_deduplicate_and_reorder_and_empty();
    std::cout << "test_retrieval: all tests passed\n";
    return 0;
}
