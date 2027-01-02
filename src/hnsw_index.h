#pragma once

#include "vector_index.h"

#include <cstddef>
#include <memory>
#include <vector>

class HnswIndex {
public:
    HnswIndex();
    ~HnswIndex();
    HnswIndex(HnswIndex&&) noexcept;
    HnswIndex& operator=(HnswIndex&&) noexcept;
    HnswIndex(const HnswIndex&) = delete;
    HnswIndex& operator=(const HnswIndex&) = delete;

    // Builds an HNSW index over L2-normalized row-major vectors using InnerProduct space.
    // random_seed is fixed for deterministic graph construction.
    void build(const std::vector<float>& vectors,
               std::size_t dim,
               std::size_t m = 16,
               std::size_t ef_construction = 200,
               std::size_t random_seed = 42);

    // Searches top-k nearest neighbors with given ef_search.
    // Returned scores are cosine similarities (1.0 - inner_product_distance).
    std::vector<SearchHit> search(const std::vector<float>& query,
                                  std::size_t k,
                                  std::size_t ef_search = 50) const;

    std::size_t size() const { return count_; }
    std::size_t dim() const { return dim_; }
    std::size_t param_m() const { return m_; }
    std::size_t param_ef_construction() const { return ef_construction_; }
    double build_ms() const { return build_ms_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::size_t count_ = 0;
    std::size_t dim_ = 0;
    std::size_t m_ = 16;
    std::size_t ef_construction_ = 200;
    double build_ms_ = 0.0;
};
