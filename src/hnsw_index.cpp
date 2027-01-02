#include "hnsw_index.h"

#include "hnswlib.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

struct HnswIndex::Impl {
    std::unique_ptr<hnswlib::InnerProductSpace> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> alg;
};

HnswIndex::HnswIndex() : impl_(std::make_unique<Impl>()) {}
HnswIndex::~HnswIndex() = default;
HnswIndex::HnswIndex(HnswIndex&&) noexcept = default;
HnswIndex& HnswIndex::operator=(HnswIndex&&) noexcept = default;

void HnswIndex::build(const std::vector<float>& vectors,
                      std::size_t dim,
                      std::size_t m,
                      std::size_t ef_construction,
                      std::size_t random_seed) {
    if (dim == 0) {
        throw std::invalid_argument("HnswIndex::build: dim must be > 0");
    }
    if (vectors.size() % dim != 0) {
        throw std::invalid_argument("HnswIndex::build: vectors size is not a multiple of dim");
    }
    const std::size_t count = vectors.size() / dim;
    count_ = count;
    dim_ = dim;
    m_ = m;
    ef_construction_ = ef_construction;

    const auto t0 = std::chrono::steady_clock::now();
    impl_->space = std::make_unique<hnswlib::InnerProductSpace>(dim);
    impl_->alg = std::make_unique<hnswlib::HierarchicalNSW<float>>(
        impl_->space.get(), std::max<std::size_t>(count, 1), m, ef_construction, random_seed);

    for (std::size_t i = 0; i < count; ++i) {
        impl_->alg->addPoint(vectors.data() + i * dim, static_cast<hnswlib::labeltype>(i));
    }
    const auto t1 = std::chrono::steady_clock::now();
    build_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<SearchHit> HnswIndex::search(const std::vector<float>& query,
                                         std::size_t k,
                                         std::size_t ef_search) const {
    if (k == 0 || count_ == 0 || !impl_->alg) {
        return {};
    }
    if (query.size() != dim_) {
        throw std::invalid_argument("HnswIndex::search: query dimension mismatch");
    }
    const std::size_t result_k = std::min(k, count_);
    impl_->alg->setEf(std::max(ef_search, result_k));

    auto pq = impl_->alg->searchKnn(query.data(), result_k);
    std::vector<SearchHit> hits;
    hits.reserve(pq.size());
    while (!pq.empty()) {
        const auto top = pq.top();
        pq.pop();
        // InnerProductSpace returns distance = 1.0 - inner_product
        const double cosine = 1.0 - static_cast<double>(top.first);
        hits.push_back(SearchHit{static_cast<std::size_t>(top.second), cosine});
    }

    std::sort(hits.begin(), hits.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.index < b.index;
    });
    return hits;
}
