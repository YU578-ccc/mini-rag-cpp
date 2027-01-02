#include "hybrid.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

std::vector<SearchHit> rrf_fuse(const std::vector<std::vector<SearchHit>>& ranked_lists,
                                std::size_t k,
                                double rrf_k) {
    if (rrf_k <= 0.0) {
        throw std::invalid_argument("rrf_fuse: rrf_k must be > 0");
    }
    if (k == 0) {
        return {};
    }

    std::unordered_map<std::size_t, double> scores;
    for (const auto& list : ranked_lists) {
        for (std::size_t i = 0; i < list.size(); ++i) {
            const double rank = static_cast<double>(i + 1);
            scores[list[i].index] += 1.0 / (rrf_k + rank);
        }
    }

    std::vector<SearchHit> hits;
    hits.reserve(scores.size());
    for (const auto& entry : scores) {
        hits.push_back(SearchHit{entry.first, entry.second});
    }

    const std::size_t result_k = std::min(k, hits.size());
    std::partial_sort(hits.begin(),
                      hits.begin() + static_cast<std::ptrdiff_t>(result_k),
                      hits.end(),
                      [](const SearchHit& a, const SearchHit& b) {
                          if (a.score != b.score) {
                              return a.score > b.score;
                          }
                          return a.index < b.index;
                      });
    hits.resize(result_k);
    return hits;
}
