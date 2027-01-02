#include "hybrid.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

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

std::vector<SearchHit> deduplicate_hits(const std::vector<SearchHit>& hits,
                                        const std::vector<Chunk>& chunks) {
    std::vector<SearchHit> out;
    out.reserve(hits.size());
    std::unordered_set<std::string> seen;
    seen.reserve(hits.size());
    for (const SearchHit& hit : hits) {
        if (hit.index >= chunks.size()) {
            throw std::out_of_range("deduplicate_hits: hit index out of range");
        }
        const Chunk& chunk = chunks[hit.index];
        const std::string& key = chunk.content_sha256.empty() ? chunk.text : chunk.content_sha256;
        if (seen.insert(key).second) {
            out.push_back(hit);
        }
    }
    return out;
}

std::vector<SearchHit> reorder_lost_in_middle(const std::vector<SearchHit>& hits) {
    if (hits.size() <= 2) {
        return hits;
    }
    std::vector<SearchHit> out(hits.size());
    std::size_t left = 0;
    std::size_t right = hits.size() - 1;
    for (std::size_t i = 0; i < hits.size(); ++i) {
        if (i % 2 == 0) {
            out[left++] = hits[i];
        } else {
            out[right--] = hits[i];
        }
    }
    return out;
}
