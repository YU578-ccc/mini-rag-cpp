#pragma once

#include "vector_index.h"

#include <cstddef>
#include <vector>

// Reciprocal Rank Fusion:
//   score(d) = sum_i 1.0 / (rrf_k + rank_i(d))
// where rank_i(d) is 1-based position in ranked_lists[i].
// Ties are broken deterministically by smaller chunk index.
std::vector<SearchHit> rrf_fuse(const std::vector<std::vector<SearchHit>>& ranked_lists,
                                std::size_t k,
                                double rrf_k = 60.0);
