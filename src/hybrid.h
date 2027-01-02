#pragma once

#include "chunker.h"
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

// Removes duplicate hits whose chunks share identical content_sha256 (or identical text if sha256 is empty),
// preserving the first (highest-ranked) occurrence.
std::vector<SearchHit> deduplicate_hits(const std::vector<SearchHit>& hits,
                                        const std::vector<Chunk>& chunks);

// Reorders ranked hits to mitigate Lost-in-the-Middle:
// places highest-scored hits at the beginning and end, and lower-scored hits in the middle.
// Example for [0, 1, 2, 3, 4]: [0, 2, 4, 3, 1].
std::vector<SearchHit> reorder_lost_in_middle(const std::vector<SearchHit>& hits);
