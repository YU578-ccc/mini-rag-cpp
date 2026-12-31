#pragma once

#include <cstddef>
#include <string>
#include <vector>

struct SearchHit {
    std::size_t index = 0;
    double score = 0.0;
};

// In-place L2 normalization. Throws on an empty/zero/non-finite vector.
void l2_normalize(std::vector<float>& vector);

double dot_product(const float* a, const float* b, std::size_t dim);

// Both query and stored vectors are expected to be L2-normalized.
// Ties are broken by the smaller index for deterministic output.
std::vector<SearchHit> top_k_cosine(const std::vector<float>& query,
                                    const std::vector<float>& vectors,
                                    std::size_t dim,
                                    std::size_t k);

void write_f32(const std::string& path, const std::vector<float>& data);
std::vector<float> read_f32(const std::string& path);
