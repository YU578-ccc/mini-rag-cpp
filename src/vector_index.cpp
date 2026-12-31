#include "vector_index.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

void l2_normalize(std::vector<float>& vector) {
    if (vector.empty()) {
        throw std::invalid_argument("l2_normalize: empty vector");
    }
    double sum_squares = 0.0;
    for (float value : vector) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("l2_normalize: non-finite value");
        }
        sum_squares += static_cast<double>(value) * static_cast<double>(value);
    }
    if (!(sum_squares > 0.0)) {
        throw std::invalid_argument("l2_normalize: zero vector");
    }
    const double scale = 1.0 / std::sqrt(sum_squares);
    for (float& value : vector) {
        value = static_cast<float>(static_cast<double>(value) * scale);
    }
}

double dot_product(const float* a, const float* b, std::size_t dim) {
    double result = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        result += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return result;
}

std::vector<SearchHit> top_k_cosine(const std::vector<float>& query,
                                    const std::vector<float>& vectors,
                                    std::size_t dim,
                                    std::size_t k) {
    if (dim == 0 || vectors.size() % dim != 0) {
        throw std::invalid_argument("top_k_cosine: bad vector dimension/count");
    }
    if (query.size() != dim) {
        throw std::invalid_argument("top_k_cosine: query dimension mismatch");
    }
    const std::size_t count = vectors.size() / dim;
    std::vector<SearchHit> hits;
    hits.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        hits.push_back({i, dot_product(query.data(), vectors.data() + i * dim, dim)});
    }
    std::sort(hits.begin(), hits.end(), [](const SearchHit& a, const SearchHit& b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.index < b.index;
    });
    if (k < hits.size()) {
        hits.resize(k);
    }
    return hits;
}

void write_f32(const std::string& path, const std::vector<float>& data) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        throw std::runtime_error("cannot open for writing: " + path);
    }
    if (!data.empty()) {
        stream.write(reinterpret_cast<const char*>(data.data()),
                     static_cast<std::streamsize>(data.size() * sizeof(float)));
    }
    if (!stream) {
        throw std::runtime_error("write failed: " + path);
    }
}

std::vector<float> read_f32(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("cannot open for reading: " + path);
    }
    const std::streamsize size = stream.tellg();
    if (size < 0 || size % static_cast<std::streamsize>(sizeof(float)) != 0) {
        throw std::runtime_error("invalid f32 file size: " + path);
    }
    stream.seekg(0, std::ios::beg);
    std::vector<float> data(static_cast<std::size_t>(size / sizeof(float)));
    if (!data.empty()) {
        stream.read(reinterpret_cast<char*>(data.data()), size);
    }
    if (!stream) {
        throw std::runtime_error("read failed: " + path);
    }
    return data;
}
