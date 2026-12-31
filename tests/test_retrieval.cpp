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

}  // namespace

int main() {
    test_l2_normalize();
    test_top_k_order_and_determinism();
    std::cout << "test_retrieval: all tests passed\n";
    return 0;
}
