#include "embedding_client.h"

#include "http_json.h"
#include "vector_index.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <utility>

struct EmbeddingClient::Impl {
    Impl(const std::string& base_url, int read_timeout_seconds) : client(base_url) {
        client.set_connection_timeout(5, 0);
        client.set_read_timeout(read_timeout_seconds, 0);
        client.set_write_timeout(60, 0);
    }

    httplib::Client client;
    std::unordered_map<std::string, int> token_cache;
};

EmbeddingClient::EmbeddingClient(const std::string& base_url, int read_timeout_seconds)
    : impl_(std::make_unique<Impl>(base_url, read_timeout_seconds)) {}

EmbeddingClient::~EmbeddingClient() = default;
EmbeddingClient::EmbeddingClient(EmbeddingClient&&) noexcept = default;
EmbeddingClient& EmbeddingClient::operator=(EmbeddingClient&&) noexcept = default;

std::vector<std::vector<float>> EmbeddingClient::embed(const std::vector<std::string>& inputs) {
    if (inputs.empty()) {
        return {};
    }

    nlohmann::json request;
    request["input"] = inputs;
    const nlohmann::json response = http_json::post(impl_->client, "/v1/embeddings", request);
    if (!response.contains("data") || !response["data"].is_array()) {
        throw std::runtime_error("embedding response has no data array");
    }

    const auto& data = response["data"];
    if (data.size() != inputs.size()) {
        throw std::runtime_error("embedding response count does not match input count");
    }

    std::vector<std::vector<float>> result(inputs.size());
    std::vector<bool> filled(inputs.size(), false);
    std::size_t dimension = 0;

    for (std::size_t position = 0; position < data.size(); ++position) {
        const auto& item = data[position];
        std::size_t index = position;
        if (item.contains("index")) {
            index = item.at("index").get<std::size_t>();
        }
        if (index >= result.size() || filled[index]) {
            throw std::runtime_error("embedding response has a bad index");
        }
        if (!item.contains("embedding") || !item.at("embedding").is_array()) {
            throw std::runtime_error("embedding response item has no embedding array");
        }
        std::vector<float> vector = item.at("embedding").get<std::vector<float>>();
        if (vector.empty()) {
            throw std::runtime_error("embedding response returned an empty vector");
        }
        if (dimension == 0) {
            dimension = vector.size();
        } else if (vector.size() != dimension) {
            throw std::runtime_error("embedding response has inconsistent dimensions");
        }
        l2_normalize(vector);
        result[index] = std::move(vector);
        filled[index] = true;
    }
    for (bool present : filled) {
        if (!present) {
            throw std::runtime_error("embedding response is missing an input");
        }
    }
    return result;
}

int EmbeddingClient::count_tokens(const std::string& text) {
    const auto cached = impl_->token_cache.find(text);
    if (cached != impl_->token_cache.end()) {
        return cached->second;
    }

    nlohmann::json request;
    request["content"] = text;
    request["add_special"] = false;
    const nlohmann::json response = http_json::post(impl_->client, "/tokenize", request);
    if (!response.contains("tokens") || !response["tokens"].is_array()) {
        throw std::runtime_error("tokenize response has no tokens array");
    }
    const int count = static_cast<int>(response["tokens"].size());
    impl_->token_cache.emplace(text, count);
    return count;
}
