#include "chat_client.h"

#include "http_json.h"

#include <cstddef>
#include <stdexcept>
#include <unordered_map>

struct ChatClient::Impl {
    Impl(const std::string& base_url, int read_timeout_seconds) : client(base_url) {
        client.set_connection_timeout(5, 0);
        client.set_read_timeout(read_timeout_seconds, 0);
        client.set_write_timeout(60, 0);
    }

    httplib::Client client;
    std::unordered_map<std::string, int> token_cache;
};

ChatClient::ChatClient(const std::string& base_url, int read_timeout_seconds)
    : impl_(std::make_unique<Impl>(base_url, read_timeout_seconds)) {}

ChatClient::~ChatClient() = default;
ChatClient::ChatClient(ChatClient&&) noexcept = default;
ChatClient& ChatClient::operator=(ChatClient&&) noexcept = default;

ChatResult ChatClient::chat(const std::string& prompt, int max_tokens, double temperature) {
    if (max_tokens <= 0) {
        throw std::invalid_argument("max_tokens must be > 0");
    }

    nlohmann::json request;
    request["messages"] = nlohmann::json::array({{{"role", "user"}, {"content", prompt}}});
    request["max_tokens"] = max_tokens;
    request["temperature"] = temperature;
    request["stream"] = false;

    const nlohmann::json response = http_json::post(impl_->client, "/v1/chat/completions", request);
    if (!response.contains("choices") || !response["choices"].is_array() || response["choices"].empty()) {
        throw std::runtime_error("chat response has no choices");
    }
    const auto& choice = response["choices"][0];
    if (!choice.contains("message") || !choice["message"].contains("content") ||
        !choice["message"]["content"].is_string()) {
        throw std::runtime_error("chat response has no message content");
    }

    ChatResult result;
    result.content = choice["message"]["content"].get<std::string>();
    if (choice.contains("finish_reason") && choice["finish_reason"].is_string()) {
        result.finish_reason = choice["finish_reason"].get<std::string>();
    }
    if (response.contains("usage") && response["usage"].is_object()) {
        const auto& usage = response["usage"];
        if (usage.contains("prompt_tokens") && usage["prompt_tokens"].is_number_integer()) {
            result.prompt_tokens = usage["prompt_tokens"].get<int>();
        }
        if (usage.contains("completion_tokens") && usage["completion_tokens"].is_number_integer()) {
            result.completion_tokens = usage["completion_tokens"].get<int>();
        }
    }
    return result;
}

int ChatClient::count_tokens(const std::string& text) {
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
