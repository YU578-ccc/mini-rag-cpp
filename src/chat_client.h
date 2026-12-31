#pragma once

#include <memory>
#include <string>

struct ChatResult {
    std::string content;
    std::string finish_reason;
    int prompt_tokens = 0;
    int completion_tokens = 0;
};

class ChatClient {
public:
    explicit ChatClient(const std::string& base_url, int read_timeout_seconds = 300);
    ~ChatClient();

    ChatClient(ChatClient&&) noexcept;
    ChatClient& operator=(ChatClient&&) noexcept;
    ChatClient(const ChatClient&) = delete;
    ChatClient& operator=(const ChatClient&) = delete;

    // One user message = the complete RAG prompt. temperature=0 by default.
    ChatResult chat(const std::string& prompt, int max_tokens, double temperature = 0.0);

    // Calls /tokenize (add_special=false). Cached by text for one process.
    int count_tokens(const std::string& text);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
