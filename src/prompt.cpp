#include "prompt.h"

#include <sstream>
#include <stdexcept>
#include <utility>

namespace {

std::string join_heading_path(const std::vector<std::string>& path) {
    std::string result;
    for (const auto& part : path) {
        if (!result.empty()) {
            result += " > ";
        }
        result += part;
    }
    return result;
}

std::string build_prompt(const std::string& question,
                         const std::vector<Chunk>& chunks,
                         const std::vector<SearchHit>& hits,
                         std::size_t count) {
    std::ostringstream out;
    out << "请只根据【资料】回答【问题】。如果资料中有相关信息，请用中文给出简洁答案，不要回答“资料不足”。\n"
        << "每条事实后用 [1] 这样的编号标注来源；答案正文中必须出现编号，例如在句末写 [1]，不能省略。\n"
        << "只有当资料完全无关时，才回答“资料不足，无法回答”。\n\n"
        << "【资料】\n";
    if (count == 0) {
        out << "（没有可用资料）\n";
    }
    for (std::size_t i = 0; i < count; ++i) {
        const SearchHit& hit = hits[i];
        if (hit.index >= chunks.size()) {
            throw std::out_of_range("prompt: hit index is outside the chunk list");
        }
        const Chunk& chunk = chunks[hit.index];
        out << "[" << (i + 1) << "] (" << format_source(chunk) << ")\n"
            << chunk.text << "\n\n";
    }
    out << "【问题】\n" << question << "\n";
    return out.str();
}

}  // namespace

std::string format_source(const Chunk& chunk) {
    std::ostringstream out;
    out << "来源: " << chunk.source;
    const std::string heading = join_heading_path(chunk.heading_path);
    out << " | 标题: " << (heading.empty() ? "（无标题）" : heading);
    out << " | 行: " << chunk.line_start << "-" << chunk.line_end;
    return out.str();
}

PromptBuildResult build_rag_prompt(const std::string& question,
                                   const std::vector<Chunk>& chunks,
                                   const std::vector<SearchHit>& hits,
                                   int max_prompt_tokens,
                                   const std::function<int(const std::string&)>& count_tokens) {
    if (max_prompt_tokens <= 0) {
        throw std::invalid_argument("max_prompt_tokens must be > 0");
    }
    if (!count_tokens) {
        throw std::invalid_argument("build_rag_prompt: token counter is empty");
    }
    if (question.empty()) {
        throw std::invalid_argument("build_rag_prompt: question is empty");
    }
    for (const SearchHit& hit : hits) {
        if (hit.index >= chunks.size()) {
            throw std::out_of_range("build_rag_prompt: hit index is outside the chunk list");
        }
    }

    for (std::size_t count = hits.size();; --count) {
        std::string prompt = build_prompt(question, chunks, hits, count);
        const int tokens = count_tokens(prompt);
        if (tokens < 0) {
            throw std::runtime_error("build_rag_prompt: token counter returned a negative value");
        }
        if (tokens <= max_prompt_tokens) {
            PromptBuildResult result;
            result.prompt = std::move(prompt);
            result.used_hits.assign(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(count));
            result.prompt_tokens = tokens;
            return result;
        }
        if (count == 0) {
            throw std::runtime_error("even the prompt without sources exceeds the token budget");
        }
    }
}
