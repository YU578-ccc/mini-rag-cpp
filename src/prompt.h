#pragma once

#include "chunker.h"
#include "vector_index.h"

#include <functional>
#include <string>
#include <vector>

struct PromptBuildResult {
    std::string prompt;
    std::vector<SearchHit> used_hits;  // in citation order: hits[0] is [1], etc.
    int prompt_tokens = 0;
};

// Build the RAG prompt, keeping the highest-ranked chunks that fit within the
// prompt token budget. The token counter is supplied by the caller so that the
// prompt budget uses the chat model tokenizer, not the embedding tokenizer.
PromptBuildResult build_rag_prompt(const std::string& question,
                                   const std::vector<Chunk>& chunks,
                                   const std::vector<SearchHit>& hits,
                                   int max_prompt_tokens,
                                   const std::function<int(const std::string&)>& count_tokens);

std::string format_source(const Chunk& chunk);
