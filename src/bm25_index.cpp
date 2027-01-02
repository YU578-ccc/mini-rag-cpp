#include "bm25_index.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace {

bool is_stopword(const std::string& token) {
    static const std::unordered_set<std::string> kStopwords = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "has", "have", "how", "if", "in", "into", "is", "it",
        "its", "of", "on", "or", "that", "the", "their", "them", "there",
        "these", "they", "this", "to", "was", "were", "what", "when", "where",
        "which", "who", "why", "will", "with", "you", "your",
    };
    return kStopwords.find(token) != kStopwords.end();
}

bool is_ident_char(unsigned char c) {
    return std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.';
}

void emit_token(const std::string& raw, std::vector<std::string>& out) {
    // Strip leading/trailing punctuation like '-', '.', '_'
    std::size_t start = 0;
    while (start < raw.size() && (raw[start] == '-' || raw[start] == '.' || raw[start] == '_')) {
        ++start;
    }
    std::size_t end = raw.size();
    while (end > start && (raw[end - 1] == '-' || raw[end - 1] == '.' || raw[end - 1] == '_')) {
        --end;
    }
    if (start >= end) {
        return;
    }
    const std::string cleaned = raw.substr(start, end - start);
    if (!is_stopword(cleaned)) {
        out.push_back(cleaned);
    }

    // If compound identifier contains '-', '_' or '.', also emit sub-parts
    bool has_sep = false;
    for (char ch : cleaned) {
        if (ch == '-' || ch == '_' || ch == '.') {
            has_sep = true;
            break;
        }
    }
    if (!has_sep) {
        return;
    }

    std::size_t pos = 0;
    while (pos < cleaned.size()) {
        while (pos < cleaned.size() && (cleaned[pos] == '-' || cleaned[pos] == '_' || cleaned[pos] == '.')) {
            ++pos;
        }
        const std::size_t sub_start = pos;
        while (pos < cleaned.size() && cleaned[pos] != '-' && cleaned[pos] != '_' && cleaned[pos] != '.') {
            ++pos;
        }
        if (pos > sub_start) {
            const std::string part = cleaned.substr(sub_start, pos - sub_start);
            if (part != cleaned && !is_stopword(part)) {
                out.push_back(part);
            }
        }
    }
}

}  // namespace

std::vector<std::string> tokenize_bm25(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    for (unsigned char ch : text) {
        if (is_ident_char(ch)) {
            current.push_back(static_cast<char>(std::tolower(ch)));
        } else if (!current.empty()) {
            emit_token(current, tokens);
            current.clear();
        }
    }
    if (!current.empty()) {
        emit_token(current, tokens);
    }
    return tokens;
}

void BM25Index::build(const std::vector<Chunk>& chunks, double k1, double b) {
    if (k1 < 0.0) {
        throw std::invalid_argument("BM25Index::build: k1 must be >= 0");
    }
    if (b < 0.0 || b > 1.0) {
        throw std::invalid_argument("BM25Index::build: b must be in [0, 1]");
    }
    k1_ = k1;
    b_ = b;
    postings_.clear();
    doc_lengths_.assign(chunks.size(), 0);

    std::uint64_t total_len = 0;
    for (std::size_t doc_id = 0; doc_id < chunks.size(); ++doc_id) {
        const auto tokens = tokenize_bm25(chunks[doc_id].text);
        doc_lengths_[doc_id] = static_cast<std::uint32_t>(tokens.size());
        total_len += tokens.size();

        std::unordered_map<std::string, std::uint32_t> tf_map;
        tf_map.reserve(tokens.size());
        for (const auto& tok : tokens) {
            ++tf_map[tok];
        }
        for (const auto& entry : tf_map) {
            postings_[entry.first].push_back(BM25Posting{doc_id, entry.second});
        }
    }
    avgdl_ = chunks.empty() ? 0.0 : static_cast<double>(total_len) / static_cast<double>(chunks.size());
}

std::vector<SearchHit> BM25Index::search(const std::string& query, std::size_t k) const {
    if (k == 0 || doc_lengths_.empty() || query.empty()) {
        return {};
    }
    const auto q_tokens = tokenize_bm25(query);
    if (q_tokens.empty()) {
        return {};
    }

    // Deduplicate query terms so repeated tokens in query do not double-count
    std::unordered_set<std::string> unique_terms(q_tokens.begin(), q_tokens.end());

    const double n = static_cast<double>(doc_lengths_.size());
    const double safe_avgdl = avgdl_ > 0.0 ? avgdl_ : 1.0;
    std::vector<double> scores(doc_lengths_.size(), 0.0);

    for (const auto& term : unique_terms) {
        const auto it = postings_.find(term);
        if (it == postings_.end()) {
            continue;
        }
        const auto& plist = it->second;
        const double df = static_cast<double>(plist.size());
        const double idf = std::log((n - df + 0.5) / (df + 0.5) + 1.0);
        for (const auto& posting : plist) {
            const double tf = static_cast<double>(posting.tf);
            const double dl = static_cast<double>(doc_lengths_[posting.doc_id]);
            const double denom = tf + k1_ * (1.0 - b_ + b_ * (dl / safe_avgdl));
            if (denom > 0.0) {
                scores[posting.doc_id] += idf * ((tf * (k1_ + 1.0)) / denom);
            }
        }
    }

    std::vector<SearchHit> hits;
    hits.reserve(doc_lengths_.size());
    for (std::size_t i = 0; i < scores.size(); ++i) {
        if (scores[i] > 0.0) {
            hits.push_back(SearchHit{i, scores[i]});
        }
    }

    const std::size_t result_k = std::min(k, hits.size());
    std::partial_sort(hits.begin(),
                      hits.begin() + static_cast<std::ptrdiff_t>(result_k),
                      hits.end(),
                      [](const SearchHit& a, const SearchHit& b) {
                          if (a.score != b.score) {
                              return a.score > b.score;
                          }
                          return a.index < b.index;
                      });
    hits.resize(result_k);
    return hits;
}
