#include "chunker.h"

#include "hash/hash.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace {

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

std::string trim_copy(std::string_view s) {
    std::size_t begin = 0;
    while (begin < s.size() && is_ascii_space(s[begin])) {
        ++begin;
    }
    std::size_t end = s.size();
    while (end > begin && is_ascii_space(s[end - 1])) {
        --end;
    }
    return std::string(s.substr(begin, end - begin));
}

bool is_blank(const std::string& s) {
    for (unsigned char c : s) {
        if (!std::isspace(c)) {
            return false;
        }
    }
    return true;
}

std::vector<std::string> split_lines(const std::string& content) {
    std::vector<std::string> lines;
    std::size_t start = 0;
    while (start < content.size()) {
        const std::size_t newline = content.find('\n', start);
        std::string line = content.substr(start, newline == std::string::npos ? std::string::npos : newline - start);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(std::move(line));
        if (newline == std::string::npos) {
            break;
        }
        start = newline + 1;
    }
    return lines;
}

struct Heading {
    int level = 0;
    std::string text;
};

Heading parse_atx_heading(const std::string& line) {
    std::size_t i = 0;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) {
        ++i;
    }
    const std::size_t hashes_begin = i;
    while (i < line.size() && line[i] == '#') {
        ++i;
    }
    const int level = static_cast<int>(i - hashes_begin);
    if (level < 1 || level > 6) {
        return {};
    }
    if (i < line.size() && line[i] != ' ' && line[i] != '\t') {
        return {};
    }

    std::string text = trim_copy(std::string_view(line).substr(i));
    // Optional closing sequence: a run of '#' preceded by whitespace.
    std::size_t end = text.size();
    while (end > 0 && text[end - 1] == '#') {
        --end;
    }
    if (end < text.size() && (end == 0 || text[end - 1] == ' ' || text[end - 1] == '\t')) {
        text = trim_copy(std::string_view(text).substr(0, end));
    }
    return {level, text};
}

struct FencePrefix {
    char ch = 0;
    std::size_t count = 0;
    std::size_t rest_begin = 0;
};

FencePrefix get_fence_prefix(const std::string& line) {
    std::size_t i = 0;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) {
        ++i;
    }
    if (i >= line.size() || (line[i] != '`' && line[i] != '~')) {
        return {};
    }
    const char ch = line[i];
    std::size_t j = i;
    while (j < line.size() && line[j] == ch) {
        ++j;
    }
    if (j - i < 3) {
        return {};
    }
    return {ch, j - i, j};
}

bool is_closing_fence(const std::string& line, const FencePrefix& opening) {
    const FencePrefix candidate = get_fence_prefix(line);
    if (candidate.ch != opening.ch || candidate.count < opening.count) {
        return false;
    }
    for (std::size_t i = candidate.rest_begin; i < line.size(); ++i) {
        if (!is_ascii_space(line[i])) {
            return false;
        }
    }
    return true;
}

struct LineInfo {
    int heading_level = 0;
    std::string heading_text;
    bool protected_line = false;  // fence line or inside a fenced code block
};

struct Section {
    std::size_t begin = 0;  // 0-based line index, inclusive
    std::size_t end = 0;    // 0-based line index, exclusive
    std::vector<std::string> heading_path;
};

struct Unit {
    std::string text;
    int line_number = 0;  // 1-based line number in the source file
};

// Units from the same source line are concatenated directly (the line was split
// only because it exceeded the token budget); different source lines keep "\n".
std::string join_units(const std::vector<Unit>& units, std::size_t begin, std::size_t end) {
    std::string text;
    for (std::size_t i = begin; i <= end; ++i) {
        if (i != begin && units[i].line_number != units[i - 1].line_number) {
            text.push_back('\n');
        }
        text += units[i].text;
    }
    return text;
}

// Split one overlong source line into consecutive substrings. Concatenating the
// returned pieces restores the original line exactly. The target is chosen so
// that the normal sliding-window/overlap logic can combine the pieces again.
std::vector<std::string> split_long_line(const std::string& line,
                                         int limit,
                                         const TokenCounter& count_tokens) {
    std::vector<std::string> pieces;
    std::size_t pos = 0;
    while (pos < line.size()) {
        if (count_tokens(line.substr(pos)) <= limit) {
            pieces.push_back(line.substr(pos));
            break;
        }

        std::size_t low = pos + 1;
        std::size_t high = line.size();
        std::size_t best = pos;
        while (low <= high) {
            const std::size_t mid = low + (high - low) / 2;
            // Align probe endpoint to a UTF-8 code-point boundary before sending to JSON /tokenize.
            std::size_t probe = mid;
            while (probe > pos && probe < line.size() &&
                   (static_cast<unsigned char>(line[probe]) & 0xC0) == 0x80) {
                --probe;
            }
            if (probe <= pos || count_tokens(line.substr(pos, probe - pos)) <= limit) {
                best = std::max(best, probe);
                low = mid + 1;
            } else {
                if (mid == 0) {
                    break;
                }
                high = mid - 1;
            }
        }
        if (best <= pos) {
            // A single code point should never exceed a sane limit, but make
            // progress even if a pathological tokenizer disagrees.
            best = pos + 1;
        }
        if (best < line.size()) {
            // Do not cut in the middle of a UTF-8 sequence.
            while (best > pos && (static_cast<unsigned char>(line[best]) & 0xC0) == 0x80) {
                --best;
            }
            if (best <= pos) {
                best = pos + 1;
                while (best < line.size() && (static_cast<unsigned char>(line[best]) & 0xC0) == 0x80) {
                    ++best;
                }
            }
            // Prefer a nearby whitespace boundary (include the whitespace).
            std::size_t cut = best;
            const std::size_t search_begin = best > pos + 200 ? best - 200 : pos;
            for (std::size_t k = best; k > search_begin; --k) {
                if (std::isspace(static_cast<unsigned char>(line[k - 1]))) {
                    cut = k;
                    break;
                }
            }
            if (cut > pos) {
                best = cut;
            }
        }
        pieces.push_back(line.substr(pos, best - pos));
        pos = best;
    }
    return pieces;
}

std::string path_to_string(const std::vector<std::string>& path) {
    std::string out;
    for (const auto& part : path) {
        if (!out.empty()) {
            out += " > ";
        }
        out += part;
    }
    return out;
}

bool section_has_body(const std::vector<std::string>& lines,
                      const std::vector<LineInfo>& info,
                      const Section& section) {
    for (std::size_t i = section.begin; i < section.end; ++i) {
        if (i == section.begin && info[i].heading_level > 0) {
            continue;
        }
        if (!is_blank(lines[i])) {
            return true;
        }
    }
    return false;
}

}  // namespace

std::vector<Chunk> chunk_markdown(const std::string& source,
                                  const std::string& content,
                                  const ChunkerOptions& options,
                                  const TokenCounter& count_tokens) {
    if (!count_tokens) {
        throw std::invalid_argument("chunk_markdown: token counter is empty");
    }
    if (options.chunk_size <= 0) {
        throw std::invalid_argument("chunk_markdown: chunk_size must be > 0");
    }
    if (options.overlap < 0 || options.overlap >= options.chunk_size) {
        throw std::invalid_argument("chunk_markdown: overlap must be in [0, chunk_size)");
    }

    const std::vector<std::string> lines = split_lines(content);
    if (lines.empty()) {
        return {};
    }

    // Mark headings and fenced code blocks.
    std::vector<LineInfo> info(lines.size());
    bool in_fence = false;
    FencePrefix opening;
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (in_fence) {
            info[i].protected_line = true;
            if (is_closing_fence(lines[i], opening)) {
                in_fence = false;
            }
            continue;
        }
        const FencePrefix fence = get_fence_prefix(lines[i]);
        if (fence.count >= 3) {
            in_fence = true;
            opening = fence;
            info[i].protected_line = true;
            continue;
        }
        const Heading heading = parse_atx_heading(lines[i]);
        if (heading.level > 0) {
            info[i].heading_level = heading.level;
            info[i].heading_text = heading.text;
        }
    }

    // Turn the document into heading sections. A heading line belongs to the
    // section it opens, so heading text is part of the embedded chunk text.
    std::vector<Section> sections;
    std::vector<std::pair<int, std::string>> stack;
    std::size_t section_start = 0;
    auto current_path = [&stack]() {
        std::vector<std::string> path;
        path.reserve(stack.size());
        for (const auto& entry : stack) {
            path.push_back(entry.second);
        }
        return path;
    };
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (info[i].heading_level == 0) {
            continue;
        }
        if (i > section_start) {
            sections.push_back({section_start, i, current_path()});
        }
        while (!stack.empty() && stack.back().first >= info[i].heading_level) {
            stack.pop_back();
        }
        stack.push_back({info[i].heading_level, info[i].heading_text});
        section_start = i;
    }
    if (section_start < lines.size()) {
        sections.push_back({section_start, lines.size(), current_path()});
    }

    std::unordered_map<std::string, int> token_cache;
    auto cached_count = [&token_cache, &count_tokens](const std::string& text) -> int {
        const auto it = token_cache.find(text);
        if (it != token_cache.end()) {
            return it->second;
        }
        const int count = count_tokens(text);
        if (count < 0) {
            throw std::runtime_error("chunk_markdown: token counter returned a negative value");
        }
        token_cache.emplace(text, count);
        return count;
    };

    std::vector<Chunk> chunks;
    for (const Section& section : sections) {
        if (section.begin >= section.end || !section_has_body(lines, info, section)) {
            continue;
        }

        // Split the section into units. A normal source line is one unit. An
        // overlong line is split into smaller pieces so that every embedding
        // input stays within the model context.
        std::vector<Unit> units;
        for (std::size_t i = section.begin; i < section.end; ++i) {
            const std::string& line = lines[i];
            if (!is_blank(line) && cached_count(line) > options.chunk_size) {
                const int piece_limit = options.overlap > 0 ? options.overlap : options.chunk_size;
                for (std::string& piece : split_long_line(line, piece_limit, cached_count)) {
                    units.push_back({std::move(piece), static_cast<int>(i) + 1});
                }
            } else {
                units.push_back({line, static_cast<int>(i) + 1});
            }
        }

        std::size_t pos = 0;
        while (pos < units.size()) {
            while (pos < units.size() && is_blank(units[pos].text)) {
                ++pos;
            }
            if (pos >= units.size()) {
                break;
            }

            const std::size_t start = pos;
            std::size_t end = start;
            std::string text = units[start].text;
            int token_count = cached_count(text);

            while (end + 1 < units.size()) {
                std::string candidate = join_units(units, start, end + 1);
                const int candidate_count = cached_count(candidate);
                if (candidate_count > options.chunk_size) {
                    break;
                }
                text = std::move(candidate);
                token_count = candidate_count;
                ++end;
            }

            // Do not end a chunk on trailing empty lines.
            std::size_t trimmed_end = end;
            while (trimmed_end > start && is_blank(units[trimmed_end].text)) {
                --trimmed_end;
            }
            if (trimmed_end != end) {
                text = join_units(units, start, trimmed_end);
                token_count = cached_count(text);
                end = trimmed_end;
            }

            if (!is_blank(text)) {
                Chunk chunk;
                chunk.source = source;
                chunk.heading_path = section.heading_path;
                chunk.line_start = units[start].line_number;
                chunk.line_end = units[end].line_number;
                chunk.text = text;
                chunk.token_count = token_count;
                chunk.content_sha256 = hash_sha256_hex(text.data(), text.size());

                std::string id_seed = source;
                id_seed.push_back('\x1e');
                id_seed += path_to_string(section.heading_path);
                id_seed.push_back('\x1e');
                id_seed += std::to_string(chunk.line_start);
                id_seed.push_back('\x1e');
                id_seed += std::to_string(chunk.line_end);
                id_seed.push_back('\x1e');
                id_seed += text;
                chunk.chunk_id = hash_sha256_hex(id_seed.data(), id_seed.size()).substr(0, 16);
                chunks.push_back(std::move(chunk));
            }

            if (end + 1 >= units.size()) {
                break;
            }
            bool has_more_content = false;
            for (std::size_t i = end + 1; i < units.size(); ++i) {
                if (!is_blank(units[i].text)) {
                    has_more_content = true;
                    break;
                }
            }
            if (!has_more_content) {
                break;
            }

            std::size_t next = end + 1;
            if (options.overlap > 0) {
                // Pick the smallest suffix of the current chunk that stays
                // within the overlap token budget.
                std::size_t candidate = end + 1;
                for (std::size_t back = end + 1; back > start; --back) {
                    const std::size_t idx = back - 1;
                    std::string suffix_candidate = join_units(units, idx, end);
                    if (cached_count(suffix_candidate) > options.overlap) {
                        break;
                    }
                    candidate = idx;
                }
                if (candidate > start && candidate <= end) {
                    next = candidate;
                } else if (candidate <= start) {
                    // The whole chunk fits in the overlap budget. Repeating it
                    // wholesale would not make progress, so do not overlap.
                    next = end + 1;
                }
            }
            if (next <= start) {
                next = start + 1;
            }
            pos = next;
        }
    }
    return chunks;
}
