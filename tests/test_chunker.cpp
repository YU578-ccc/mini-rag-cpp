#include "chunker.h"

#include <cctype>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        fail(message);
    }
}

int word_count(const std::string& text) {
    int count = 0;
    bool in_word = false;
    for (unsigned char c : text) {
        if (std::isspace(c)) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            ++count;
        }
    }
    return count;
}

void test_heading_path_and_line_ranges() {
    const std::string md =
        "# Top\n"
        "\n"
        "alpha beta\n"
        "\n"
        "## Sub\n"
        "\n"
        "gamma delta\n";
    ChunkerOptions options;
    options.chunk_size = 1000;
    options.overlap = 100;
    const auto chunks = chunk_markdown("doc.md", md, options, word_count);
    require(chunks.size() == 2, "expected two heading sections");
    require(chunks[0].heading_path == std::vector<std::string>{"Top"}, "first heading path");
    require(chunks[1].heading_path == std::vector<std::string>{"Top", "Sub"}, "nested heading path");
    require(chunks[0].line_start == 1 && chunks[0].line_end == 3, "first line range after trailing blank trim");
    require(chunks[1].line_start == 5 && chunks[1].line_end == 7, "second line range");
    require(chunks[0].text.find("# Top") != std::string::npos, "heading text is part of chunk text");
    require(chunks[0].chunk_id.size() == 16, "chunk id length");
    require(chunks[0].content_sha256.size() == 64, "content sha256 length");
}

void test_fenced_heading_is_not_a_heading() {
    const std::string md =
        "# A\n"
        "text before\n"
        "```\n"
        "## not a heading\n"
        "```\n"
        "text after\n";
    ChunkerOptions options;
    options.chunk_size = 1000;
    options.overlap = 100;
    const auto chunks = chunk_markdown("doc.md", md, options, word_count);
    require(chunks.size() == 1, "heading inside fence must not create a section");
    require(chunks[0].heading_path == std::vector<std::string>{"A"}, "fence heading path");
    require(chunks[0].text.find("## not a heading") != std::string::npos, "fenced heading stays in text");
}

void test_token_window_and_overlap() {
    const std::string md =
        "one two\n"
        "three four\n"
        "five six\n"
        "seven eight\n"
        "nine ten\n"
        "eleven twelve\n";
    ChunkerOptions options;
    options.chunk_size = 6;
    options.overlap = 2;
    const auto chunks = chunk_markdown("doc.md", md, options, word_count);
    require(chunks.size() == 3, "expected three windows");
    for (const auto& chunk : chunks) {
        require(chunk.token_count <= 6, "chunk exceeds target token count");
    }
    require(chunks[0].token_count == 6, "first window token count");
    require(chunks[1].line_start == chunks[0].line_end, "second window should overlap by one line");
    require(chunks[2].line_start == chunks[1].line_end, "third window should overlap by one line");
    require(chunks[0].line_start == 1 && chunks[0].line_end == 3, "first window line range");
}

void test_empty_and_heading_only() {
    ChunkerOptions options;
    require(chunk_markdown("empty.md", "", options, word_count).empty(), "empty document");
    require(chunk_markdown("heading.md", "# Only heading\n", options, word_count).empty(),
            "heading-only section has no body");
}

void test_overlong_line_is_split() {
    const std::string md = "a a a a a a a a a a\n";
    ChunkerOptions options;
    options.chunk_size = 4;
    options.overlap = 1;
    const auto chunks = chunk_markdown("long.md", md, options, word_count);
    require(chunks.size() > 1, "overlong line should be split into several chunks");
    for (const auto& chunk : chunks) {
        require(chunk.token_count <= 4, "split chunk exceeds target token count");
        require(chunk.line_start == 1 && chunk.line_end == 1, "split chunk points to original line");
    }
}

}  // namespace

int main() {
    test_heading_path_and_line_ranges();
    test_fenced_heading_is_not_a_heading();
    test_token_window_and_overlap();
    test_empty_and_heading_only();
    test_overlong_line_is_split();
    std::cout << "test_chunker: all tests passed\n";
    return 0;
}
