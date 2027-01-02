#include "bm25_index.h"
#include "chat_client.h"
#include "chunker.h"
#include "embedding_client.h"
#include "hash/hash.h"
#include "hnsw_index.h"
#include "http_json.h"
#include "hybrid.h"
#include "prompt.h"
#include "vector_index.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr const char* kDefaultEmbedUrl = "http://127.0.0.1:8081";
constexpr const char* kDefaultChatUrl = "http://127.0.0.1:8080";
constexpr const char* kIndexFormat = "mini-rag-index-v1";

void print_usage() {
    std::cout <<
        "Usage:\n"
        "  mini-rag index --corpus data/corpus --out data/index --chunks data/chunks.jsonl\n"
        "                 [--embed-url http://127.0.0.1:8081]\n"
        "                 [--chunk-size 400] [--overlap 80] [--batch-size 8]\n"
        "  mini-rag search \"question\" [--top-k 5] [--index data/index]\n"
        "                 [--chunks data/chunks.jsonl] [--embed-url http://127.0.0.1:8081]\n"
        "  mini-rag ask \"question\" [--top-k 5] [--index data/index]\n"
        "              [--chunks data/chunks.jsonl] [--embed-url http://127.0.0.1:8081]\n"
        "              [--chat-url http://127.0.0.1:8080] [--max-tokens 512]\n"
        "              [--prompt-budget 3000] [--log-dir artifacts/p1/ask-logs]\n"
        "  mini-rag serve [--port 8090] [--index data/index] [--chunks data/chunks.jsonl]\n"
        "                 [--embed-url http://127.0.0.1:8081] [--chat-url http://127.0.0.1:8080]\n"
        "                 [--web-dir web]\n"
        "  mini-rag --help\n\n"
        "The index command skips the metadata file SOURCE.md and indexes top-level\n"
        "*.md files in the corpus directory. Run from the project root so the\n"
        "default relative paths resolve as expected.\n";
}

std::string read_text_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot read file: " + path.string());
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

void write_text_file(const fs::path& path, const std::string& text) {
    if (!path.parent_path().empty()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot write file: " + path.string());
    }
    output.write(text.data(), static_cast<std::streamsize>(text.size()));
    if (!output) {
        throw std::runtime_error("write failed: " + path.string());
    }
}

std::string utc_now() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    gmtime_r(&now, &tm);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buffer;
}

std::string timestamp_for_filename() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t now_time = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_r(&now_time, &tm);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y%m%d-%H%M%S", &tm);
    const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::ostringstream out;
    out << buffer << '-' << std::setw(3) << std::setfill('0') << millis;
    return out.str();
}

int parse_int_arg(const std::string& value, const std::string& name) {
    std::size_t consumed = 0;
    try {
        const int result = std::stoi(value, &consumed);
        if (consumed != value.size()) {
            throw std::invalid_argument("trailing characters");
        }
        return result;
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid integer for " + name + ": " + value);
    }
}

const std::string& take_value(const std::vector<std::string>& args, std::size_t& i,
                              const std::string& flag) {
    if (i + 1 >= args.size()) {
        throw std::invalid_argument("missing value for " + flag);
    }
    return args[++i];
}

std::string join_question(const std::vector<std::string>& positional) {
    std::string question;
    for (const auto& part : positional) {
        if (!question.empty()) {
            question.push_back(' ');
        }
        question += part;
    }
    return question;
}

json chunk_to_json(const Chunk& chunk) {
    json value;
    value["chunk_id"] = chunk.chunk_id;
    value["source"] = chunk.source;
    value["heading_path"] = chunk.heading_path;
    value["line_start"] = chunk.line_start;
    value["line_end"] = chunk.line_end;
    value["text"] = chunk.text;
    value["token_count"] = chunk.token_count;
    value["content_sha256"] = chunk.content_sha256;
    return value;
}

Chunk chunk_from_json(const json& value) {
    Chunk chunk;
    chunk.chunk_id = value.at("chunk_id").get<std::string>();
    chunk.source = value.at("source").get<std::string>();
    chunk.heading_path = value.at("heading_path").get<std::vector<std::string>>();
    chunk.line_start = value.at("line_start").get<int>();
    chunk.line_end = value.at("line_end").get<int>();
    chunk.text = value.at("text").get<std::string>();
    chunk.token_count = value.at("token_count").get<int>();
    chunk.content_sha256 = value.at("content_sha256").get<std::string>();
    return chunk;
}

std::string dump_json_for_file(const json& value) {
    return value.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

void write_chunks(const fs::path& path, const std::vector<Chunk>& chunks) {
    if (!path.parent_path().empty()) {
        fs::create_directories(path.parent_path());
    }
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot write chunks file: " + path.string());
    }
    for (const Chunk& chunk : chunks) {
        output << dump_json_for_file(chunk_to_json(chunk)) << '\n';
    }
    if (!output) {
        throw std::runtime_error("chunks write failed: " + path.string());
    }
}

std::vector<Chunk> load_chunks(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot read chunks file: " + path.string());
    }
    std::vector<Chunk> chunks;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) {
            continue;
        }
        try {
            chunks.push_back(chunk_from_json(json::parse(line)));
        } catch (const std::exception& error) {
            throw std::runtime_error("bad chunk JSON at line " + std::to_string(line_number) + ": " + error.what());
        }
    }
    return chunks;
}

std::string sha256_file(const fs::path& path) {
    const std::string data = read_text_file(path);
    return hash_sha256_hex(data.data(), data.size());
}

std::string ascii_snippet(const std::string& text, std::size_t max_bytes = 220) {
    std::string normalized;
    normalized.reserve(std::min(text.size(), max_bytes + 16));
    for (unsigned char c : text) {
        if (std::isspace(c)) {
            if (!normalized.empty() && normalized.back() != ' ') {
                normalized.push_back(' ');
            }
        } else {
            normalized.push_back(static_cast<char>(c));
        }
    }
    if (!normalized.empty() && normalized.back() == ' ') {
        normalized.pop_back();
    }
    if (normalized.size() > max_bytes) {
        std::size_t end = max_bytes;
        while (end > 0 && (static_cast<unsigned char>(normalized[end]) & 0xC0) == 0x80) {
            --end;
        }
        normalized.resize(end);
        normalized += "...";
    }
    return normalized;
}

struct LoadedIndex {
    json meta;
    std::vector<Chunk> chunks;
    std::vector<float> vectors;
    std::size_t dim = 0;
};

LoadedIndex load_index(const fs::path& index_dir, const fs::path& chunks_path) {
    const json meta = json::parse(read_text_file(index_dir / "meta.json"));
    if (meta.value("format", "") != kIndexFormat) {
        throw std::runtime_error("unsupported index format in " + (index_dir / "meta.json").string());
    }
    if (!meta.contains("dim") || !meta.contains("chunk_count")) {
        throw std::runtime_error("index meta is missing dim or chunk_count");
    }
    const int dim = meta.at("dim").get<int>();
    const int chunk_count = meta.at("chunk_count").get<int>();
    if (dim <= 0 || chunk_count <= 0) {
        throw std::runtime_error("invalid index meta: dim and chunk_count must be > 0");
    }

    std::vector<Chunk> chunks = load_chunks(chunks_path);
    if (static_cast<int>(chunks.size()) != chunk_count) {
        throw std::runtime_error("chunks file count does not match index meta");
    }
    if (meta.contains("chunks_sha256") && meta.at("chunks_sha256").get<std::string>() != sha256_file(chunks_path)) {
        throw std::runtime_error("chunks file does not match the index (chunks_sha256 mismatch)");
    }

    const std::string vectors_file = meta.value("vectors_file", "vectors.f32");
    std::vector<float> vectors = read_f32((index_dir / vectors_file).string());
    if (vectors.size() != static_cast<std::size_t>(chunk_count) * static_cast<std::size_t>(dim)) {
        throw std::runtime_error("vectors file size does not match index meta");
    }

    LoadedIndex loaded;
    loaded.meta = meta;
    loaded.chunks = std::move(chunks);
    loaded.vectors = std::move(vectors);
    loaded.dim = static_cast<std::size_t>(dim);
    return loaded;
}

struct RetrievalOptions {
    std::string index_dir = "data/index";
    std::string chunks_path = "data/chunks.jsonl";
    std::string embed_url = kDefaultEmbedUrl;
    int top_k = 5;
};

int cmd_index(const std::vector<std::string>& args) {
    std::string corpus = "data/corpus";
    std::string out_dir = "data/index";
    std::string chunks_path = "data/chunks.jsonl";
    std::string embed_url = kDefaultEmbedUrl;
    int chunk_size = 400;
    int overlap = 80;
    int batch_size = 8;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--corpus") {
            corpus = take_value(args, i, arg);
        } else if (arg == "--out") {
            out_dir = take_value(args, i, arg);
        } else if (arg == "--chunks") {
            chunks_path = take_value(args, i, arg);
        } else if (arg == "--embed-url") {
            embed_url = take_value(args, i, arg);
        } else if (arg == "--chunk-size") {
            chunk_size = parse_int_arg(take_value(args, i, arg), arg);
        } else if (arg == "--overlap") {
            overlap = parse_int_arg(take_value(args, i, arg), arg);
        } else if (arg == "--batch-size") {
            batch_size = parse_int_arg(take_value(args, i, arg), arg);
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else {
            throw std::invalid_argument("index: unknown argument " + arg);
        }
    }
    if (chunk_size <= 0 || overlap < 0 || overlap >= chunk_size) {
        throw std::invalid_argument("index: require chunk-size > 0 and 0 <= overlap < chunk-size");
    }
    if (batch_size <= 0) {
        throw std::invalid_argument("index: batch-size must be > 0");
    }

    std::vector<fs::path> files;
    for (const auto& entry : fs::directory_iterator(corpus)) {
        if (!entry.is_regular_file()) {
            continue;
        }
        const fs::path path = entry.path();
        if (path.extension() != ".md" || path.filename() == "SOURCE.md") {
            continue;
        }
        files.push_back(path);
    }
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().string() < b.filename().string();
    });
    if (files.empty()) {
        throw std::runtime_error("index: no .md files found under " + corpus);
    }

    std::cerr << "index: corpus files = " << files.size() << "\n";
    EmbeddingClient embedding(embed_url);
    const TokenCounter token_counter = [&embedding](const std::string& text) {
        return embedding.count_tokens(text);
    };
    ChunkerOptions chunker_options;
    chunker_options.chunk_size = chunk_size;
    chunker_options.overlap = overlap;

    std::vector<Chunk> chunks;
    for (std::size_t file_index = 0; file_index < files.size(); ++file_index) {
        const fs::path& path = files[file_index];
        const std::string content = read_text_file(path);
        const std::string source = path.filename().string();
        const auto file_chunks = chunk_markdown(source, content, chunker_options, token_counter);
        chunks.insert(chunks.end(), file_chunks.begin(), file_chunks.end());
        std::cerr << "  chunked [" << (file_index + 1) << "/" << files.size() << "] " << source
                  << ": " << file_chunks.size() << " chunks\n";
    }
    if (chunks.empty()) {
        throw std::runtime_error("index: chunking produced no chunks");
    }

    std::unordered_set<std::string> seen_ids;
    std::size_t total_tokens = 0;
    int max_tokens = 0;
    for (const Chunk& chunk : chunks) {
        if (!seen_ids.insert(chunk.chunk_id).second) {
            throw std::runtime_error("index: duplicate chunk_id generated: " + chunk.chunk_id);
        }
        total_tokens += static_cast<std::size_t>(std::max(0, chunk.token_count));
        max_tokens = std::max(max_tokens, chunk.token_count);
    }
    std::cerr << "index: total chunks = " << chunks.size() << ", tokens = " << total_tokens
              << ", max chunk tokens = " << max_tokens << "\n";
    if (max_tokens > chunk_size) {
        throw std::runtime_error("index: a chunk exceeds chunk-size; refusing to embed an oversized chunk");
    }

    std::vector<std::vector<float>> vectors;
    vectors.reserve(chunks.size());
    std::size_t dimension = 0;
    for (std::size_t begin = 0; begin < chunks.size(); begin += static_cast<std::size_t>(batch_size)) {
        const std::size_t end = std::min(chunks.size(), begin + static_cast<std::size_t>(batch_size));
        std::vector<std::string> inputs;
        inputs.reserve(end - begin);
        for (std::size_t i = begin; i < end; ++i) {
            inputs.push_back(chunks[i].text);
        }
        auto batch = embedding.embed(inputs);
        if (batch.size() != inputs.size()) {
            throw std::runtime_error("index: embedding batch count mismatch");
        }
        for (auto& vector : batch) {
            if (dimension == 0) {
                dimension = vector.size();
            } else if (vector.size() != dimension) {
                throw std::runtime_error("index: inconsistent embedding dimensions");
            }
            vectors.push_back(std::move(vector));
        }
        std::cerr << "  embedded [" << end << "/" << chunks.size() << "]\n";
    }
    if (vectors.size() != chunks.size()) {
        throw std::runtime_error("index: vector count does not match chunk count");
    }

    fs::create_directories(out_dir);
    if (!fs::path(chunks_path).parent_path().empty()) {
        fs::create_directories(fs::path(chunks_path).parent_path());
    }

    std::vector<float> flat;
    flat.reserve(vectors.size() * dimension);
    for (const auto& vector : vectors) {
        flat.insert(flat.end(), vector.begin(), vector.end());
    }
    write_f32((fs::path(out_dir) / "vectors.f32").string(), flat);
    write_chunks(chunks_path, chunks);

    json meta;
    meta["format"] = kIndexFormat;
    meta["created_at"] = utc_now();
    meta["chunk_count"] = chunks.size();
    meta["dim"] = dimension;
    meta["chunk_size"] = chunk_size;
    meta["overlap"] = overlap;
    meta["batch_size"] = batch_size;
    meta["embed_url"] = embed_url;
    meta["embedding_input"] = "chunk.text";
    meta["normalized"] = true;
    meta["vectors_file"] = "vectors.f32";
    meta["chunks_sha256"] = sha256_file(chunks_path);
    meta["corpus_file_count"] = files.size();
    meta["total_chunk_tokens"] = total_tokens;
    meta["max_chunk_tokens"] = max_tokens;
    meta["source_commit"] = "a7309679fed956cbe27856a5e013835b8c658db5";
    write_text_file(fs::path(out_dir) / "meta.json", meta.dump(2) + "\n");

    std::cerr << "index: wrote " << (fs::path(out_dir) / "vectors.f32").string() << ", "
              << (fs::path(out_dir) / "meta.json").string() << ", and " << chunks_path << "\n";
    std::cerr << "index: dim = " << dimension << ", chunk_count = " << chunks.size() << "\n";
    return 0;
}

struct RetrievalResult {
    std::vector<SearchHit> hits;
    double elapsed_ms = 0.0;
    double index_search_ms = 0.0;
};

RetrievalResult execute_retrieval(const std::string& mode,
                                  const std::string& question,
                                  std::size_t top_k,
                                  const LoadedIndex& index,
                                  const BM25Index& bm25,
                                  const HnswIndex& hnsw,
                                  const std::string& embed_url,
                                  std::size_t ef_search = 50,
                                  double rrf_k = 60.0,
                                  std::size_t rrf_candidates = 20) {
    if (mode != "dense" && mode != "bm25" && mode != "hybrid" && mode != "hnsw") {
        throw std::invalid_argument("retrieval: unsupported mode '" + mode +
                                    "' (expected dense, bm25, hybrid, or hnsw)");
    }

    const auto t0 = std::chrono::steady_clock::now();
    RetrievalResult out;

    if (mode == "bm25") {
        const auto s0 = std::chrono::steady_clock::now();
        out.hits = bm25.search(question, top_k);
        const auto s1 = std::chrono::steady_clock::now();
        out.index_search_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        out.elapsed_ms = std::chrono::duration<double, std::milli>(s1 - t0).count();
        return out;
    }

    EmbeddingClient embedding(embed_url);
    const auto query_vectors = embedding.embed({question});
    if (query_vectors.size() != 1 || query_vectors[0].size() != index.dim) {
        throw std::runtime_error("retrieval: query embedding dimension mismatch");
    }

    const auto s0 = std::chrono::steady_clock::now();
    if (mode == "dense") {
        out.hits = top_k_cosine(query_vectors[0], index.vectors, index.dim, top_k);
    } else if (mode == "hnsw") {
        out.hits = hnsw.search(query_vectors[0], top_k, ef_search);
    } else if (mode == "hybrid") {
        const std::size_t cand_k = std::max(rrf_candidates, top_k);
        const auto dense_hits = top_k_cosine(query_vectors[0], index.vectors, index.dim, cand_k);
        const auto bm25_hits = bm25.search(question, cand_k);
        out.hits = rrf_fuse({dense_hits, bm25_hits}, top_k, rrf_k);
    }
    const auto s1 = std::chrono::steady_clock::now();
    out.index_search_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(s1 - t0).count();
    return out;
}

int cmd_search(const std::vector<std::string>& args) {
    RetrievalOptions options;
    std::string mode = "dense";
    int ef_search = 50;
    std::vector<std::string> positional;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--top-k" || arg == "-k") {
            options.top_k = parse_int_arg(take_value(args, i, arg), arg);
        } else if (arg == "--index") {
            options.index_dir = take_value(args, i, arg);
        } else if (arg == "--chunks") {
            options.chunks_path = take_value(args, i, arg);
        } else if (arg == "--embed-url") {
            options.embed_url = take_value(args, i, arg);
        } else if (arg == "--mode") {
            mode = take_value(args, i, arg);
        } else if (arg == "--ef-search") {
            ef_search = parse_int_arg(take_value(args, i, arg), arg);
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg.rfind("--", 0) == 0) {
            throw std::invalid_argument("search: unknown argument " + arg);
        } else {
            positional.push_back(arg);
        }
    }
    if (options.top_k <= 0) {
        throw std::invalid_argument("search: top-k must be > 0");
    }
    if (ef_search <= 0) {
        throw std::invalid_argument("search: ef-search must be > 0");
    }
    const std::string question = join_question(positional);
    if (question.empty()) {
        throw std::invalid_argument("search: missing question");
    }

    const LoadedIndex index = load_index(options.index_dir, options.chunks_path);
    BM25Index bm25;
    if (mode == "bm25" || mode == "hybrid") {
        bm25.build(index.chunks, 1.2, 0.75);
    }
    HnswIndex hnsw;
    if (mode == "hnsw") {
        hnsw.build(index.vectors, index.dim, 16, 200, 42);
    }
    const auto res = execute_retrieval(mode, question, static_cast<std::size_t>(options.top_k),
                                       index, bm25, hnsw, options.embed_url,
                                       static_cast<std::size_t>(ef_search));

    std::cout << "Query (" << mode << "): " << question << "\n";
    for (std::size_t i = 0; i < res.hits.size(); ++i) {
        const Chunk& chunk = index.chunks[res.hits[i].index];
        std::cout << (i + 1) << ". score=" << std::fixed << std::setprecision(6) << res.hits[i].score
                  << "  chunk_id=" << chunk.chunk_id << "\n";
        std::cout << "   " << format_source(chunk) << "\n";
        std::cout << "   " << ascii_snippet(chunk.text) << "\n\n";
    }
    return 0;
}

json hit_to_json(const Chunk& chunk, const SearchHit& hit, std::size_t citation) {
    json value;
    value["citation"] = citation;
    value["score"] = hit.score;
    value["chunk_id"] = chunk.chunk_id;
    value["source"] = chunk.source;
    value["heading_path"] = chunk.heading_path;
    value["line_start"] = chunk.line_start;
    value["line_end"] = chunk.line_end;
    return value;
}

int cmd_ask(const std::vector<std::string>& args) {
    RetrievalOptions options;
    std::string chat_url = kDefaultChatUrl;
    std::string log_dir = "artifacts/p1/ask-logs";
    int max_tokens = 512;
    int prompt_budget = 3000;
    std::vector<std::string> positional;

    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--top-k" || arg == "-k") {
            options.top_k = parse_int_arg(take_value(args, i, arg), arg);
        } else if (arg == "--index") {
            options.index_dir = take_value(args, i, arg);
        } else if (arg == "--chunks") {
            options.chunks_path = take_value(args, i, arg);
        } else if (arg == "--embed-url") {
            options.embed_url = take_value(args, i, arg);
        } else if (arg == "--chat-url") {
            chat_url = take_value(args, i, arg);
        } else if (arg == "--max-tokens") {
            max_tokens = parse_int_arg(take_value(args, i, arg), arg);
        } else if (arg == "--prompt-budget") {
            prompt_budget = parse_int_arg(take_value(args, i, arg), arg);
        } else if (arg == "--log-dir") {
            log_dir = take_value(args, i, arg);
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else if (arg.rfind("--", 0) == 0) {
            throw std::invalid_argument("ask: unknown argument " + arg);
        } else {
            positional.push_back(arg);
        }
    }
    if (options.top_k <= 0 || max_tokens <= 0 || prompt_budget <= 0) {
        throw std::invalid_argument("ask: top-k, max-tokens, prompt-budget must be > 0");
    }
    const std::string question = join_question(positional);
    if (question.empty()) {
        throw std::invalid_argument("ask: missing question");
    }

    const LoadedIndex index = load_index(options.index_dir, options.chunks_path);
    EmbeddingClient embedding(options.embed_url);
    const auto query_vectors = embedding.embed({question});
    if (query_vectors.size() != 1 || query_vectors[0].size() != index.dim) {
        throw std::runtime_error("ask: query embedding dimension mismatch");
    }
    const auto hits = top_k_cosine(query_vectors[0], index.vectors, index.dim,
                                   static_cast<std::size_t>(options.top_k));

    ChatClient chat(chat_url);
    const auto prompt = build_rag_prompt(
        question, index.chunks, hits, prompt_budget,
        [&chat](const std::string& text) { return chat.count_tokens(text); });
    std::cerr << "ask: prompt tokens = " << prompt.prompt_tokens
              << " (budget " << prompt_budget << "), used sources = "
              << prompt.used_hits.size() << " / " << hits.size() << "\n";

    const ChatResult result = chat.chat(prompt.prompt, max_tokens, 0.0);
    std::cout << result.content << "\n\n";
    std::cout << "--- Sources ---\n";
    for (std::size_t i = 0; i < prompt.used_hits.size(); ++i) {
        const SearchHit& hit = prompt.used_hits[i];
        const Chunk& chunk = index.chunks[hit.index];
        std::cout << "[" << (i + 1) << "] chunk=" << chunk.chunk_id << " | "
                  << format_source(chunk) << " | score=" << std::fixed << std::setprecision(4)
                  << hit.score << "\n";
    }

    json log;
    log["created_at"] = utc_now();
    log["question"] = question;
    log["top_k"] = options.top_k;
    log["prompt_tokens"] = prompt.prompt_tokens;
    log["prompt_budget"] = prompt_budget;
    log["max_tokens"] = max_tokens;
    log["embed_url"] = options.embed_url;
    log["chat_url"] = chat_url;
    log["prompt"] = prompt.prompt;
    log["answer"] = result.content;
    log["finish_reason"] = result.finish_reason;
    log["usage"] = {{"prompt_tokens", result.prompt_tokens}, {"completion_tokens", result.completion_tokens}};
    log["used_hits"] = json::array();
    for (std::size_t i = 0; i < prompt.used_hits.size(); ++i) {
        log["used_hits"].push_back(hit_to_json(index.chunks[prompt.used_hits[i].index],
                                               prompt.used_hits[i], i + 1));
    }
    log["all_hits"] = json::array();
    for (const SearchHit& hit : hits) {
        log["all_hits"].push_back(hit_to_json(index.chunks[hit.index], hit, 0));
    }

    fs::create_directories(log_dir);
    const fs::path log_path = fs::path(log_dir) / ("ask-" + timestamp_for_filename() + ".json");
    write_text_file(log_path, log.dump(2) + "\n");
    std::cerr << "ask: log saved to " << log_path.string() << "\n";
    return 0;
}

void respond_json(httplib::Response& response, const nlohmann::json& body, int status = 200) {
    response.status = status;
    response.set_header("Cache-Control", "no-store");
    response.set_content(body.dump(), "application/json; charset=utf-8");
}

std::string lower_copy(std::string value) {
    for (char& character : value) {
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    }
    return value;
}

std::string service_health(const std::string& base_url) {
    try {
        httplib::Client client(base_url);
        client.set_connection_timeout(1, 0);
        client.set_read_timeout(2, 0);
        const auto response = client.Get("/health");
        if (!response || response->status != 200) {
            return "down";
        }
        const auto body = nlohmann::json::parse(response->body);
        return body.value("status", "unknown");
    } catch (...) {
        return "down";
    }
}

std::string heading_path_text(const Chunk& chunk) {
    std::string value;
    for (const auto& part : chunk.heading_path) {
        if (!value.empty()) {
            value += " > ";
        }
        value += part;
    }
    return value;
}

std::vector<nlohmann::json> source_stats_json(const std::vector<Chunk>& chunks) {
    struct Counts {
        int chunk_count = 0;
        long long total_tokens = 0;
    };
    std::map<std::string, Counts> by_source;
    for (const Chunk& chunk : chunks) {
        Counts& counts = by_source[chunk.source];
        ++counts.chunk_count;
        counts.total_tokens += std::max(0, chunk.token_count);
    }
    std::vector<nlohmann::json> result;
    result.reserve(by_source.size());
    for (const auto& entry : by_source) {
        nlohmann::json item;
        item["source"] = entry.first;
        item["chunk_count"] = entry.second.chunk_count;
        item["total_tokens"] = entry.second.total_tokens;
        result.push_back(std::move(item));
    }
    std::sort(result.begin(), result.end(), [](const nlohmann::json& a, const nlohmann::json& b) {
        return a.at("chunk_count").get<int>() > b.at("chunk_count").get<int>();
    });
    return result;
}

int cmd_serve(const std::vector<std::string>& args) {
    RetrievalOptions options;
    std::string chat_url = kDefaultChatUrl;
    std::string web_dir = "web";
    int port = 8090;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--port") {
            port = parse_int_arg(take_value(args, i, arg), arg);
        } else if (arg == "--index") {
            options.index_dir = take_value(args, i, arg);
        } else if (arg == "--chunks") {
            options.chunks_path = take_value(args, i, arg);
        } else if (arg == "--embed-url") {
            options.embed_url = take_value(args, i, arg);
        } else if (arg == "--chat-url") {
            chat_url = take_value(args, i, arg);
        } else if (arg == "--web-dir") {
            web_dir = take_value(args, i, arg);
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else {
            throw std::invalid_argument("serve: unknown argument " + arg);
        }
    }
    if (port <= 0 || port > 65535) {
        throw std::invalid_argument("serve: port must be in 1..65535");
    }

    const fs::path web_path(web_dir);
    const std::string index_html = read_text_file(web_path / "index.html");
    const std::string styles_css = read_text_file(web_path / "styles.css");
    const std::string app_js = read_text_file(web_path / "app.js");

    const LoadedIndex index = load_index(options.index_dir, options.chunks_path);
    const auto bm25_t0 = std::chrono::steady_clock::now();
    BM25Index bm25;
    bm25.build(index.chunks, 1.2, 0.75);
    const auto bm25_t1 = std::chrono::steady_clock::now();
    const double bm25_build_ms = std::chrono::duration<double, std::milli>(bm25_t1 - bm25_t0).count();

    HnswIndex hnsw;
    hnsw.build(index.vectors, index.dim, 16, 200, 42);
    const std::vector<nlohmann::json> sources = source_stats_json(index.chunks);

    long long total_tokens = 0;
    int max_tokens = 0;
    for (const Chunk& chunk : index.chunks) {
        total_tokens += std::max(0, chunk.token_count);
        max_tokens = std::max(max_tokens, chunk.token_count);
    }
    const double average_tokens = index.chunks.empty()
                                      ? 0.0
                                      : static_cast<double>(total_tokens) /
                                            static_cast<double>(index.chunks.size());

    nlohmann::json stats = nlohmann::json::object();
    stats["chunk_count"] = index.chunks.size();
    stats["source_count"] = sources.size();
    stats["dim"] = index.dim;
    stats["total_chunk_tokens"] = total_tokens;
    stats["avg_chunk_tokens"] = average_tokens;
    stats["max_chunk_tokens"] = max_tokens;
    stats["bm25"] = {
        {"k1", bm25.k1()},
        {"b", bm25.b()},
        {"vocab_size", bm25.vocab_size()},
        {"avg_doc_length", bm25.avg_doc_length()},
        {"build_ms", bm25_build_ms},
    };
    stats["hnsw"] = {
        {"M", hnsw.param_m()},
        {"ef_construction", hnsw.param_ef_construction()},
        {"seed", 42},
        {"build_ms", hnsw.build_ms()},
    };

    httplib::Server server;
    const auto guarded = [](std::function<void(const httplib::Request&, httplib::Response&)> handler) {
        return [handler = std::move(handler)](const httplib::Request& request,
                                              httplib::Response& response) {
            try {
                handler(request, response);
            } catch (const std::invalid_argument& error) {
                respond_json(response, nlohmann::json{{"error", error.what()}}, 400);
            } catch (const nlohmann::json::exception& error) {
                respond_json(response, nlohmann::json{{"error", error.what()}}, 400);
            } catch (const std::exception& error) {
                respond_json(response, nlohmann::json{{"error", error.what()}}, 500);
            }
        };
    };

    server.Get("/api/meta", guarded([&](const httplib::Request&, httplib::Response& response) {
        nlohmann::json payload = nlohmann::json::object();
        payload["meta"] = index.meta;
        payload["stats"] = stats;
        payload["sources"] = sources;
        payload["health"] = {
            {"embedding", service_health(options.embed_url)},
            {"chat", service_health(chat_url)},
        };
        payload["urls"] = {
            {"embedding", options.embed_url},
            {"chat", chat_url},
        };
        respond_json(response, payload);
    }));

    server.Get("/api/health", guarded([&](const httplib::Request&, httplib::Response& response) {
        respond_json(response, nlohmann::json{
                                   {"embedding", service_health(options.embed_url)},
                                   {"chat", service_health(chat_url)},
                               });
    }));

    server.Get("/api/chunks", guarded([&](const httplib::Request& request, httplib::Response& response) {
        int limit = 20;
        int offset = 0;
        if (request.has_param("limit")) {
            limit = parse_int_arg(request.get_param_value("limit"), "limit");
        }
        if (request.has_param("offset")) {
            offset = parse_int_arg(request.get_param_value("offset"), "offset");
        }
        if (limit < 1 || limit > 100 || offset < 0) {
            throw std::invalid_argument("chunks: limit must be 1..100 and offset must be >= 0");
        }
        const std::string source_param = request.has_param("source") ? request.get_param_value("source") : "";
        const std::string query_param = request.has_param("q") ? request.get_param_value("q") : "";
        const std::string query_lower = lower_copy(query_param);

        std::vector<std::size_t> matches;
        for (std::size_t i = 0; i < index.chunks.size(); ++i) {
            const Chunk& chunk = index.chunks[i];
            if (!source_param.empty() && chunk.source != source_param) {
                continue;
            }
            if (!query_lower.empty()) {
                std::string haystack = lower_copy(chunk.source + "\n" + heading_path_text(chunk) + "\n" + chunk.text);
                if (haystack.find(query_lower) == std::string::npos) {
                    continue;
                }
            }
            matches.push_back(i);
        }
        const std::size_t begin = std::min(matches.size(), static_cast<std::size_t>(offset));
        const std::size_t end = std::min(matches.size(), begin + static_cast<std::size_t>(limit));
        nlohmann::json chunks = nlohmann::json::array();
        for (std::size_t i = begin; i < end; ++i) {
            chunks.push_back(chunk_to_json(index.chunks[matches[i]]));
        }
        respond_json(response, nlohmann::json{
                                   {"total", matches.size()},
                                   {"offset", offset},
                                   {"limit", limit},
                                   {"chunks", chunks},
                               });
    }));

    server.Post("/api/search", guarded([&](const httplib::Request& request, httplib::Response& response) {
        const nlohmann::json body = nlohmann::json::parse(request.body);
        const std::string question = body.value("question", "");
        if (question.empty()) {
            throw std::invalid_argument("search: question is empty");
        }
        const int top_k = body.value("top_k", 5);
        if (top_k < 1 || top_k > 50) {
            throw std::invalid_argument("search: top_k must be in 1..50");
        }
        const std::string mode = body.value("mode", "dense");
        const int ef_search = body.value("ef_search", 50);
        const double rrf_k = body.value("rrf_k", 60.0);
        const int rrf_candidates = body.value("rrf_candidates", 20);
        if (ef_search < 1 || ef_search > 2000 || rrf_k <= 0.0 || rrf_candidates < 1 || rrf_candidates > 200) {
            throw std::invalid_argument("search: ef_search, rrf_k, or rrf_candidates out of range");
        }

        const auto res = execute_retrieval(
            mode, question, static_cast<std::size_t>(top_k), index, bm25, hnsw, options.embed_url,
            static_cast<std::size_t>(ef_search), rrf_k, static_cast<std::size_t>(rrf_candidates));

        nlohmann::json hits_json = nlohmann::json::array();
        for (std::size_t i = 0; i < res.hits.size(); ++i) {
            nlohmann::json hit = chunk_to_json(index.chunks[res.hits[i].index]);
            hit["rank"] = i + 1;
            hit["score"] = res.hits[i].score;
            hits_json.push_back(std::move(hit));
        }
        nlohmann::json payload = nlohmann::json::object();
        payload["question"] = question;
        payload["mode"] = mode;
        payload["top_k"] = top_k;
        payload["ef_search"] = ef_search;
        payload["dim"] = index.dim;
        payload["elapsed_ms"] = res.elapsed_ms;
        payload["index_search_ms"] = res.index_search_ms;
        payload["hits"] = hits_json;
        respond_json(response, payload);
    }));

    server.Post("/api/ask", guarded([&](const httplib::Request& request, httplib::Response& response) {
        const nlohmann::json body = nlohmann::json::parse(request.body);
        const std::string question = body.value("question", "");
        if (question.empty()) {
            throw std::invalid_argument("ask: question is empty");
        }
        const int top_k = body.value("top_k", 5);
        const int prompt_budget = body.value("prompt_budget", 3000);
        const int max_tokens = body.value("max_tokens", 512);
        const std::string mode = body.value("mode", "dense");
        const int ef_search = body.value("ef_search", 50);
        const double rrf_k = body.value("rrf_k", 60.0);
        const int rrf_candidates = body.value("rrf_candidates", 20);
        const bool dedup = body.value("dedup", true);
        const std::string reorder = body.value("reorder", "none");
        if (top_k < 1 || top_k > 50 || prompt_budget < 100 || prompt_budget > 4096 ||
            max_tokens < 1 || max_tokens > 2048 || ef_search < 1 || ef_search > 2000 ||
            (reorder != "none" && reorder != "lost_in_middle")) {
            throw std::invalid_argument("ask: invalid parameters");
        }

        const auto t0 = std::chrono::steady_clock::now();
        const auto res = execute_retrieval(
            mode, question, static_cast<std::size_t>(top_k), index, bm25, hnsw, options.embed_url,
            static_cast<std::size_t>(ef_search), rrf_k, static_cast<std::size_t>(rrf_candidates));
        std::vector<SearchHit> hits = dedup ? deduplicate_hits(res.hits, index.chunks) : res.hits;
        if (reorder == "lost_in_middle") {
            hits = reorder_lost_in_middle(hits);
        }
        const auto t1 = std::chrono::steady_clock::now();

        ChatClient chat(chat_url);
        const auto prompt = build_rag_prompt(
            question, index.chunks, hits, prompt_budget,
            [&chat](const std::string& text) { return chat.count_tokens(text); });
        const auto t2 = std::chrono::steady_clock::now();
        const ChatResult result = chat.chat(prompt.prompt, max_tokens, 0.0);
        const auto t3 = std::chrono::steady_clock::now();

        nlohmann::json hits_json = nlohmann::json::array();
        for (std::size_t i = 0; i < hits.size(); ++i) {
            nlohmann::json hit = chunk_to_json(index.chunks[hits[i].index]);
            hit["rank"] = i + 1;
            hit["score"] = hits[i].score;
            if (i < prompt.used_hits.size()) {
                hit["citation"] = i + 1;
            }
            hits_json.push_back(std::move(hit));
        }

        nlohmann::json payload = nlohmann::json::object();
        payload["question"] = question;
        payload["top_k"] = top_k;
        payload["dim"] = index.dim;
        payload["prompt_tokens"] = prompt.prompt_tokens;
        payload["prompt_budget"] = prompt_budget;
        payload["max_tokens"] = max_tokens;
        payload["prompt"] = prompt.prompt;
        payload["answer"] = result.content;
        payload["finish_reason"] = result.finish_reason;
        payload["usage"] = {
            {"prompt_tokens", result.prompt_tokens},
            {"completion_tokens", result.completion_tokens},
        };
        payload["hits"] = hits_json;
        payload["used_count"] = prompt.used_hits.size();
        payload["timings"] = {
            {"retrieval_ms", std::chrono::duration<double, std::milli>(t1 - t0).count()},
            {"prompt_ms", std::chrono::duration<double, std::milli>(t2 - t1).count()},
            {"generation_ms", std::chrono::duration<double, std::milli>(t3 - t2).count()},
            {"total_ms", std::chrono::duration<double, std::milli>(t3 - t0).count()},
        };
        respond_json(response, payload);
    }));

    server.Get("/", [&](const httplib::Request&, httplib::Response& response) {
        response.set_content(index_html, "text/html; charset=utf-8");
    });
    server.Get("/styles.css", [&](const httplib::Request&, httplib::Response& response) {
        response.set_content(styles_css, "text/css; charset=utf-8");
    });
    server.Get("/app.js", [&](const httplib::Request&, httplib::Response& response) {
        response.set_content(app_js, "application/javascript; charset=utf-8");
    });
    server.Get("/favicon.ico", [](const httplib::Request&, httplib::Response& response) {
        response.status = 204;
    });

    std::cerr << "serve: index loaded: " << index.chunks.size() << " chunks, dim=" << index.dim << "\n";
    std::cerr << "serve: open http://127.0.0.1:" << port << " in a browser\n";
    if (!server.listen("127.0.0.1", port)) {
        throw std::runtime_error("serve: failed to listen on port " + std::to_string(port));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 1;
        }
        const std::string command = argv[1];
        const std::vector<std::string> args(argv + 2, argv + argc);
        if (command == "--help" || command == "-h") {
            print_usage();
            return 0;
        }
        if (command == "index") {
            return cmd_index(args);
        }
        if (command == "search") {
            return cmd_search(args);
        }
        if (command == "ask") {
            return cmd_ask(args);
        }
        if (command == "serve") {
            return cmd_serve(args);
        }
        throw std::invalid_argument("unknown command: " + command);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        const std::string message = error.what();
        if (message.find("Connection") != std::string::npos) {
            std::cerr << "hint: check that llama-server is running on port 8081 (embedding) "
                         "and 8080 (chat); see SETUP.md.\n";
        }
        return 1;
    }
}
