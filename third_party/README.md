# Third-party dependencies

Copied from the pinned llama.cpp checkout at commit
`a7309679fed956cbe27856a5e013835b8c658db5` (2026-12-27), because direct GitHub
access is slow/unreliable on the development machine. Keeping them here makes
`mini-rag` self-contained for building.

| Directory | Source in llama.cpp | License |
|---|---|---|
| `httplib/` | `vendor/cpp-httplib/` | MIT (`LICENSE`) |
| `nlohmann/` | `vendor/nlohmann/json.hpp`, `json_fwd.hpp` | MIT (`LICENSE` from `licenses/LICENSE-jsonhpp`) |
| `hash/` | `vendor/hash/` (SHA-256 public domain; rotate-bits license included) | see per-file LICENSE files |
| `hnswlib/` | `../repos/hnswlib/hnswlib/*.h` (header-only ANN library, vendored in P3) | Apache-2.0 (`hnswlib/LICENSE`) |

Only headers/sources needed for the HTTP client, JSON, and SHA-256 are used by
`mini-rag`; the original license files are kept alongside them.
