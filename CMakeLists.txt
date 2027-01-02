cmake_minimum_required(VERSION 3.20)
project(mini_rag VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

# Vendored dependencies copied from llama.cpp's vendor/ tree (see third_party/README.md).
add_library(mini_rag_third_party STATIC
    third_party/httplib/httplib.cpp
    third_party/hash/hash.cpp
    third_party/hash/sha256/sha256.c
)
target_include_directories(mini_rag_third_party PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/httplib
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/hash
)
target_link_libraries(mini_rag_third_party PUBLIC Threads::Threads)
if(NOT MSVC)
    target_compile_options(mini_rag_third_party PRIVATE -w)
endif()

add_library(mini_rag_core STATIC
    src/chunker.cpp
    src/embedding_client.cpp
    src/chat_client.cpp
    src/vector_index.cpp
    src/bm25_index.cpp
    src/hybrid.cpp
    src/hnsw_index.cpp
    src/prompt.cpp
)
target_include_directories(mini_rag_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(mini_rag_core SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/hnswlib)
target_link_libraries(mini_rag_core PUBLIC mini_rag_third_party)
if(NOT MSVC)
    target_compile_options(mini_rag_core PRIVATE -Wall -Wextra)
endif()

add_executable(mini-rag src/main.cpp)
target_link_libraries(mini-rag PRIVATE mini_rag_core)
if(NOT MSVC)
    target_compile_options(mini-rag PRIVATE -Wall -Wextra)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_chunker tests/test_chunker.cpp)
    target_link_libraries(test_chunker PRIVATE mini_rag_core)
    add_test(NAME chunker COMMAND test_chunker)

    add_executable(test_retrieval tests/test_retrieval.cpp)
    target_link_libraries(test_retrieval PRIVATE mini_rag_core)
    add_test(NAME retrieval COMMAND test_retrieval)
endif()
