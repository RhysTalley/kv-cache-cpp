cmake_minimum_required(VERSION 3.25)
project(kvcache VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(KVCACHE_BUILD_TESTS "Build unit tests" ON)
option(KVCACHE_BUILD_BENCH "Build benchmark tools" ON)
option(KVCACHE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

# ---- Library (header-only for now) -----------------------------------------
add_library(kvcache INTERFACE)
add_library(kvcache::kvcache ALIAS kvcache)
target_include_directories(kvcache INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(kvcache INTERFACE cxx_std_23)

# Warning flags shared by every target we own.
add_library(kvcache_warnings INTERFACE)
target_compile_options(kvcache_warnings INTERFACE
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
  $<$<BOOL:${KVCACHE_WARNINGS_AS_ERRORS}>:-Werror>)

if(KVCACHE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(KVCACHE_BUILD_BENCH)
  add_subdirectory(bench)
endif()
