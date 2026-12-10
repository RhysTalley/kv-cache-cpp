include(FetchContent)
FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG v3.7.1
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(Catch2)

add_executable(kvcache_tests
  kv_cache_conformance.cpp
  contiguous_kv_cache_test.cpp
  attention_test.cpp
  scheduler_test.cpp
  workload_test.cpp)
target_include_directories(kvcache_tests PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(kvcache_tests PRIVATE kvcache kvcache_warnings Catch2::Catch2WithMain)

list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(Catch)
catch_discover_tests(kvcache_tests)
