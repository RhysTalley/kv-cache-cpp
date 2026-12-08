add_executable(kvbench kvbench.cpp)
target_include_directories(kvbench PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(kvbench PRIVATE kvcache kvcache_warnings)
