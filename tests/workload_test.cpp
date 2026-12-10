// Tests for the benchmark infrastructure: workload generation, the synthetic model and the
// driver. The key property: a request's output must not depend on how it was batched or which
// cache stored it.

#include <cstddef>
#include <filesystem>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "bench/driver.hpp"
#include "bench/synthetic_model.hpp"
#include "bench/workload.hpp"
#include "kvcache/contiguous_kv_cache.hpp"
#include "kvcache/paged_kv_cache.hpp"

using namespace kvbench;

TEST_CASE("driver: contiguous and paged caches produce identical outputs", "[bench]") {
    const model_shape shape{.n_layers = 2, .n_heads = 4, .n_kv_heads = 2, .head_dim = 8};
    workload_config wc;
    wc.num_requests = 30;
    wc.prompt = length_dist::parse("uniform:1:20");
    wc.output = length_dist::parse("uniform:1:30");
    wc.arrival_rate = 0.7;
    const auto workload = generate(wc);   // every request fits in 64 tokens (≤ 20 + 30)

    auto contig_cfg = shape.cache_shape(30);
    contig_cfg.tokens_per_block = 64;
    kvcache::contiguous_kv_cache<float> contig(contig_cfg);

    constexpr std::size_t kBlock = 16;
    auto paged_cfg = shape.cache_shape(30 * ((64 + kBlock - 1) / kBlock));  // same token capacity
    paged_cfg.tokens_per_block = kBlock;
    kvcache::paged_kv_cache<float> paged(paged_cfg);

    synthetic_model contig_model(shape, 64);
    synthetic_model paged_model(shape, 64);
    const auto a = run_workload(contig, contig_model, workload, {});
    const auto b = run_workload(paged, paged_model, workload, {});

    REQUIRE(a.rejected == 0);
    REQUIRE(b.rejected == 0);
    for (std::size_t i = 0; i < workload.size(); ++i) {
        REQUIRE(a.requests[i].checksum == b.requests[i].checksum);   // bit-identical
    }
    REQUIRE(paged.available_blocks() == paged.total_blocks());   // everything was returned
}

TEST_CASE("workload: generation is deterministic and respects distributions", "[bench]") {
    workload_config wc;
    wc.num_requests = 500;
    wc.prompt = length_dist::parse("uniform:4:9");
    wc.output = length_dist::parse("lognormal:20:0.8:64");
    wc.arrival_rate = 0.5;
    wc.seed = 7;
    const auto a = generate(wc);
    const auto b = generate(wc);
    REQUIRE(a.size() == 500);
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(a[i].prompt_len == b[i].prompt_len);
        REQUIRE(a[i].output_len == b[i].output_len);
        REQUIRE(a[i].prompt_len >= 4);
        REQUIRE(a[i].prompt_len <= 9);
        REQUIRE(a[i].output_len >= 1);
        REQUIRE(a[i].output_len <= 64);
        if (i > 0) {
            REQUIRE(a[i].arrival_step >= a[i - 1].arrival_step);
        }
    }
}

TEST_CASE("workload: CSV round trip", "[bench]") {
    workload_config wc;
    wc.num_requests = 20;
    wc.arrival_rate = 2.0;
    const auto w = generate(wc);
    const auto path = std::filesystem::temp_directory_path() / "kvbench_workload_test.csv";
    write_csv(w, path.string());
    const auto r = read_csv(path.string());
    std::filesystem::remove(path);
    REQUIRE(r.size() == w.size());
    for (std::size_t i = 0; i < w.size(); ++i) {
        REQUIRE(r[i].id == w[i].id);
        REQUIRE(r[i].prompt_len == w[i].prompt_len);
        REQUIRE(r[i].output_len == w[i].output_len);
        REQUIRE(r[i].arrival_step == w[i].arrival_step);
    }
}

TEST_CASE("workload: bad distribution specs throw", "[bench]") {
    REQUIRE_THROWS(length_dist::parse("gaussian:3"));
    REQUIRE_THROWS(length_dist::parse("uniform:3"));
    REQUIRE_THROWS(length_dist::parse("fixed:abc"));
}

TEST_CASE("driver: output is independent of batching and memory budget", "[bench]") {
    const model_shape shape{.n_layers = 2, .n_heads = 4, .n_kv_heads = 2, .head_dim = 8};
    workload_config wc;
    wc.num_requests = 30;
    wc.prompt = length_dist::parse("uniform:1:20");
    wc.output = length_dist::parse("uniform:1:30");
    wc.arrival_rate = 0.7;
    const auto workload = generate(wc);

    auto run = [&](std::size_t slots, std::size_t max_batch) {
        auto cfg = shape.cache_shape(slots);
        cfg.tokens_per_block = 64;
        kvcache::contiguous_kv_cache<float> cache(cfg);
        synthetic_model model(shape, 64);
        return run_workload(cache, model, workload, {.max_batch = max_batch, .record_steps = true});
    };

    const auto wide = run(30, 0);  // everything can run at once
    const auto narrow = run(2, 0);  // memory-limited
    const auto serial = run(30, 1);  // one request at a time

    for (const auto* r : {&wide, &narrow, &serial}) {
        REQUIRE(r->rejected == 0);
        std::size_t expected_tokens = 0;
        for (const auto& w : workload) {
            expected_tokens += w.total_len();
        }
        REQUIRE(r->prefill_tokens + r->decode_tokens == expected_tokens);
    }
    REQUIRE(narrow.peak_running <= 2);
    REQUIRE(serial.peak_running == 1);
    for (std::size_t i = 0; i < workload.size(); ++i) {
        // Bit-identical, not approximately equal.
        REQUIRE(wide.requests[i].checksum == narrow.requests[i].checksum);
        REQUIRE(wide.requests[i].checksum == serial.requests[i].checksum);
    }
}

TEST_CASE("driver: requests longer than the cache allows are rejected, not crashed", "[bench]") {
    const model_shape shape{.n_layers = 1, .n_heads = 1, .n_kv_heads = 1, .head_dim = 4};
    std::vector<request_spec> workload{{0, 10, 10, 0}, {1, 100, 100, 0}, {2, 5, 5, 0}};
    auto cfg = shape.cache_shape(2);
    cfg.tokens_per_block = 32;
    kvcache::contiguous_kv_cache<float> cache(cfg);
    synthetic_model model(shape, 32);
    const auto res = run_workload(cache, model, workload, {});
    REQUIRE(res.rejected == 1);
    REQUIRE(res.requests[1].rejected);
    REQUIRE_FALSE(res.requests[0].rejected);
    REQUIRE(cache.available_blocks() == cache.total_blocks());
}
