// Unit and integration tests for scheduler<Cache, Policy> and scheduling_policy (Part B).
// Exercises both contiguous_kv_cache and paged_kv_cache, verifies policy behavior, continuous vs.
// static batching, error handling, RAII cleanup, and bit-identical golden outputs across
// preemption and recomputation.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include "bench/synthetic_model.hpp"
#include "kvcache/contiguous_kv_cache.hpp"
#include "kvcache/paged_kv_cache.hpp"
#include "kvcache/scheduler.hpp"
#include "tests/cache_factories.hpp"

using namespace kvcache;

namespace {

constexpr cache_config kSmallShape{
    .tokens_per_block = 0,
    .num_blocks = 0,
    .num_layers = 2,
    .num_kv_heads = 2,
    .head_dim = 4,
};

/// Populate KV cache for a single step_plan using trivial deterministic float vectors, returning
/// one step_result per planned item.
template <kv_cache Cache>
std::vector<step_result> execute_dummy_step(Cache& cache, const step_plan& plan,
                                            token next_tok = 42) {
    const std::size_t dim = cache.config().kv_dim();
    const std::size_t num_layers = cache.config().num_layers;
    const std::vector<float> k(dim, 1.0f);
    const std::vector<float> v(dim, 2.0f);

    std::vector<step_result> results;
    results.reserve(plan.prefill_items.size() + plan.decode_items.size());

    for (const auto& item : plan.prefill_items) {
        for (std::size_t i = 0; i < item.tokens.size(); ++i) {
            for (std::size_t l = 0; l < num_layers; ++l) {
                auto r = cache.append(item.seq, l, k, v);
                REQUIRE(r.has_value());
            }
        }
        results.push_back(step_result{.req_id = item.req_id, .next_token = next_tok});
    }

    for (const auto& item : plan.decode_items) {
        for (std::size_t l = 0; l < num_layers; ++l) {
            auto r = cache.append(item.seq, l, k, v);
            REQUIRE(r.has_value());
        }
        results.push_back(step_result{.req_id = item.req_id, .next_token = next_tok});
    }

    return results;
}

std::vector<token> make_prompt(std::size_t len, token start = 1) {
    std::vector<token> p;
    p.reserve(len);
    for (std::size_t i = 0; i < len; ++i) {
        p.push_back(start + static_cast<token>(i));
    }
    return p;
}

/// Custom policy demonstrating compile-time extensibility via the scheduling_policy concept.
struct user_priority_policy {
    [[nodiscard]] constexpr auto priority(const request& req) const noexcept {
        return std::tuple{req.params.user_priority, req.arrival_step, req.id.value};
    }

    [[nodiscard]] request_id pick_victim(std::span<const request* const> running) const noexcept {
        const auto it = std::ranges::max_element(
            running, {}, [this](const request* req) noexcept { return priority(*req); });
        return (*it)->id;
    }
};

static_assert(scheduling_policy<user_priority_policy>);

/// Stateful, non-default-constructible policy to verify scheduler accepts stateful policies.
struct weighted_policy {
    std::size_t prompt_weight;

    explicit weighted_policy(std::size_t w) : prompt_weight(w) {}

    [[nodiscard]] constexpr auto priority(const request& req) const noexcept {
        const std::size_t score =
            prompt_weight * req.prompt.size() + req.params.max_new_tokens;
        return std::tuple{score, req.id.value};
    }

    [[nodiscard]] request_id pick_victim(std::span<const request* const> running) const noexcept {
        const auto it = std::ranges::max_element(
            running, {}, [this](const request* req) noexcept { return priority(*req); });
        return (*it)->id;
    }
};

static_assert(scheduling_policy<weighted_policy>);

}  // namespace

TEMPLATE_LIST_TEST_CASE("scheduler: basic lifecycle drains cleanly with zero block leaks",
                        "[scheduler]", kvcache::test::all_cache_types) {
    auto cache = kvcache::test::cache_factory<TestType>::make(kSmallShape, /*max_sequences=*/4,
                                                              /*max_tokens=*/32);
    scheduler_config cfg{.max_batch = 4, .max_tokens_per_step = 128, .max_seq_len = 32};
    scheduler<TestType, fcfs_policy> sched(cache, cfg);

    auto r1 = sched.submit(make_prompt(4), {.max_new_tokens = 3});
    auto r2 = sched.submit(make_prompt(6), {.max_new_tokens = 5});
    auto r3 = sched.submit(make_prompt(2), {.max_new_tokens = 1});
    REQUIRE(r1.has_value());
    REQUIRE(r2.has_value());
    REQUIRE(r3.has_value());
    REQUIRE_FALSE(sched.idle());

    while (!sched.idle()) {
        const auto plan = sched.plan_step();
        const auto results = execute_dummy_step(cache, plan, /*next_tok=*/99);
        const auto committed = sched.commit_step(results);
        REQUIRE(committed.has_value());
    }

    for (const auto& [id, expected_gen] :
         std::vector<std::pair<request_id, std::size_t>>{{*r1, 3}, {*r2, 5}, {*r3, 1}}) {
        const request& req = sched.get(id);
        REQUIRE(req.state == request_state::finished);
        REQUIRE_FALSE(req.seq.has_value());
        REQUIRE(req.generated.size() == expected_gen);
        REQUIRE(req.finish_step.has_value());
    }

    REQUIRE(sched.stats().tokens_generated == 9);
    REQUIRE(sched.stats().preemptions == 0);
    REQUIRE(cache.available_blocks() == cache.total_blocks());
}

TEST_CASE("scheduler: config validation and submit/commit error handling", "[scheduler]") {
    auto cache = kvcache::test::cache_factory<paged_kv_cache<float>>::make(kSmallShape, 2, 16);

    REQUIRE_THROWS_AS((scheduler<paged_kv_cache<float>>(
                          cache, scheduler_config{.max_batch = 0})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((scheduler<paged_kv_cache<float>>(
                          cache, scheduler_config{.max_tokens_per_step = 0})),
                      std::invalid_argument);
    REQUIRE_THROWS_AS((scheduler<paged_kv_cache<float>>(
                          cache, scheduler_config{.max_seq_len = 0})),
                      std::invalid_argument);

    scheduler_config cfg{.max_batch = 2, .max_tokens_per_step = 64, .max_seq_len = 12};
    scheduler<paged_kv_cache<float>> sched(cache, cfg);

    // Empty prompt rejected.
    const std::vector<token> empty;
    auto e1 = sched.submit(empty);
    REQUIRE_FALSE(e1.has_value());
    REQUIRE(e1.error() == scheduler_error::empty_prompt);

    // Prompt longer than max_seq_len rejected.
    auto e2 = sched.submit(make_prompt(13));
    REQUIRE_FALSE(e2.has_value());
    REQUIRE(e2.error() == scheduler_error::exceeds_max_seq_len);

    // Prompt larger than total cache capacity rejected.
    auto tiny_cfg = kSmallShape;
    tiny_cfg.tokens_per_block = 4;
    tiny_cfg.num_blocks = 2;  // holds at most 8 tokens
    paged_kv_cache<float> tiny_cache(tiny_cfg);
    scheduler<paged_kv_cache<float>> tiny_sched(
        tiny_cache, scheduler_config{.max_batch = 2, .max_tokens_per_step = 64, .max_seq_len = 32});
    auto e3 = tiny_sched.submit(make_prompt(9));
    REQUIRE_FALSE(e3.has_value());
    REQUIRE(e3.error() == scheduler_error::exceeds_cache_capacity);
    REQUIRE(tiny_sched.stats().rejections == 1);
    REQUIRE(sched.stats().rejections == 2);

    // commit_step() all-or-nothing validation.
    auto r1 = sched.submit(make_prompt(3), {.max_new_tokens = 2});
    auto r2 = sched.submit(make_prompt(3), {.max_new_tokens = 2});
    REQUIRE(r1.has_value());
    REQUIRE(r2.has_value());

    // Waiting (non-running) request cannot be committed.
    auto c_not_running = sched.commit_step(std::vector<step_result>{{*r1, 7}});
    REQUIRE_FALSE(c_not_running.has_value());
    REQUIRE(c_not_running.error() == scheduler_error::request_not_running);

    const auto plan = sched.plan_step();
    REQUIRE(plan.prefill_items.size() == 2);
    (void)execute_dummy_step(cache, plan);

    // Unknown request fails without mutating r1.
    auto c_unknown =
        sched.commit_step(std::vector<step_result>{{*r1, 7}, {request_id{999}, 8}});
    REQUIRE_FALSE(c_unknown.has_value());
    REQUIRE(c_unknown.error() == scheduler_error::unknown_request);
    REQUIRE(sched.get(*r1).generated.empty());

    // Duplicate result fails without mutating r1.
    auto c_dup = sched.commit_step(std::vector<step_result>{{*r1, 7}, {*r1, 8}});
    REQUIRE_FALSE(c_dup.has_value());
    REQUIRE(c_dup.error() == scheduler_error::duplicate_result);
    REQUIRE(sched.get(*r1).generated.empty());

    // Clean commit succeeds.
    auto c_ok = sched.commit_step(std::vector<step_result>{{*r1, 7}, {*r2, 8}});
    REQUIRE(c_ok.has_value());
    REQUIRE(sched.get(*r1).generated == std::vector<token>{7});
    REQUIRE(sched.get(*r2).generated == std::vector<token>{8});
}

TEMPLATE_LIST_TEST_CASE("scheduler: EOS token and max_seq_len stop generation early",
                        "[scheduler]", kvcache::test::all_cache_types) {
    auto cache = kvcache::test::cache_factory<TestType>::make(kSmallShape, 4, 16);
    scheduler_config cfg{.max_batch = 4, .max_tokens_per_step = 64, .max_seq_len = 8};
    scheduler<TestType> sched(cache, cfg);

    // Request 1 stops on EOS token 777 after 2 generated tokens.
    auto r_eos = sched.submit(make_prompt(3), {.max_new_tokens = 10, .eos_token = 777});
    // Request 2 has prompt=5 and max_seq_len=8, so it must stop after 3 tokens (total=8).
    auto r_len = sched.submit(make_prompt(5), {.max_new_tokens = 10});
    REQUIRE(r_eos.has_value());
    REQUIRE(r_len.has_value());

    std::size_t step = 0;
    while (!sched.idle()) {
        const auto plan = sched.plan_step();
        const token emitted = (step == 1) ? 777 : 10;
        const auto results = execute_dummy_step(cache, plan, emitted);
        REQUIRE(sched.commit_step(results).has_value());
        ++step;
    }

    REQUIRE(sched.get(*r_eos).generated.size() == 2);
    REQUIRE(sched.get(*r_eos).generated.back() == 777);
    REQUIRE(sched.get(*r_len).total_tokens() == 8);
    REQUIRE(sched.get(*r_len).generated.size() == 3);
    REQUIRE(cache.available_blocks() == cache.total_blocks());
}

TEMPLATE_LIST_TEST_CASE("scheduler: continuous batching finishes in fewer steps than static",
                        "[scheduler]", kvcache::test::all_cache_types) {
    auto run_mode = [](batching_mode mode) {
        auto cache = kvcache::test::cache_factory<TestType>::make(kSmallShape, 4, 32);
        scheduler_config cfg{
            .max_batch = 2,
            .max_tokens_per_step = 128,
            .max_seq_len = 32,
            .mode = mode,
        };
        scheduler<TestType, fcfs_policy> sched(cache, cfg);

        // One long request paired with three short requests under max_batch=2.
        REQUIRE(sched.submit(make_prompt(3), {.max_new_tokens = 12}).has_value());
        REQUIRE(sched.submit(make_prompt(3), {.max_new_tokens = 2}).has_value());
        REQUIRE(sched.submit(make_prompt(3), {.max_new_tokens = 2}).has_value());
        REQUIRE(sched.submit(make_prompt(3), {.max_new_tokens = 2}).has_value());

        while (!sched.idle()) {
            const auto plan = sched.plan_step();
            if (mode == batching_mode::static_batch) {
                // Static batching must never mix prefills with already-running decodes.
                REQUIRE((plan.prefill_items.empty() || plan.decode_items.empty()));
            }
            const auto results = execute_dummy_step(cache, plan);
            REQUIRE(sched.commit_step(results).has_value());
        }
        REQUIRE(cache.available_blocks() == cache.total_blocks());
        return sched.stats().steps;
    };

    const std::size_t continuous_steps = run_mode(batching_mode::continuous);
    const std::size_t static_steps = run_mode(batching_mode::static_batch);
    // Continuous: 12 steps total (the 3 short requests cycle through slot 2 in 2+2+2=6 steps).
    // Static: 12 steps for batch 1 + 2 steps for batch 2 = 14 steps.
    REQUIRE(continuous_steps == 12);
    REQUIRE(static_steps == 14);
    REQUIRE(continuous_steps < static_steps);
}

TEMPLATE_LIST_TEST_CASE("scheduler: fcfs_policy vs shortest_first_policy admission order",
                        "[scheduler]", kvcache::test::all_cache_types) {
    auto run_policy = []<scheduling_policy Policy>(Policy) {
        auto cache = kvcache::test::cache_factory<TestType>::make(kSmallShape, 4, 32);
        scheduler_config cfg{.max_batch = 1, .max_tokens_per_step = 128, .max_seq_len = 32};
        scheduler<TestType, Policy> sched(cache, cfg);

        auto r_long = sched.submit(make_prompt(8), {.max_new_tokens = 8}).value();
        auto r_short = sched.submit(make_prompt(2), {.max_new_tokens = 2}).value();

        const auto plan = sched.plan_step();
        REQUIRE(plan.prefill_items.size() == 1);
        return std::pair{plan.prefill_items.front().req_id, std::pair{r_long, r_short}};
    };

    const auto [fcfs_first, fcfs_ids] = run_policy(fcfs_policy{});
    REQUIRE(fcfs_first == fcfs_ids.first);  // long arrived first

    const auto [sjf_first, sjf_ids] = run_policy(shortest_first_policy{});
    REQUIRE(sjf_first == sjf_ids.second);  // short has smaller expected total length
}

TEST_CASE("scheduler: preemption and recomputation match unpreempted golden checksums bit-for-bit",
          "[scheduler]") {
    const kvbench::model_shape mshape{
        .n_layers = 2, .n_heads = 4, .n_kv_heads = 2, .head_dim = 8};

    struct req_input {
        std::size_t prompt_len;
        std::size_t max_new;
    };
    const std::vector<req_input> inputs{
        {.prompt_len = 3, .max_new = 6},  // grows to 9 tokens (3 blocks of 4)
        {.prompt_len = 3, .max_new = 7},  // grows to 10 tokens (3 blocks of 4)
        {.prompt_len = 3, .max_new = 5},  // grows to 8 tokens (2 blocks of 4)
        {.prompt_len = 3, .max_new = 6},  // grows to 9 tokens (3 blocks of 4)
    };

    auto run_with_budget = [&]<scheduling_policy Policy>(std::size_t num_blocks, Policy) {
        auto cfg = mshape.cache_shape(num_blocks);
        cfg.tokens_per_block = 4;
        paged_kv_cache<float> cache(cfg);
        kvbench::synthetic_model model(mshape, /*max_ctx=*/32);

        scheduler_config scfg{
            .max_batch = 4,
            .max_tokens_per_step = 128,
            .max_seq_len = 32,
            .watermark_blocks = 0,
            .mode = batching_mode::continuous,
        };
        scheduler<paged_kv_cache<float>, Policy> sched(cache, scfg);

        std::vector<request_id> ids;
        std::unordered_map<request_id, std::uint64_t> tags;
        // Store per-position checksums so recomputation overwrites the exact same positions;
        // the final sum over all positions must be bit-identical regardless of preemption.
        std::unordered_map<request_id, std::vector<float>> per_pos_checksums;

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            auto id = sched.submit(make_prompt(inputs[i].prompt_len, static_cast<token>(i * 100)),
                                   {.max_new_tokens = inputs[i].max_new});
            REQUIRE(id.has_value());
            ids.push_back(*id);
            tags[*id] = static_cast<std::uint64_t>(i);
            per_pos_checksums[*id].resize(inputs[i].prompt_len + inputs[i].max_new - 1, 0.0f);
        }

        while (!sched.idle()) {
            const auto plan = sched.plan_step();
            std::vector<step_result> results;
            results.reserve(plan.prefill_items.size() + plan.decode_items.size());

            for (const auto& item : plan.prefill_items) {
                const std::uint64_t tag = tags.at(item.req_id);
                for (std::size_t j = 0; j < item.tokens.size(); ++j) {
                    const std::size_t pos = item.start_pos + j;
                    auto c = model.forward(cache, item.seq, tag, pos);
                    REQUIRE(c.has_value());
                    per_pos_checksums.at(item.req_id)[pos] = *c;
                }
                const token next_tok = static_cast<token>(item.start_pos + item.tokens.size());
                results.push_back({.req_id = item.req_id, .next_token = next_tok});
            }

            for (const auto& item : plan.decode_items) {
                const std::uint64_t tag = tags.at(item.req_id);
                auto c = model.forward(cache, item.seq, tag, item.pos);
                REQUIRE(c.has_value());
                per_pos_checksums.at(item.req_id)[item.pos] = *c;
                const token next_tok = static_cast<token>(item.pos + 1);
                results.push_back({.req_id = item.req_id, .next_token = next_tok});
            }

            REQUIRE(sched.commit_step(results).has_value());
        }

        REQUIRE(cache.available_blocks() == cache.total_blocks());

        std::vector<double> checksums;
        checksums.reserve(ids.size());
        for (const request_id id : ids) {
            REQUIRE(sched.get(id).state == request_state::finished);
            double sum = 0.0;
            for (float v : per_pos_checksums.at(id)) {
                sum += static_cast<double>(v);
            }
            checksums.push_back(sum);
        }
        return std::pair{checksums, sched.stats()};
    };

    // Baseline: plenty of memory (0 preemptions).
    const auto [golden, golden_stats] = run_with_budget(32, fcfs_policy{});
    REQUIRE(golden_stats.preemptions == 0);

    // Tight memory: only 5 blocks total (20 tokens), forcing multiple preemptions & recomputes.
    const auto [fcfs_tight, fcfs_stats] = run_with_budget(5, fcfs_policy{});
    REQUIRE(fcfs_stats.preemptions > 0);
    for (std::size_t i = 0; i < golden.size(); ++i) {
        REQUIRE(fcfs_tight[i] == golden[i]);  // bit-identical
    }

    const auto [sjf_tight, sjf_stats] = run_with_budget(5, shortest_first_policy{});
    REQUIRE(sjf_stats.preemptions > 0);
    for (std::size_t i = 0; i < golden.size(); ++i) {
        REQUIRE(sjf_tight[i] == golden[i]);  // bit-identical
    }
}

TEST_CASE("scheduler: custom stateless and stateful policies plug in cleanly", "[scheduler]") {
    auto cache = kvcache::test::cache_factory<paged_kv_cache<float>>::make(kSmallShape, 4, 32);
    scheduler_config cfg{.max_batch = 1, .max_tokens_per_step = 64, .max_seq_len = 32};

    {
        scheduler<paged_kv_cache<float>, user_priority_policy> sched(cache, cfg);
        auto low = sched.submit(make_prompt(3), {.max_new_tokens = 2, .user_priority = 10}).value();
        auto high = sched.submit(make_prompt(3), {.max_new_tokens = 2, .user_priority = 1}).value();
        const auto plan = sched.plan_step();
        REQUIRE(plan.prefill_items.size() == 1);
        REQUIRE(plan.prefill_items.front().req_id == high);
        REQUIRE(sched.get(low).state == request_state::waiting);
    }
    // RAII destructor released `high` when `sched` left scope.
    REQUIRE(cache.available_blocks() == cache.total_blocks());

    {
        scheduler<paged_kv_cache<float>, weighted_policy> sched(cache, cfg, weighted_policy{10});
        auto heavy_prompt = sched.submit(make_prompt(6), {.max_new_tokens = 1}).value();
        auto light_prompt = sched.submit(make_prompt(2), {.max_new_tokens = 10}).value();
        // With prompt_weight=10: heavy = 61, light = 30 -> light_prompt runs first.
        const auto plan = sched.plan_step();
        REQUIRE(plan.prefill_items.size() == 1);
        REQUIRE(plan.prefill_items.front().req_id == light_prompt);
        REQUIRE(sched.get(heavy_prompt).state == request_state::waiting);
    }
    REQUIRE(cache.available_blocks() == cache.total_blocks());
}

TEST_CASE("scheduler: RAII destructor releases live sequences on early exit", "[scheduler]") {
    auto cache = kvcache::test::cache_factory<paged_kv_cache<float>>::make(kSmallShape, 4, 32);
    REQUIRE(cache.available_blocks() == cache.total_blocks());

    {
        scheduler<paged_kv_cache<float>> sched(
            cache, scheduler_config{.max_batch = 4, .max_tokens_per_step = 64, .max_seq_len = 32});
        REQUIRE(sched.submit(make_prompt(6), {.max_new_tokens = 5}).has_value());
        REQUIRE(sched.submit(make_prompt(6), {.max_new_tokens = 5}).has_value());
        const auto plan = sched.plan_step();
        (void)execute_dummy_step(cache, plan);
        REQUIRE(cache.available_blocks() < cache.total_blocks());
    }

    // Destructor must have destroyed all live sequences in `cache`.
    REQUIRE(cache.available_blocks() == cache.total_blocks());
}
