// kvbench: replay a synthetic workload through a KV cache and report memory + speed metrics.
//
//   kvbench --cache contiguous --budget-mib 256 --max-seq-len 512 \
//           --requests 200 --prompt uniform:16:128 --output uniform:16:256 \
//           --label baseline --out results/summary.csv
//
// Run with --help for every option. Build with the `release` preset for meaningful timings.

#include <sys/resource.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "bench/driver.hpp"
#include "bench/synthetic_model.hpp"
#include "bench/workload.hpp"
#include "kvcache/contiguous_kv_cache.hpp"
#include "kvcache/paged_kv_cache.hpp"
#include "kvcache/scheduler.hpp"

namespace {

using namespace kvbench;

constexpr const char* kUsage = R"(usage: kvbench [options]

Cache:
  --cache NAME            contiguous | paged                              [contiguous]
  --budget-mib N          K/V memory budget in MiB                        [256]
  --max-seq-len N         max sequence length / contiguous block size     [512]
  --block-size N          paged block size, in tokens (paged only)        [16]

Model shape (defaults match stories15M):
  --layers N [6]  --heads N [6]  --kv-heads N [6]  --head-dim N [48]

Workload:
  --requests N            number of requests                              [200]
  --prompt DIST           prompt length distribution                      [uniform:16:128]
  --output DIST           output length distribution                      [uniform:16:256]
                          DIST = fixed:N | uniform:A:B | lognormal:MEDIAN:SIGMA[:MAX]
  --arrival-rate R        mean arrivals per step, 0 = all at once         [0]
  --seed N                                                                [42]
  --workload-in PATH      replay a workload CSV instead of generating one
  --workload-out PATH     save the generated workload CSV
  --generate-only         stop after writing --workload-out

Scheduler / Driver:
  --driver NAME           scheduler | oracle                              [scheduler]
  --policy NAME           fcfs | sjf (scheduler only)                     [fcfs]
  --mode NAME             continuous | static (scheduler only)            [continuous]
  --max-batch N           cap on running requests, 0 = memory-limited     [0]
  --max-tokens-per-step N cap on tokens per step, 0 = unlimited           [0]
  --watermark N           reserved free blocks during admission           [0]

Output:
  --label TEXT            free-form tag stored in the summary row         []
  --out PATH              append a summary row to this CSV                []
  --steps-out PATH        write a per-step CSV                            []
  --requests-out PATH     write a per-request CSV (with checksums)        []
)";

struct args {
    std::map<std::string, std::string> kv;

    std::string str(const std::string& k, std::string def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    template <class T>
    T num(const std::string& k, T def) const {
        auto it = kv.find(k);
        if (it == kv.end()) {
            return def;
        }
        T v{};
        const auto& s = it->second;
        auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
        if (ec != std::errc{} || p != s.data() + s.size()) {
            throw std::invalid_argument("--" + k + ": bad number '" + s + "'");
        }
        return v;
    }
};

args parse_args(int argc, char** argv) {
    args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "-h" || k == "--help") {
            std::print("{}", kUsage);
            std::exit(0);
        }
        if (!k.starts_with("--")) {
            throw std::invalid_argument("expected --option, got '" + k + "'");
        }
        // A bare flag (no value follows) is stored as "1".
        const bool has_value = i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--");
        a.kv[k.substr(2)] = has_value ? argv[++i] : "1";
    }
    return a;
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) {
        return 0;
    }
    std::ranges::sort(v);
    const double idx = p * static_cast<double>(v.size() - 1);
    const auto lo = static_cast<std::size_t>(idx);
    const auto hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (v[hi] - v[lo]) * (idx - static_cast<double>(lo));
}

double peak_rss_mib() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);  // bytes on macOS
#else
    return static_cast<double>(ru.ru_maxrss) / 1024.0;  // KiB on Linux
#endif
}

template <kvcache::kv_cache Cache>
run_result dispatch_driver(Cache& cache, synthetic_model& model,
                           const std::vector<request_spec>& workload,
                           const std::string& driver_name, const std::string& policy_name,
                           const kvcache::scheduler_config& scfg, const driver_config& dc) {
    if (driver_name == "oracle") {
        return run_workload(cache, model, workload, dc);
    }
    if (driver_name != "scheduler") {
        throw std::invalid_argument("unknown --driver '" + driver_name + "'");
    }
    if (policy_name == "fcfs") {
        return run_scheduled_workload(cache, model, workload, scfg, kvcache::fcfs_policy{},
                                      dc.record_steps);
    }
    if (policy_name == "sjf") {
        return run_scheduled_workload(cache, model, workload, scfg,
                                      kvcache::shortest_first_policy{}, dc.record_steps);
    }
    throw std::invalid_argument("unknown --policy '" + policy_name + "'");
}

std::ofstream open_out(const std::string& path, bool append) {
    if (auto dir = std::filesystem::path(path).parent_path(); !dir.empty()) {
        std::filesystem::create_directories(dir);
    }
    std::ofstream f(path, append ? std::ios::app : std::ios::trunc);
    if (!f) {
        throw std::runtime_error("cannot write " + path);
    }
    return f;
}

constexpr double kMiB = 1024.0 * 1024.0;

}  // namespace

int main(int argc, char** argv) try {
    const args a = parse_args(argc, argv);

    const std::string cache_name = a.str("cache", "contiguous");
    const auto budget_mib = a.num<double>("budget-mib", 256);
    const auto max_seq_len = a.num<std::size_t>("max-seq-len", 512);
    const auto block_size = a.num<std::size_t>("block-size", 16);

    model_shape shape{.n_layers = a.num<std::size_t>("layers", 6),
                      .n_heads = a.num<std::size_t>("heads", 6),
                      .n_kv_heads = a.num<std::size_t>("kv-heads", 6),
                      .head_dim = a.num<std::size_t>("head-dim", 48)};
    if (shape.n_kv_heads == 0 || shape.n_heads % shape.n_kv_heads != 0) {
        throw std::invalid_argument("--heads must be a multiple of --kv-heads");
    }

    workload_config wc;
    wc.num_requests = a.num<std::size_t>("requests", 200);
    wc.prompt = length_dist::parse(a.str("prompt", "uniform:16:128"));
    wc.output = length_dist::parse(a.str("output", "uniform:16:256"));
    wc.arrival_rate = a.num<double>("arrival-rate", 0.0);
    wc.seed = a.num<std::uint64_t>("seed", 42);

    std::vector<request_spec> workload = a.kv.contains("workload-in")
                                             ? read_csv(a.str("workload-in", ""))
                                             : generate(wc);
    if (a.kv.contains("workload-out")) {
        write_csv(workload, a.str("workload-out", ""));
    }
    if (a.kv.contains("generate-only")) {
        return 0;
    }

    const std::string driver_name = a.str("driver", "scheduler");
    const std::string policy_name = a.str("policy", "fcfs");
    const std::string mode_name = a.str("mode", "continuous");

    kvcache::batching_mode mode = kvcache::batching_mode::continuous;
    if (mode_name == "continuous") {
        mode = kvcache::batching_mode::continuous;
    } else if (mode_name == "static") {
        mode = kvcache::batching_mode::static_batch;
    } else {
        throw std::invalid_argument("unknown --mode '" + mode_name + "'");
    }

    driver_config dc;
    dc.max_batch = a.num<std::size_t>("max-batch", 0);
    dc.record_steps = a.kv.contains("steps-out");

    const std::size_t max_tokens_arg = a.num<std::size_t>("max-tokens-per-step", 0);
    const std::size_t watermark = a.num<std::size_t>("watermark", 0);
    kvcache::scheduler_config scfg{
        .max_batch = dc.max_batch == 0 ? std::max<std::size_t>(1, workload.size()) : dc.max_batch,
        .max_tokens_per_step = max_tokens_arg == 0 ? std::numeric_limits<std::size_t>::max()
                                                   : max_tokens_arg,
        .max_seq_len = max_seq_len,
        .watermark_blocks = watermark,
        .mode = mode,
    };

    std::size_t max_len = 0;
    for (const auto& r : workload) {
        max_len = std::max(max_len, r.total_len());
    }
    synthetic_model model(shape, max_len);
    const auto budget_bytes = static_cast<std::size_t>(budget_mib * kMiB);

    run_result res;
    std::size_t total_blocks = 0;
    std::size_t reported_block_size = 0;
    if (cache_name == "contiguous") {
        auto cfg = shape.cache_shape(0);
        cfg.tokens_per_block = max_seq_len;
        const std::size_t blocks =
            kvcache::contiguous_kv_cache<float>::blocks_for_budget(cfg, budget_bytes);
        if (blocks == 0) {
            throw std::invalid_argument("budget too small for a single block of --max-seq-len");
        }
        cfg.num_blocks = blocks;
        kvcache::contiguous_kv_cache<float> cache(cfg);
        total_blocks = cache.total_blocks();
        reported_block_size = max_seq_len;
        res = dispatch_driver(cache, model, workload, driver_name, policy_name, scfg, dc);
    } else if (cache_name == "paged") {
        auto cfg = shape.cache_shape(0);
        cfg.tokens_per_block = block_size;
        const std::size_t block_bytes = cfg.bytes_per_block(sizeof(float));
        const std::size_t blocks = block_bytes == 0 ? 0 : budget_bytes / block_bytes;
        if (blocks == 0) {
            throw std::invalid_argument("budget too small for a single paged block of --block-size");
        }
        cfg.num_blocks = blocks;
        kvcache::paged_kv_cache<float> cache(cfg);
        total_blocks = cache.total_blocks();
        reported_block_size = block_size;
        res = dispatch_driver(cache, model, workload, driver_name, policy_name, scfg, dc);
    } else {
        throw std::invalid_argument("unknown --cache '" + cache_name + "'");
    }

    const std::size_t tokens = res.prefill_tokens + res.decode_tokens;
    const double tok_s = res.compute_s > 0 ? static_cast<double>(tokens) / res.compute_s : 0;
    const double p50 = percentile(res.decode_token_us, 0.50);
    const double p90 = percentile(res.decode_token_us, 0.90);
    const double p99 = percentile(res.decode_token_us, 0.99);
    const double rss = peak_rss_mib();

    std::print(
        "cache={} block={} blocks={} budget={:.1f}MiB driver={} policy={} mode={}\n"
        "  requests={} rejected={} preemptions={} steps={} peak_running={} tokens={} "
        "(prefill {} / decode {})\n"
        "  throughput={:.0f} tok/s  decode latency p50={:.1f}us p90={:.1f}us p99={:.1f}us\n"
        "  fragmentation mean={:.1f}% peak={:.1f}%  utilization mean={:.1f}%\n"
        "  peak allocated={:.1f}MiB peak used={:.1f}MiB pool={:.1f}MiB metadata={:.1f}KiB "
        "peak RSS={:.1f}MiB\n",
        cache_name, reported_block_size, total_blocks, budget_mib, driver_name, policy_name,
        mode_name, workload.size(), res.rejected, res.preemptions, res.steps, res.peak_running,
        tokens, res.prefill_tokens, res.decode_tokens, tok_s, p50, p90, p99,
        res.mean_fragmentation * 100, res.peak_fragmentation * 100, res.mean_utilization * 100,
        static_cast<double>(res.peak_allocated_bytes) / kMiB,
        static_cast<double>(res.peak_used_bytes) / kMiB,
        static_cast<double>(res.total_bytes) / kMiB,
        static_cast<double>(res.metadata_bytes) / 1024.0, rss);

    if (a.kv.contains("out")) {
        const std::string path = a.str("out", "");
        const bool fresh = !std::filesystem::exists(path);
        auto f = open_out(path, /*append=*/true);
        if (fresh) {
            f << "label,cache,block_size,total_blocks,budget_mib,max_seq_len,layers,heads,"
                 "kv_heads,head_dim,requests,prompt_dist,output_dist,arrival_rate,seed,max_batch,"
                 "rejected,steps,peak_running,prefill_tokens,decode_tokens,compute_s,tokens_per_s,"
                 "decode_p50_us,decode_p90_us,decode_p99_us,mean_frag,peak_frag,mean_util,"
                 "peak_allocated_mib,peak_used_mib,pool_mib,metadata_kib,peak_rss_mib,"
                 "driver,policy,mode,preemptions\n";
        }
        std::println(f,
                     "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.6f},{:.1f},"
                     "{:.3f},{:.3f},{:.3f},{:.6f},{:.6f},{:.6f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},"
                     "{},{},{},{}",
                     a.str("label", ""), cache_name, reported_block_size, total_blocks, budget_mib,
                     max_seq_len, shape.n_layers, shape.n_heads, shape.n_kv_heads, shape.head_dim,
                     workload.size(), a.str("prompt", "uniform:16:128"),
                     a.str("output", "uniform:16:256"), wc.arrival_rate, wc.seed, dc.max_batch,
                     res.rejected, res.steps, res.peak_running, res.prefill_tokens,
                     res.decode_tokens, res.compute_s, tok_s, p50, p90, p99,
                     res.mean_fragmentation, res.peak_fragmentation, res.mean_utilization,
                     static_cast<double>(res.peak_allocated_bytes) / kMiB,
                     static_cast<double>(res.peak_used_bytes) / kMiB,
                     static_cast<double>(res.total_bytes) / kMiB,
                     static_cast<double>(res.metadata_bytes) / 1024.0, rss, driver_name,
                     policy_name, mode_name, res.preemptions);
    }

    if (a.kv.contains("steps-out")) {
        auto f = open_out(a.str("steps-out", ""), false);
        f << "step,running,waiting,finished,prefill_tokens,decode_tokens,step_ms,"
             "allocated_bytes,used_bytes,total_bytes,fragmentation,utilization\n";
        for (const auto& s : res.steps_log) {
            std::println(f, "{},{},{},{},{},{},{:.4f},{},{},{},{:.6f},{:.6f}", s.step, s.running,
                         s.waiting, s.finished, s.prefill_tokens, s.decode_tokens, s.step_ms,
                         s.mem.allocated_bytes, s.mem.used_bytes, s.mem.total_bytes,
                         s.mem.internal_fragmentation(), s.mem.utilization());
        }
    }

    if (a.kv.contains("requests-out")) {
        auto f = open_out(a.str("requests-out", ""), false);
        f << "id,prompt_len,output_len,arrival_step,admit_step,finish_step,rejected,prefill_ms,"
             "checksum\n";
        for (const auto& r : res.requests) {
            // %a (hex float) so checksums from two caches can be compared bit for bit.
            char hex[64];
            std::snprintf(hex, sizeof hex, "%a", r.checksum);
            std::println(f, "{},{},{},{},{},{},{},{:.4f},{}", r.id, r.prompt_len, r.output_len,
                         r.arrival_step, r.admit_step, r.finish_step, r.rejected ? 1 : 0,
                         r.prefill_ms, hex);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::println(stderr, "kvbench: {}", e.what());
    return 1;
}
