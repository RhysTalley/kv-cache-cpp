#pragma once
// Synthetic workload generator: a seeded, replayable list of requests with varied prompt and
// output lengths and (optionally) staggered arrival times.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace kvbench {

/// A length distribution, written on the command line as one of
///   fixed:N            always N
///   uniform:A:B        uniform integer in [A, B]
///   lognormal:M:S[:X]  log-normal with median M and log-sigma S, clamped to [1, X] (default 1e6)
struct length_dist {
    enum class kind { fixed, uniform, lognormal };
    kind k = kind::fixed;
    double a = 1, b = 1, cap = 1e6;

    static length_dist parse(std::string_view spec) {
        std::vector<std::string_view> parts;
        for (std::size_t pos = 0;;) {
            const auto colon = spec.find(':', pos);
            parts.push_back(spec.substr(pos, colon - pos));
            if (colon == std::string_view::npos) {
                break;
            }
            pos = colon + 1;
        }
        auto num = [&](std::size_t i) {
            if (i >= parts.size()) {
                throw std::invalid_argument("length distribution '" + std::string(spec) +
                                            "' is missing a parameter");
            }
            const std::string field(parts[i]);  // strtod needs a null-terminated string
            char* end = nullptr;
            errno = 0;
            const double v = std::strtod(field.c_str(), &end);
            if (end == field.c_str() || end != field.c_str() + field.size() || errno == ERANGE) {
                throw std::invalid_argument("bad number in '" + std::string(spec) + "'");
            }
            return v;
        };
        length_dist d;
        if (parts[0] == "fixed") {
            d.k = kind::fixed;
            d.a = num(1);
        } else if (parts[0] == "uniform") {
            d.k = kind::uniform;
            d.a = num(1);
            d.b = num(2);
        } else if (parts[0] == "lognormal") {
            d.k = kind::lognormal;
            d.a = num(1);
            d.b = num(2);
            if (parts.size() > 3) {
                d.cap = num(3);
            }
        } else {
            throw std::invalid_argument("unknown length distribution '" + std::string(spec) +
                                        "' (expected fixed:, uniform:, lognormal:)");
        }
        return d;
    }

    std::size_t sample(std::mt19937_64& rng) const {
        double v = 1;
        switch (k) {
            case kind::fixed: v = a; break;
            case kind::uniform:
                v = static_cast<double>(std::uniform_int_distribution<long long>(
                    static_cast<long long>(a), static_cast<long long>(b))(rng));
                break;
            case kind::lognormal:
                v = std::round(std::lognormal_distribution<double>(std::log(a), b)(rng));
                break;
        }
        return static_cast<std::size_t>(std::clamp(v, 1.0, cap));
    }
};

struct request_spec {
    std::size_t id = 0;
    std::size_t prompt_len = 0;
    std::size_t output_len = 0;
    std::size_t arrival_step = 0;

    /// Cache positions the request occupies when it finishes.
    [[nodiscard]] std::size_t total_len() const noexcept { return prompt_len + output_len; }
};

struct workload_config {
    std::size_t num_requests = 100;
    length_dist prompt = length_dist::parse("uniform:16:128");
    length_dist output = length_dist::parse("uniform:16:256");
    /// Mean arrivals per engine step (Poisson). 0 means every request arrives at step 0.
    double arrival_rate = 0.0;
    std::uint64_t seed = 42;
};

inline std::vector<request_spec> generate(const workload_config& cfg) {
    std::mt19937_64 rng(cfg.seed);
    std::exponential_distribution<double> gap(cfg.arrival_rate > 0 ? cfg.arrival_rate : 1.0);
    std::vector<request_spec> out;
    out.reserve(cfg.num_requests);
    double t = 0;
    for (std::size_t i = 0; i < cfg.num_requests; ++i) {
        request_spec r;
        r.id = i;
        r.prompt_len = cfg.prompt.sample(rng);
        r.output_len = cfg.output.sample(rng);
        if (cfg.arrival_rate > 0) {
            t += gap(rng);
            r.arrival_step = static_cast<std::size_t>(t);
        }
        out.push_back(r);
    }
    return out;
}

inline void write_csv(const std::vector<request_spec>& reqs, const std::string& path) {
    std::ofstream f(path);
    if (!f) {
        throw std::runtime_error("cannot write " + path);
    }
    f << "id,prompt_len,output_len,arrival_step\n";
    for (const auto& r : reqs) {
        f << r.id << ',' << r.prompt_len << ',' << r.output_len << ',' << r.arrival_step << '\n';
    }
}

inline std::vector<request_spec> read_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot read " + path);
    }
    std::string line;
    std::getline(f, line);  // header
    std::vector<request_spec> out;
    while (std::getline(f, line)) {
        if (line.empty()) {
            continue;
        }
        request_spec r;
        std::size_t* fields[] = {&r.id, &r.prompt_len, &r.output_len, &r.arrival_step};
        const char* p = line.data();
        const char* end = line.data() + line.size();
        for (std::size_t* field : fields) {
            auto [next, ec] = std::from_chars(p, end, *field);
            if (ec != std::errc{}) {
                throw std::runtime_error("bad workload line: " + line);
            }
            p = (next < end && *next == ',') ? next + 1 : next;
        }
        out.push_back(r);
    }
    return out;
}

}  // namespace kvbench
