// Timing for each pricing method. The ratios and the cost per unit of accuracy
// matter more than the absolute numbers.

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "op/black_scholes.hpp"
#include "op/finite_difference.hpp"
#include "op/monte_carlo.hpp"

using namespace op;
using Clock = std::chrono::steady_clock;

namespace {

template <typename F>
double time_ms(F&& f, int repeats = 1) {
    const auto start = Clock::now();
    for (int i = 0; i < repeats; ++i) f();
    const auto end = Clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count() / repeats;
}

}  // namespace

int main() {
    const Option o{100.0, 100.0, 0.05, 0.02, 0.2, 1.0, OptionType::Call, Exercise::European};
    const double exact = bs::price(o);

    std::printf("options-pricer benchmarks\n");
    std::printf("reference price %.10f\n\n", exact);

    // --- Closed form --------------------------------------------------------
    // Bulk-timed; a single call is below the clock resolution.
    {
        constexpr int n = 1'000'000;
        volatile double sink = 0.0;
        const double ms = time_ms([&] {
            for (int i = 0; i < n; ++i) sink = sink + bs::price(o);
        });
        std::printf("%-28s %10.1f ns/call\n", "black-scholes price", ms * 1e6 / n);
    }
    {
        constexpr int n = 1'000'000;
        volatile double sink = 0.0;
        const double ms = time_ms([&] {
            for (int i = 0; i < n; ++i) sink = sink + bs::greeks(o).delta;
        });
        std::printf("%-28s %10.1f ns/call\n", "black-scholes all greeks", ms * 1e6 / n);
    }
    {
        constexpr int n = 100'000;
        const double target = bs::price(o);
        volatile double sink = 0.0;
        const double ms = time_ms([&] {
            for (int i = 0; i < n; ++i) sink = sink + bs::implied_vol(o, target);
        });
        std::printf("%-28s %10.1f ns/call\n", "implied vol", ms * 1e6 / n);
    }

    // --- Monte Carlo --------------------------------------------------------
    std::printf("\n%-16s %12s %12s %12s %12s\n", "monte carlo", "time (ms)", "abs error",
                "std error", "err*sqrt(t)");
    std::printf("%s\n", std::string(68, '-').c_str());
    for (std::size_t paths : {10'000u, 100'000u, 1'000'000u, 10'000'000u}) {
        mc::Config cfg;
        cfg.paths = paths;
        cfg.seed = 42;
        MCResult r;
        const double ms = time_ms([&] { r = mc::price(o, cfg); });
        // error * sqrt(time) is the figure of merit: constant as accuracy is
        // bought with compute.
        std::printf("%-16zu %12.2f %12.2e %12.2e %12.4f\n", paths, ms,
                    std::abs(r.greeks.price - exact), r.std_error,
                    r.std_error * std::sqrt(ms));
    }

    std::printf("\nvariance reduction (1e6 paths, error x sqrt(time) - lower is better)\n");
    std::printf("%s\n", std::string(68, '-').c_str());
    struct Variant {
        const char* name;
        bool antithetic;
        bool control;
    };
    for (const Variant& v : {Variant{"plain", false, false},
                             Variant{"antithetic", true, false},
                             Variant{"control variate", false, true},
                             Variant{"both", true, true}}) {
        mc::Config cfg;
        cfg.paths = 1'000'000;
        cfg.seed = 42;
        cfg.antithetic = v.antithetic;
        cfg.control_variate = v.control;
        MCResult r;
        const double ms = time_ms([&] { r = mc::price(o, cfg); });
        std::printf("%-16s %12.2f %12.2e %12.2e %12.4f\n", v.name, ms,
                    std::abs(r.greeks.price - exact), r.std_error,
                    r.std_error * std::sqrt(ms));
    }

    // --- Finite difference --------------------------------------------------
    std::printf("\n%-24s %12s %12s\n", "finite difference", "time (ms)", "abs error");
    std::printf("%s\n", std::string(52, '-').c_str());
    for (std::size_t n : {100u, 200u, 400u, 800u, 1600u}) {
        fd::Config cfg;
        cfg.space_steps = n;
        cfg.time_steps = n / 2;
        double price = 0.0;
        const double ms = time_ms([&] { price = fd::solve(o, cfg).greeks.price; }, 3);
        char label[64];
        std::snprintf(label, sizeof(label), "%zu x %zu", n, n / 2);
        std::printf("%-24s %12.2f %12.2e\n", label, ms, std::abs(price - exact));
    }

    std::printf("\nAmerican put (no closed form to compare against)\n");
    {
        Option amer = o;
        amer.type = OptionType::Put;
        amer.exercise = Exercise::American;
        fd::Config cfg;
        cfg.space_steps = 800;
        cfg.time_steps = 400;
        double price = 0.0;
        const double ms = time_ms([&] { price = fd::solve(amer, cfg).greeks.price; }, 3);
        std::printf("%-24s %12.2f ms   price %.8f\n", "800 x 400 PSOR", ms, price);
    }
    return 0;
}
