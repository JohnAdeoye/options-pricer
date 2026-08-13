// opricer — command line front end.
//
//   opricer price   ...              price and Greeks by one method
//   opricer compare ...              every method side by side (the interesting one)
//   opricer converge ...             error vs work, for MC and FD
//   opricer iv --price P ...         implied volatility

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "op/black_scholes.hpp"
#include "op/finite_difference.hpp"
#include "op/monte_carlo.hpp"
#include "op/option.hpp"

namespace {

using namespace op;

void usage() {
    std::puts(R"(opricer — Black-Scholes, Monte Carlo and finite difference option pricing

USAGE
  opricer <command> [options]

COMMANDS
  price       Price and Greeks from a single method
  compare     All methods side by side, with errors against the closed form
  converge    Convergence of Monte Carlo and finite difference against the exact price
  iv          Implied volatility from a market price

OPTIONS
  -S <spot>          underlying price            (default 100)
  -K <strike>        strike                      (default 100)
  -r <rate>          risk-free rate              (default 0.05)
  -q <yield>         dividend yield              (default 0)
  -v <vol>           volatility                  (default 0.2)
  -T <years>         time to expiry              (default 1)
  --put              price a put                 (default call)
  --american         American exercise           (default European)

  --method <m>       price only: bs | mc | fd    (default bs)
  --paths <n>        Monte Carlo paths           (default 1000000)
  --seed <n>         Monte Carlo seed            (default 42)
  --greeks <g>       pathwise | lr | bump        (default pathwise)
  --space <n>        FD space steps              (default 800)
  --time <n>         FD time steps               (default 400)
  --price <p>        iv only: the market price

EXAMPLES
  opricer compare -S 100 -K 100 -v 0.2 -T 1
  opricer compare --put --american -S 90 -r 0.08
  opricer converge -S 100 -K 110 -v 0.3
  opricer iv -S 100 -K 100 -T 0.5 --price 6.89)");
}

struct Args {
    Option option{};
    std::string method{"bs"};
    std::size_t paths{1'000'000};
    std::uint64_t seed{42};
    std::string greeks{"pathwise"};
    std::size_t space_steps{800};
    std::size_t time_steps{400};
    double market_price{-1.0};
};

[[nodiscard]] bool parse_double(std::string_view s, double& out) {
    try {
        std::size_t pos = 0;
        out = std::stod(std::string(s), &pos);
        return pos == s.size();
    } catch (...) {
        return false;
    }
}

[[nodiscard]] bool parse_size(std::string_view s, std::size_t& out) {
    try {
        std::size_t pos = 0;
        const auto v = std::stoull(std::string(s), &pos);
        if (pos != s.size()) return false;
        out = static_cast<std::size_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

/// Prints a message and returns false on a bad argument.
[[nodiscard]] bool parse_args(int argc, char** argv, int start, Args& a) {
    for (int i = start; i < argc; ++i) {
        const std::string_view flag = argv[i];
        auto need_value = [&](double& target) {
            if (i + 1 >= argc || !parse_double(argv[i + 1], target)) {
                std::fprintf(stderr, "error: %s needs a numeric value\n", flag.data());
                return false;
            }
            ++i;
            return true;
        };
        auto need_size = [&](std::size_t& target) {
            if (i + 1 >= argc || !parse_size(argv[i + 1], target)) {
                std::fprintf(stderr, "error: %s needs a positive integer\n", flag.data());
                return false;
            }
            ++i;
            return true;
        };
        auto need_string = [&](std::string& target) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s needs a value\n", flag.data());
                return false;
            }
            target = argv[++i];
            return true;
        };

        if (flag == "-S") { if (!need_value(a.option.S)) return false; }
        else if (flag == "-K") { if (!need_value(a.option.K)) return false; }
        else if (flag == "-r") { if (!need_value(a.option.r)) return false; }
        else if (flag == "-q") { if (!need_value(a.option.q)) return false; }
        else if (flag == "-v") { if (!need_value(a.option.sigma)) return false; }
        else if (flag == "-T") { if (!need_value(a.option.T)) return false; }
        else if (flag == "--put") { a.option.type = OptionType::Put; }
        else if (flag == "--call") { a.option.type = OptionType::Call; }
        else if (flag == "--american") { a.option.exercise = Exercise::American; }
        else if (flag == "--method") { if (!need_string(a.method)) return false; }
        else if (flag == "--greeks") { if (!need_string(a.greeks)) return false; }
        else if (flag == "--paths") { if (!need_size(a.paths)) return false; }
        else if (flag == "--seed") {
            std::size_t s = 0;
            if (!need_size(s)) return false;
            a.seed = static_cast<std::uint64_t>(s);
        }
        else if (flag == "--space") { if (!need_size(a.space_steps)) return false; }
        else if (flag == "--time") { if (!need_size(a.time_steps)) return false; }
        else if (flag == "--price") { if (!need_value(a.market_price)) return false; }
        else if (flag == "-h" || flag == "--help") { usage(); std::exit(0); }
        else {
            std::fprintf(stderr, "error: unknown option '%s'\n", std::string(flag).c_str());
            return false;
        }
    }
    return true;
}

void print_option(const Option& o) {
    std::printf("%s %s  S=%.4g  K=%.4g  r=%.4g  q=%.4g  vol=%.4g  T=%.4g\n\n",
                std::string(to_string(o.exercise)).c_str(),
                std::string(to_string(o.type)).c_str(), o.S, o.K, o.r, o.q, o.sigma, o.T);
}

void print_greeks(const Greeks& g) {
    std::printf("  price   %14.8f\n", g.price);
    std::printf("  delta   %14.8f   per 1.0 of spot\n", g.delta);
    std::printf("  gamma   %14.8f   per 1.0 of spot squared\n", g.gamma);
    std::printf("  vega    %14.8f   per 1.0 of vol  (%.6f per vol point)\n", g.vega,
                g.vega / 100.0);
    std::printf("  theta   %14.8f   per year        (%.6f per day)\n", g.theta,
                g.theta / 365.0);
    std::printf("  rho     %14.8f   per 1.0 of rate\n", g.rho);
    if (g.vanna != 0.0 || g.volga != 0.0) {
        std::printf("  vanna   %14.8f\n", g.vanna);
        std::printf("  volga   %14.8f\n", g.volga);
    }
}

int cmd_price(const Args& a) {
    print_option(a.option);
    if (a.method == "bs") {
        if (a.option.exercise == Exercise::American) {
            std::fprintf(stderr,
                         "error: no closed form for American exercise; use --method fd\n");
            return 1;
        }
        print_greeks(bs::greeks(a.option));
    } else if (a.method == "mc") {
        mc::Config cfg;
        cfg.paths = a.paths;
        cfg.seed = a.seed;
        cfg.greek_method = a.greeks == "lr"     ? mc::GreekMethod::LikelihoodRatio
                           : a.greeks == "bump" ? mc::GreekMethod::BumpAndRevalue
                                                : mc::GreekMethod::Pathwise;
        const auto r = mc::price(a.option, cfg);
        print_greeks(r.greeks);
        std::printf("\n  paths   %14zu\n", r.paths);
        std::printf("  stderr  %14.8f\n", r.std_error);
        std::printf("  95%% CI  [%.8f, %.8f]\n", r.ci_lower, r.ci_upper);
        std::printf("  cv beta %14.8f\n", r.control_variate_beta);
    } else if (a.method == "fd") {
        fd::Config cfg;
        cfg.space_steps = a.space_steps;
        cfg.time_steps = a.time_steps;
        print_greeks(fd::greeks(a.option, cfg));
        std::printf("\n  grid    %zu x %zu (space x time), Rannacher\n", a.space_steps,
                    a.time_steps);
    } else {
        std::fprintf(stderr, "error: unknown method '%s' (bs, mc or fd)\n", a.method.c_str());
        return 1;
    }
    return 0;
}

/// Every method and Greek side by side, with errors against the closed form.
int cmd_compare(const Args& a) {
    print_option(a.option);

    const bool has_closed_form = a.option.exercise == Exercise::European;

    Greeks exact{};
    if (has_closed_form) exact = bs::greeks(a.option);

    mc::Config mc_pw;
    mc_pw.paths = a.paths;
    mc_pw.seed = a.seed;
    mc_pw.greek_method = mc::GreekMethod::Pathwise;
    mc_pw.compute_theta = true;

    mc::Config mc_lr = mc_pw;
    mc_lr.greek_method = mc::GreekMethod::LikelihoodRatio;

    mc::Config mc_bump = mc_pw;
    mc_bump.greek_method = mc::GreekMethod::BumpAndRevalue;

    fd::Config fd_cfg;
    fd_cfg.space_steps = a.space_steps;
    fd_cfg.time_steps = a.time_steps;

    struct Row {
        std::string name;
        Greeks g;
        bool available{true};
    };
    std::vector<Row> rows;

    if (has_closed_form) {
        rows.push_back({"Black-Scholes", exact, true});
        rows.push_back({"MC pathwise", mc::price(a.option, mc_pw).greeks, true});
        rows.push_back({"MC likelihood", mc::price(a.option, mc_lr).greeks, true});
        rows.push_back({"MC bump", mc::price(a.option, mc_bump).greeks, true});
    } else {
        std::puts("(American exercise: no closed form, and Monte Carlo here handles");
        std::puts(" European only — the finite difference solver is the reference.)\n");
    }
    rows.push_back({"Finite diff", fd::greeks(a.option, fd_cfg), true});

    // Show the European value so the early exercise premium is visible.
    if (!has_closed_form) {
        Option euro = a.option;
        euro.exercise = Exercise::European;
        rows.push_back({"  (European)", bs::greeks(euro), true});
    }

    std::printf("%-16s %12s %12s %12s %12s %12s\n", "method", "price", "delta", "gamma",
                "vega", "theta");
    std::printf("%s\n", std::string(16 + 5 * 13, '-').c_str());
    for (const auto& row : rows) {
        std::printf("%-16s %12.6f %12.6f %12.6f %12.6f %12.6f\n", row.name.c_str(),
                    row.g.price, row.g.delta, row.g.gamma, row.g.vega, row.g.theta);
    }

    if (has_closed_form) {
        std::printf("\nabsolute error vs closed form\n");
        std::printf("%s\n", std::string(16 + 5 * 13, '-').c_str());
        for (const auto& row : rows) {
            if (row.name == "Black-Scholes") continue;
            std::printf("%-16s %12.2e %12.2e %12.2e %12.2e %12.2e\n", row.name.c_str(),
                        std::abs(row.g.price - exact.price),
                        std::abs(row.g.delta - exact.delta),
                        std::abs(row.g.gamma - exact.gamma),
                        std::abs(row.g.vega - exact.vega),
                        std::abs(row.g.theta - exact.theta));
        }
        std::printf(
            "\nnotes\n"
            "  MC pathwise    lowest-variance delta and vega, but gamma does not exist\n"
            "                 pathwise for a kinked payoff, so it falls back to LR.\n"
            "  MC likelihood  works for any payoff, visibly noisier - that is the trade.\n"
            "  MC bump        %zu paths x 5 revaluations, with common random numbers.\n"
            "  Finite diff    delta/gamma/theta come free from the grid; vega and rho\n"
            "                 need bumped re-solves.\n",
            a.paths);
    }
    return 0;
}

int cmd_converge(const Args& a) {
    if (a.option.exercise != Exercise::European) {
        std::fprintf(stderr, "error: converge needs a European option to measure against\n");
        return 1;
    }
    print_option(a.option);
    const double exact = bs::price(a.option);
    std::printf("exact price %.10f\n\n", exact);

    std::puts("Monte Carlo");
    std::printf("%12s %14s %12s %12s %10s\n", "paths", "price", "abs error", "std error",
                "err*sqrt(n)");
    std::printf("%s\n", std::string(64, '-').c_str());
    const std::vector<std::size_t> counts{1'000,   4'000,   16'000,  64'000,
                                          256'000, 1'024'000};
    mc::Config cfg;
    cfg.seed = a.seed;
    for (const auto& p : mc::convergence(a.option, counts, cfg)) {
        // Constant if the rate is 1/sqrt(n).
        std::printf("%12zu %14.8f %12.2e %12.2e %10.4f\n", p.paths, p.price, p.abs_error,
                    p.std_error, p.abs_error * std::sqrt(static_cast<double>(p.paths)));
    }

    std::puts("\nFinite difference (space steps, time steps fixed at 4x)");
    std::printf("%12s %14s %12s %10s\n", "space steps", "price", "abs error", "order");
    std::printf("%s\n", std::string(52, '-').c_str());
    double prev_err = 0.0;
    for (std::size_t n : {50u, 100u, 200u, 400u, 800u, 1600u}) {
        fd::Config fcfg;
        fcfg.space_steps = n;
        fcfg.time_steps = n * 4;
        const double p = fd::solve(a.option, fcfg).greeks.price;
        const double err = std::abs(p - exact);
        // Observed convergence order between successive refinements.
        const double order = prev_err > 0.0 && err > 0.0 ? std::log2(prev_err / err) : 0.0;
        std::printf("%12zu %14.8f %12.2e %10.2f\n", n, p, err, order);
        prev_err = err;
    }
    std::puts("\n  Monte Carlo halves its error for a 4x increase in paths (rate 1/2).");
    std::puts("  Crank-Nicolson quarters its error for a 2x refinement (order 2), until");
    std::puts("  it reaches the floor set by the boundary truncation.");
    return 0;
}

int cmd_iv(const Args& a) {
    if (a.market_price < 0.0) {
        std::fprintf(stderr, "error: iv needs --price <market price>\n");
        return 1;
    }
    print_option(a.option);

    if (!bs::vol_is_identifiable(a.option, 0.5)) {
        std::fprintf(stderr,
                     "warning: vega is negligible for this option, so implied volatility\n"
                     "         is not uniquely determined by the price.\n");
    }

    const double vol = bs::implied_vol(a.option, a.market_price);
    if (vol < 0.0) {
        std::fprintf(stderr,
                     "error: a price of %.6f violates the no-arbitrage bounds for this\n"
                     "       option; no volatility can reproduce it.\n",
                     a.market_price);
        return 1;
    }

    Option check = a.option;
    check.sigma = vol;
    std::printf("  market price   %14.8f\n", a.market_price);
    std::printf("  implied vol    %14.8f  (%.4f%%)\n", vol, vol * 100.0);
    std::printf("  repriced       %14.8f\n", bs::price(check));
    std::printf("  residual       %14.2e\n", std::abs(bs::price(check) - a.market_price));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }
    const std::string_view command = argv[1];
    if (command == "-h" || command == "--help" || command == "help") {
        usage();
        return 0;
    }

    Args args;
    if (!parse_args(argc, argv, 2, args)) return 1;

    try {
        args.option.validate();
        if (command == "price") return cmd_price(args);
        if (command == "compare") return cmd_compare(args);
        if (command == "converge") return cmd_converge(args);
        if (command == "iv") return cmd_iv(args);
        std::fprintf(stderr, "error: unknown command '%s'\n", std::string(command).c_str());
        usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
