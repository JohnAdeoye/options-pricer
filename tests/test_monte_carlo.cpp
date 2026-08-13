// Monte Carlo tests: unbiasedness, the 1/sqrt(n) rate, and whether the variance
// reduction actually reduces variance.

#include <cmath>
#include <string>
#include <vector>

#include "op/black_scholes.hpp"
#include "op/monte_carlo.hpp"
#include "testing.hpp"

using namespace op;

namespace {

Option base() {
    return Option{100.0, 100.0, 0.05, 0.02, 0.2, 1.0, OptionType::Call, Exercise::European};
}

}  // namespace

TEST("monte carlo: price lands inside its own confidence interval") {
    // A 95% interval should contain the true value nearly every time.
    const auto o = base();
    const double exact = bs::price(o);

    int inside = 0;
    constexpr int trials = 20;
    for (int i = 0; i < trials; ++i) {
        mc::Config cfg;
        cfg.paths = 200'000;
        cfg.seed = 1000 + static_cast<std::uint64_t>(i);
        const auto r = mc::price(o, cfg);
        if (exact >= r.ci_lower && exact <= r.ci_upper) ++inside;
    }
    testing::check(inside >= 17,
                   "exact price was inside the 95% CI in only " + std::to_string(inside) +
                       "/" + std::to_string(trials) + " runs");
}

TEST("monte carlo: converges to the closed form") {
    for (auto type : {OptionType::Call, OptionType::Put}) {
        auto o = base();
        o.type = type;
        mc::Config cfg;
        cfg.paths = 500'000;
        cfg.seed = 7;
        const auto r = mc::price(o, cfg);
        // Tolerance from the estimator's own error bar.
        const double tol = 4.0 * r.std_error + 1e-9;
        testing::near(r.greeks.price, bs::price(o), tol,
                      std::string(to_string(type)) + " price");
    }
}

TEST("monte carlo: error falls as 1/sqrt(n)") {
    const auto o = base();
    const std::vector<std::size_t> counts{10'000, 40'000, 160'000, 640'000};
    mc::Config cfg;
    cfg.seed = 99;
    cfg.control_variate = false;   // measure the raw rate
    cfg.antithetic = false;
    const auto points = mc::convergence(o, counts, cfg);

    // 4x the paths should halve the standard error.
    for (std::size_t i = 1; i < points.size(); ++i) {
        const double ratio = points[i - 1].std_error / points[i].std_error;
        testing::check(ratio > 1.7 && ratio < 2.3,
                       "standard error ratio should be near 2, got " +
                           std::to_string(ratio));
    }
}

TEST("monte carlo: antithetic sampling reduces variance") {
    const auto o = base();
    mc::Config plain;
    plain.paths = 200'000;
    plain.seed = 11;
    plain.antithetic = false;
    plain.control_variate = false;

    mc::Config anti = plain;
    anti.antithetic = true;

    const double se_plain = mc::price(o, plain).std_error;
    const double se_anti = mc::price(o, anti).std_error;
    testing::check(se_anti < se_plain,
                   "antithetic standard error " + std::to_string(se_anti) +
                       " should be below plain " + std::to_string(se_plain));
}

TEST("monte carlo: control variate reduces variance a lot") {
    const auto o = base();
    mc::Config plain;
    plain.paths = 200'000;
    plain.seed = 13;
    plain.antithetic = false;
    plain.control_variate = false;

    mc::Config cv = plain;
    cv.control_variate = true;

    const double se_plain = mc::price(o, plain).std_error;
    const auto cv_result = mc::price(o, cv);
    testing::check(cv_result.std_error < se_plain * 0.6,
                   "control variate should cut the standard error by at least 40%: " +
                       std::to_string(cv_result.std_error) + " vs " +
                       std::to_string(se_plain));
    // beta should be close to the discounted delta-ish sensitivity, and
    // certainly positive for a call.
    testing::check(cv_result.control_variate_beta > 0.0,
                   "beta should be positive for a call");
}

TEST("monte carlo: pathwise delta and vega match the closed form") {
    const auto o = base();
    const auto exact = bs::greeks(o);

    mc::Config cfg;
    cfg.paths = 1'000'000;
    cfg.seed = 21;
    cfg.greek_method = mc::GreekMethod::Pathwise;
    const auto r = mc::price(o, cfg);

    testing::near_rel(r.greeks.delta, exact.delta, 5e-3, "pathwise delta");
    testing::near_rel(r.greeks.vega, exact.vega, 5e-3, "pathwise vega");
}

TEST("monte carlo: likelihood ratio Greeks match, with more noise") {
    const auto o = base();
    const auto exact = bs::greeks(o);

    mc::Config cfg;
    cfg.paths = 2'000'000;
    cfg.seed = 33;
    cfg.greek_method = mc::GreekMethod::LikelihoodRatio;
    const auto r = mc::price(o, cfg);

    // Looser than pathwise: LR trades variance for generality, and gamma is
    // the worst of the three.
    testing::near_rel(r.greeks.delta, exact.delta, 2e-2, "LR delta");
    testing::near_rel(r.greeks.vega, exact.vega, 5e-2, "LR vega");
    testing::near_rel(r.greeks.gamma, exact.gamma, 1e-1, "LR gamma");
}

TEST("monte carlo: bump-and-revalue works with common random numbers") {
    const auto o = base();
    const auto exact = bs::greeks(o);

    mc::Config cfg;
    cfg.paths = 500'000;
    cfg.seed = 45;
    cfg.greek_method = mc::GreekMethod::BumpAndRevalue;
    const auto r = mc::price(o, cfg);

    testing::near_rel(r.greeks.delta, exact.delta, 1e-2, "bumped delta");
    testing::near_rel(r.greeks.vega, exact.vega, 5e-2, "bumped vega");
}

TEST("monte carlo: deep out-of-the-money option prices near zero without going negative") {
    Option o = base();
    o.K = 400.0;
    mc::Config cfg;
    cfg.paths = 100'000;
    cfg.seed = 5;
    const auto r = mc::price(o, cfg);
    testing::check(r.greeks.price >= -1e-9,
                   "price must not be negative, got " + std::to_string(r.greeks.price));
    testing::near(r.greeks.price, bs::price(o), 1e-3, "deep OTM price");
}

TEST("monte carlo: rejects American exercise") {
    Option o = base();
    o.exercise = Exercise::American;
    bool threw = false;
    try {
        (void)mc::price(o);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    testing::check(threw, "American exercise must be rejected rather than silently priced as European");
}
