#pragma once

// Monte Carlo pricing for European options under GBM, with variance reduction
// and three Greek estimators.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "op/black_scholes.hpp"
#include "op/math.hpp"
#include "op/option.hpp"

namespace op::mc {

enum class GreekMethod {
    /// Central difference with common random numbers.
    BumpAndRevalue,
    /// Differentiates the payoff. Low variance; needs a Lipschitz payoff, so no
    /// gamma for a call.
    Pathwise,
    /// Differentiates the density. Any payoff, higher variance.
    LikelihoodRatio,
};

struct Config {
    std::size_t paths{1'000'000};
    std::uint64_t seed{42};
    bool antithetic{true};
    bool control_variate{true};
    GreekMethod greek_method{GreekMethod::Pathwise};
    /// Relative bump for BumpAndRevalue. Near the optimum for a central
    /// difference in double precision.
    double bump_rel{1e-4};
    /// Costs two extra runs. There is no pathwise theta here because the
    /// simulation jumps straight to expiry, so it is obtained by bumping T.
    bool compute_theta{false};
};

namespace detail {

/// Welford's running mean and variance. Sums of squares lose most of the
/// variance to cancellation at a million paths.
class Accumulator {
public:
    void add(double x) noexcept {
        ++n_;
        const double delta = x - mean_;
        mean_ += delta / static_cast<double>(n_);
        m2_ += delta * (x - mean_);
    }
    [[nodiscard]] double mean() const noexcept { return mean_; }
    [[nodiscard]] std::size_t count() const noexcept { return n_; }
    [[nodiscard]] double variance() const noexcept {
        return n_ > 1 ? m2_ / static_cast<double>(n_ - 1) : 0.0;
    }
    [[nodiscard]] double std_error() const noexcept {
        return n_ > 0 ? std::sqrt(variance() / static_cast<double>(n_)) : 0.0;
    }

private:
    std::size_t n_{0};
    double mean_{0.0};
    double m2_{0.0};
};

/// One simulated terminal state, plus the pieces the Greek estimators need.
struct Draw {
    double z{0.0};      ///< The standard normal that generated it.
    double S_T{0.0};    ///< Terminal spot.
};

[[nodiscard]] inline Draw terminal(const Option& o, double z) noexcept {
    const double drift = (o.r - o.q - 0.5 * o.sigma * o.sigma) * o.T;
    const double diffusion = o.sigma * std::sqrt(o.T) * z;
    return Draw{z, o.S * std::exp(drift + diffusion)};
}

}  // namespace detail

/// Price and Greeks by simulation.
///
/// Antithetic sampling pairs z with -z, removing the odd component of the
/// variance. The control variate is the terminal spot, whose expectation is
/// known; beta is estimated from the same paths, giving an O(1/n) bias well
/// below the standard error.
[[nodiscard]] inline MCResult price(const Option& o, const Config& cfg = {}) {
    o.validate();
    if (o.exercise != Exercise::European) {
        throw std::invalid_argument(
            "mc::price handles European exercise only; American options need the "
            "finite difference engine (or Longstaff-Schwartz, which this library "
            "does not implement)");
    }
    if (cfg.paths == 0) throw std::invalid_argument("paths must be positive");

    const double df = std::exp(-o.r * o.T);
    const double sqrt_T = std::sqrt(o.T);
    const double expected_S_T = o.S * std::exp((o.r - o.q) * o.T);

    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    // Accumulated per independent sample, not per path. An antithetic pair is
    // perfectly correlated, so counting it as two observations understates the
    // standard error and the nominal 95% interval covers about 80% of the time.
    const std::size_t n_samples = cfg.antithetic ? (cfg.paths + 1) / 2 : cfg.paths;

    std::vector<double> payoffs;
    std::vector<double> controls;
    payoffs.reserve(n_samples);
    controls.reserve(n_samples);

    detail::Accumulator pathwise_delta;
    detail::Accumulator pathwise_vega;
    detail::Accumulator lr_delta;
    detail::Accumulator lr_gamma;
    detail::Accumulator lr_vega;

    /// Everything one path contributes.
    struct PathTerms {
        double payoff{0.0};
        double control{0.0};
        double pw_delta{0.0};
        double pw_vega{0.0};
        double lr_delta{0.0};
        double lr_gamma{0.0};
        double lr_vega{0.0};
    };

    const double sig_sqrtT = o.sigma * sqrt_T;

    auto simulate = [&](double z) -> PathTerms {
        const auto d = detail::terminal(o, z);
        const double pay = o.payoff(d.S_T);

        PathTerms t;
        t.payoff = pay;
        t.control = d.S_T;

        // Pathwise: d(payoff)/dS = 1{itm} * S_T/S. Valid for delta and vega;
        // not for gamma, whose integrand is a delta function.
        const bool itm = o.type == OptionType::Call ? d.S_T > o.K : d.S_T < o.K;
        const double indicator = itm ? (o.type == OptionType::Call ? 1.0 : -1.0) : 0.0;
        t.pw_delta = df * indicator * d.S_T / o.S;
        // dS_T/dsigma = S_T * (W - sigma*T) where W = sqrt(T)*z.
        t.pw_vega = df * indicator * d.S_T * (sqrt_T * z - o.sigma * o.T);

        // Likelihood ratio: weight the payoff by the score of the lognormal
        // density.
        t.lr_delta = df * pay * (z / (o.S * sig_sqrtT));
        t.lr_gamma = df * pay * ((z * z - 1.0) / (o.S * o.S * sig_sqrtT * sig_sqrtT)
                                 - z / (o.S * o.S * sig_sqrtT));
        t.lr_vega = df * pay * ((z * z - 1.0) / o.sigma - z * sqrt_T);
        return t;
    };

    for (std::size_t i = 0; i < n_samples; ++i) {
        const double z = norm_inv_cdf(uniform(rng));
        PathTerms t = simulate(z);

        if (cfg.antithetic) {
            const PathTerms m = simulate(-z);
            t.payoff = 0.5 * (t.payoff + m.payoff);
            t.control = 0.5 * (t.control + m.control);
            t.pw_delta = 0.5 * (t.pw_delta + m.pw_delta);
            t.pw_vega = 0.5 * (t.pw_vega + m.pw_vega);
            t.lr_delta = 0.5 * (t.lr_delta + m.lr_delta);
            t.lr_gamma = 0.5 * (t.lr_gamma + m.lr_gamma);
            t.lr_vega = 0.5 * (t.lr_vega + m.lr_vega);
        }

        payoffs.push_back(t.payoff);
        controls.push_back(t.control);
        pathwise_delta.add(t.pw_delta);
        pathwise_vega.add(t.pw_vega);
        lr_delta.add(t.lr_delta);
        lr_gamma.add(t.lr_gamma);
        lr_vega.add(t.lr_vega);
    }

    // Control variate.
    double beta = 0.0;
    if (cfg.control_variate && payoffs.size() > 1) {
        const double n = static_cast<double>(payoffs.size());
        const double mean_p = std::accumulate(payoffs.begin(), payoffs.end(), 0.0) / n;
        const double mean_c = std::accumulate(controls.begin(), controls.end(), 0.0) / n;
        double cov = 0.0;
        double var_c = 0.0;
        for (std::size_t i = 0; i < payoffs.size(); ++i) {
            const double dp = payoffs[i] - mean_p;
            const double dc = controls[i] - mean_c;
            cov += dp * dc;
            var_c += dc * dc;
        }
        if (var_c > 0.0) beta = cov / var_c;
    }

    detail::Accumulator price_acc;
    for (std::size_t i = 0; i < payoffs.size(); ++i) {
        const double adjusted = payoffs[i] - beta * (controls[i] - expected_S_T);
        price_acc.add(df * adjusted);
    }

    MCResult result;
    // Compute spent, which is twice the sample count under antithetics.
    result.paths = cfg.antithetic ? n_samples * 2 : n_samples;
    result.greeks.price = price_acc.mean();
    result.std_error = price_acc.std_error();
    result.ci_lower = result.greeks.price - 1.959963985 * result.std_error;
    result.ci_upper = result.greeks.price + 1.959963985 * result.std_error;
    result.control_variate_beta = beta;

    switch (cfg.greek_method) {
        case GreekMethod::Pathwise:
            result.greeks.delta = pathwise_delta.mean();
            result.greeks.vega = pathwise_vega.mean();
            // No pathwise gamma for this payoff; fall back to LR.
            result.greeks.gamma = lr_gamma.mean();
            break;
        case GreekMethod::LikelihoodRatio:
            result.greeks.delta = lr_delta.mean();
            result.greeks.gamma = lr_gamma.mean();
            result.greeks.vega = lr_vega.mean();
            break;
        case GreekMethod::BumpAndRevalue: {
            // Common random numbers: without them the difference of two
            // independent estimates has variance O(1/h^2).
            Config sub = cfg;
            sub.greek_method = GreekMethod::Pathwise;  // avoid recursion
            const double hS = o.S * cfg.bump_rel;
            Option up = o, down = o;
            up.S += hS;
            down.S -= hS;
            const double p_up = price(up, sub).greeks.price;
            const double p_down = price(down, sub).greeks.price;
            result.greeks.delta = (p_up - p_down) / (2.0 * hS);
            result.greeks.gamma =
                (p_up - 2.0 * result.greeks.price + p_down) / (hS * hS);

            const double hv = 1e-4;
            Option vu = o, vd = o;
            vu.sigma += hv;
            vd.sigma -= hv;
            result.greeks.vega = (price(vu, sub).greeks.price - price(vd, sub).greeks.price) /
                                 (2.0 * hv);
            break;
        }
    }

    // One-sided near expiry so T cannot go negative.
    if (cfg.compute_theta) {
        Config sub = cfg;
        sub.compute_theta = false;
        sub.greek_method = GreekMethod::Pathwise;  // cheapest; only the price is used

        const double h = std::min(1e-4, 0.25 * o.T);
        if (h > 0.0) {
            Option shorter = o;
            shorter.T = o.T - h;
            if (o.T - 2.0 * h > 0.0) {
                Option longer = o;
                longer.T = o.T + h;
                // Time to expiry runs backwards against t, hence shorter minus
                // longer.
                result.greeks.theta =
                    (price(shorter, sub).greeks.price - price(longer, sub).greeks.price) /
                    (2.0 * h);
            } else {
                result.greeks.theta =
                    (price(shorter, sub).greeks.price - result.greeks.price) / h;
            }
        }
    }
    return result;
}

/// Price at increasing path counts, for checking the 1/sqrt(n) rate.
struct ConvergencePoint {
    std::size_t paths{0};
    double price{0.0};
    double std_error{0.0};
    double abs_error{0.0};  ///< Against the closed form.
};

[[nodiscard]] inline std::vector<ConvergencePoint> convergence(
    const Option& o, std::span<const std::size_t> path_counts, Config cfg = {}) {
    const double exact = bs::price(o);
    std::vector<ConvergencePoint> out;
    out.reserve(path_counts.size());
    for (std::size_t n : path_counts) {
        cfg.paths = n;
        const auto r = price(o, cfg);
        out.push_back({r.paths, r.greeks.price, r.std_error,
                       std::abs(r.greeks.price - exact)});
    }
    return out;
}

}  // namespace op::mc
