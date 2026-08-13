#pragma once

// Closed-form Black-Scholes-Merton with dividend yield.

#include <algorithm>
#include <cmath>

#include "op/math.hpp"
#include "op/option.hpp"

namespace op::bs {

struct D {
    double d1{0.0};
    double d2{0.0};
    double sqrt_T{0.0};
    double df_r{1.0};  ///< exp(-rT), discount factor
    double df_q{1.0};  ///< exp(-qT), dividend factor
};

[[nodiscard]] inline D compute_d(const Option& o) noexcept {
    D d;
    d.sqrt_T = std::sqrt(o.T);
    d.df_r = std::exp(-o.r * o.T);
    d.df_q = std::exp(-o.q * o.T);
    const double vol_sqrt_T = o.sigma * d.sqrt_T;
    if (vol_sqrt_T <= 0.0) {
        // Zero variance: d1/d2 are +/- infinity by the sign of fwd - K.
        const double fwd = o.S * std::exp((o.r - o.q) * o.T);
        const double sign = fwd > o.K ? 1.0 : (fwd < o.K ? -1.0 : 0.0);
        d.d1 = sign * std::numeric_limits<double>::infinity();
        d.d2 = d.d1;
        return d;
    }
    d.d1 = (std::log(o.S / o.K) + (o.r - o.q + 0.5 * o.sigma * o.sigma) * o.T) / vol_sqrt_T;
    d.d2 = d.d1 - vol_sqrt_T;
    return d;
}

/// Discounted intrinsic value on the forward: the sigma -> 0 and T -> 0 limit.
[[nodiscard]] inline double deterministic_price(const Option& o) noexcept {
    const double fwd = o.S * std::exp((o.r - o.q) * o.T);
    const double df = std::exp(-o.r * o.T);
    return df * (o.type == OptionType::Call ? std::max(fwd - o.K, 0.0)
                                            : std::max(o.K - fwd, 0.0));
}

[[nodiscard]] inline double price(const Option& o) {
    o.validate();
    if (o.T <= 0.0) return o.payoff(o.S);
    if (o.sigma <= 0.0) return deterministic_price(o);

    const D d = compute_d(o);
    if (o.type == OptionType::Call) {
        return o.S * d.df_q * norm_cdf(d.d1) - o.K * d.df_r * norm_cdf(d.d2);
    }
    return o.K * d.df_r * norm_cdf(-d.d2) - o.S * d.df_q * norm_cdf(-d.d1);
}

/// All Greeks analytically.
[[nodiscard]] inline Greeks greeks(const Option& o) {
    o.validate();
    Greeks g;

    if (o.T <= 0.0 || o.sigma <= 0.0) {
        // Intrinsic price and the one-sided delta limit; the second-order
        // Greeks are zero away from the strike and undefined at it.
        g.price = o.T <= 0.0 ? o.payoff(o.S) : deterministic_price(o);
        const double fwd = o.S * std::exp((o.r - o.q) * o.T);
        const bool itm = o.type == OptionType::Call ? fwd > o.K : fwd < o.K;
        g.delta = itm ? (o.type == OptionType::Call ? std::exp(-o.q * o.T)
                                                    : -std::exp(-o.q * o.T))
                      : 0.0;
        return g;
    }

    const D d = compute_d(o);
    const double pdf_d1 = norm_pdf(d.d1);
    const double vol_sqrt_T = o.sigma * d.sqrt_T;

    g.price = price(o);

    // Identical for calls and puts: the two differ by a forward, which is
    // linear in S and independent of sigma.
    g.gamma = d.df_q * pdf_d1 / (o.S * vol_sqrt_T);
    g.vega = o.S * d.df_q * pdf_d1 * d.sqrt_T;
    g.vanna = -d.df_q * pdf_d1 * d.d2 / o.sigma;
    g.volga = g.vega * d.d1 * d.d2 / o.sigma;

    if (o.type == OptionType::Call) {
        const double Nd1 = norm_cdf(d.d1);
        const double Nd2 = norm_cdf(d.d2);
        g.delta = d.df_q * Nd1;
        g.theta = -o.S * d.df_q * pdf_d1 * o.sigma / (2.0 * d.sqrt_T)
                  - o.r * o.K * d.df_r * Nd2
                  + o.q * o.S * d.df_q * Nd1;
        g.rho = o.K * o.T * d.df_r * Nd2;
    } else {
        const double Nmd1 = norm_cdf(-d.d1);
        const double Nmd2 = norm_cdf(-d.d2);
        g.delta = -d.df_q * Nmd1;
        g.theta = -o.S * d.df_q * pdf_d1 * o.sigma / (2.0 * d.sqrt_T)
                  + o.r * o.K * d.df_r * Nmd2
                  - o.q * o.S * d.df_q * Nmd1;
        g.rho = -o.K * o.T * d.df_r * Nmd2;
    }
    return g;
}

/// Whether implied vol is recoverable from the price.
///
/// When vega underflows, many volatilities give the same double-precision price
/// and there is no unique answer. `vol_guess` is where vega is evaluated;
/// 0 means the option's own sigma, falling back to 0.5.
[[nodiscard]] inline bool vol_is_identifiable(const Option& o, double vol_guess = 0.0,
                                              double min_vega = 1e-8) {
    if (o.T <= 0.0) return false;
    Option probe = o;
    probe.sigma = vol_guess > 0.0 ? vol_guess : (o.sigma > 0.0 ? o.sigma : 0.5);
    const D d = compute_d(probe);
    const double vega = probe.S * std::exp(-probe.q * probe.T) * norm_pdf(d.d1) *
                        std::sqrt(probe.T);
    return vega > min_vega;
}

/// Implied volatility from a market price.
///
/// Newton on vega with a bisection fallback, converging on the bracket width
/// rather than the price residual. Bare Newton diverges where vega underflows,
/// and a |price - target| stopping rule returns the initial guess for a deep
/// OTM option whose price is below tolerance at every volatility.
///
/// Returns a negative value if the price violates the no-arbitrage bounds.
[[nodiscard]] inline double implied_vol(Option o, double market_price,
                                        double tol = 1e-12, int max_iter = 200) {
    o.validate();
    if (o.T <= 0.0) return -1.0;

    // No-arbitrage bounds: outside these there is no solution.
    const double df_r = std::exp(-o.r * o.T);
    const double df_q = std::exp(-o.q * o.T);
    const double lower_bound = o.type == OptionType::Call
                                   ? std::max(o.S * df_q - o.K * df_r, 0.0)
                                   : std::max(o.K * df_r - o.S * df_q, 0.0);
    const double upper_bound = o.type == OptionType::Call ? o.S * df_q : o.K * df_r;
    if (market_price < lower_bound - 1e-12 || market_price > upper_bound + 1e-12) {
        return -1.0;
    }

    double lo = 1e-9;
    double hi = 5.0;
    // Widen if 500% is not enough, which happens near the upper bound.
    o.sigma = hi;
    while (price(o) < market_price && hi < 100.0) {
        hi *= 2.0;
        o.sigma = hi;
    }

    double vol = 0.5 * (lo + hi);
    for (int i = 0; i < max_iter; ++i) {
        o.sigma = vol;
        const double p = price(o);
        const double diff = p - market_price;

        // Price is monotone in vol, so the residual sign brackets the root.
        if (diff > 0.0) hi = vol; else lo = vol;

        if (hi - lo < tol) break;

        const D d = compute_d(o);
        const double vega = o.S * df_q * norm_pdf(d.d1) * std::sqrt(o.T);

        double next = std::numeric_limits<double>::quiet_NaN();
        if (vega > 1e-14) next = vol - diff / vega;
        // Bisect when Newton leaves the bracket.
        if (!std::isfinite(next) || !(next > lo && next < hi)) {
            next = 0.5 * (lo + hi);
        }
        vol = next;
    }
    return 0.5 * (lo + hi);
}

}  // namespace op::bs
