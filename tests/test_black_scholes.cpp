// Closed-form tests, mostly against identities the formula must satisfy rather
// than against reference values from another implementation.

#include <cmath>
#include <string>

#include "op/black_scholes.hpp"
#include "testing.hpp"

using namespace op;

namespace {

Option base_call() {
    return Option{100.0, 100.0, 0.05, 0.0, 0.2, 1.0, OptionType::Call, Exercise::European};
}

}  // namespace

TEST("black-scholes: textbook ATM call") {
    // S=100, K=100, r=5%, sigma=20%, T=1 -> 10.450583572185565
    const auto o = base_call();
    testing::near(bs::price(o), 10.450583572185565, 1e-12, "ATM call price");
}

TEST("black-scholes: textbook ATM put") {
    auto o = base_call();
    o.type = OptionType::Put;
    testing::near(bs::price(o), 5.573526022256971, 1e-12, "ATM put price");
}

TEST("black-scholes: put-call parity holds across the surface") {
    // C - P = S*exp(-qT) - K*exp(-rT), model-free.
    for (double S : {50.0, 90.0, 100.0, 110.0, 200.0}) {
        for (double vol : {0.05, 0.2, 0.6, 1.5}) {
            for (double T : {0.01, 0.5, 2.0, 10.0}) {
                for (double q : {0.0, 0.03}) {
                    Option c{S, 100.0, 0.05, q, vol, T, OptionType::Call};
                    Option p = c;
                    p.type = OptionType::Put;
                    const double lhs = bs::price(c) - bs::price(p);
                    const double rhs = S * std::exp(-q * T) - 100.0 * std::exp(-0.05 * T);
                    testing::near(lhs, rhs, 1e-10, "parity");
                }
            }
        }
    }
}

TEST("black-scholes: delta parity") {
    // dC/dS - dP/dS = exp(-qT), by differentiating parity.
    for (double S : {60.0, 100.0, 140.0}) {
        for (double q : {0.0, 0.04}) {
            Option c{S, 100.0, 0.05, q, 0.25, 0.75, OptionType::Call};
            Option p = c;
            p.type = OptionType::Put;
            testing::near(bs::greeks(c).delta - bs::greeks(p).delta, std::exp(-q * 0.75),
                          1e-12, "delta parity");
        }
    }
}

TEST("black-scholes: gamma and vega are identical for calls and puts") {
    Option c{95.0, 100.0, 0.03, 0.01, 0.3, 1.5, OptionType::Call};
    Option p = c;
    p.type = OptionType::Put;
    const auto gc = bs::greeks(c);
    const auto gp = bs::greeks(p);
    testing::near(gc.gamma, gp.gamma, 1e-14, "gamma");
    testing::near(gc.vega, gp.vega, 1e-12, "vega");
    testing::near(gc.vanna, gp.vanna, 1e-12, "vanna");
    testing::near(gc.volga, gp.volga, 1e-12, "volga");
}

TEST("black-scholes: analytic Greeks match numerical differentiation") {
    // Differentiate the price numerically and check the closed forms match.
    Option o{103.0, 97.0, 0.04, 0.02, 0.28, 0.8, OptionType::Call};

    for (auto type : {OptionType::Call, OptionType::Put}) {
        o.type = type;
        const auto g = bs::greeks(o);
        const std::string tag = std::string(to_string(type)) + " ";

        {   // delta and gamma
            const double h = 1e-4 * o.S;
            Option up = o, down = o;
            up.S += h;
            down.S -= h;
            const double num_delta = (bs::price(up) - bs::price(down)) / (2 * h);
            const double num_gamma =
                (bs::price(up) - 2 * bs::price(o) + bs::price(down)) / (h * h);
            testing::near_rel(g.delta, num_delta, 1e-7, tag + "delta");
            testing::near_rel(g.gamma, num_gamma, 1e-4, tag + "gamma");
        }
        {   // vega
            const double h = 1e-5;
            Option up = o, down = o;
            up.sigma += h;
            down.sigma -= h;
            testing::near_rel(g.vega, (bs::price(up) - bs::price(down)) / (2 * h), 1e-7,
                              tag + "vega");
        }
        {   // rho
            const double h = 1e-6;
            Option up = o, down = o;
            up.r += h;
            down.r -= h;
            testing::near_rel(g.rho, (bs::price(up) - bs::price(down)) / (2 * h), 1e-6,
                              tag + "rho");
        }
        {   // theta is dV/dt, and T decreases as t increases.
            const double h = 1e-6;
            Option up = o, down = o;
            up.T -= h;
            down.T += h;
            testing::near_rel(g.theta, (bs::price(up) - bs::price(down)) / (2 * h), 1e-5,
                              tag + "theta");
        }
        {   // vanna = d(delta)/d(sigma)
            const double h = 1e-5;
            Option up = o, down = o;
            up.sigma += h;
            down.sigma -= h;
            testing::near_rel(g.vanna,
                              (bs::greeks(up).delta - bs::greeks(down).delta) / (2 * h),
                              1e-6, tag + "vanna");
        }
        {   // volga = d(vega)/d(sigma)
            const double h = 1e-5;
            Option up = o, down = o;
            up.sigma += h;
            down.sigma -= h;
            testing::near_rel(g.volga,
                              (bs::greeks(up).vega - bs::greeks(down).vega) / (2 * h),
                              1e-5, tag + "volga");
        }
    }
}

TEST("black-scholes: degenerate cases do not produce NaN") {
    // The formula divides by zero here.
    Option o = base_call();

    o.T = 0.0;
    testing::near(bs::price(o), 0.0, 1e-15, "ATM call at expiry");
    o.S = 110.0;
    testing::near(bs::price(o), 10.0, 1e-15, "ITM call at expiry");

    o = base_call();
    o.sigma = 0.0;
    // Forward is 100*exp(0.05) = 105.127, so intrinsic on the forward,
    // discounted: exp(-0.05) * (105.127 - 100).
    const double expected = std::exp(-0.05) * (100.0 * std::exp(0.05) - 100.0);
    testing::near(bs::price(o), expected, 1e-12, "zero-vol call");

    const auto g = bs::greeks(o);
    testing::check(std::isfinite(g.price) && std::isfinite(g.delta), "zero-vol greeks finite");
}

TEST("black-scholes: deep out-of-the-money prices stay non-negative") {
    // Where 0.5*(1+erf(x)) cancels and returns a negative price.
    Option o{10.0, 500.0, 0.05, 0.0, 0.1, 0.05, OptionType::Call};
    const double p = bs::price(o);
    testing::check(p >= 0.0, "deep OTM call must not be negative, got " + std::to_string(p));
    testing::check(std::isfinite(p), "deep OTM call must be finite");
}

TEST("black-scholes: price is monotone in volatility") {
    Option o = base_call();
    double prev = -1.0;
    for (double vol = 0.01; vol < 2.0; vol += 0.01) {
        o.sigma = vol;
        const double p = bs::price(o);
        testing::check(p > prev, "price must increase with volatility");
        prev = p;
    }
}

TEST("implied vol: round-trips") {
    int checked = 0;
    int skipped = 0;
    for (double S : {70.0, 100.0, 130.0}) {
        for (double vol : {0.08, 0.2, 0.45, 0.9}) {
            for (double T : {0.05, 1.0, 3.0}) {
                for (auto type : {OptionType::Call, OptionType::Put}) {
                    Option o{S, 100.0, 0.04, 0.01, vol, T, type};

                    // Where vega underflows the price is 0.0 in double
                    // precision and no unique vol exists.
                    if (!bs::vol_is_identifiable(o)) {
                        ++skipped;
                        continue;
                    }

                    const double target = bs::price(o);
                    const double recovered = bs::implied_vol(o, target);
                    testing::near(recovered, vol, 1e-6, "implied vol round-trip");
                    ++checked;
                }
            }
        }
    }
    testing::check(checked > 40,
                   "expected most cases to be identifiable, only checked " +
                       std::to_string(checked) + " (skipped " +
                       std::to_string(skipped) + ")");
}

TEST("implied vol: converges where bare Newton diverges") {
    // Deep OTM short-dated: vega ~1e-9, so an unguarded Newton step leaves
    // the domain.
    Option o{100.0, 250.0, 0.05, 0.0, 0.0, 0.02, OptionType::Call};
    o.sigma = 0.9;
    const double target = bs::price(o);
    const double recovered = bs::implied_vol(o, target);
    testing::check(recovered > 0.0, "must return a positive vol, got " +
                                        std::to_string(recovered));
    o.sigma = recovered;
    testing::near(bs::price(o), target, 1e-8, "reprice at recovered vol");
}

TEST("implied vol: rejects arbitrageable prices") {
    Option o = base_call();
    // Above S*exp(-qT).
    testing::check(bs::implied_vol(o, 150.0) < 0.0, "must reject a price above spot");
    // Below intrinsic.
    testing::check(bs::implied_vol(o, 0.0) < 0.0 || bs::implied_vol(o, 0.0) < 1e-6,
                   "must reject or return ~0 for a price below intrinsic");
}
