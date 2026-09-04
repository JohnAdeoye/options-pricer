// Finite difference tests: convergence order and the American early-exercise
// premium.

#include <cmath>
#include <string>
#include <vector>

#include "op/black_scholes.hpp"
#include "op/finite_difference.hpp"
#include "testing.hpp"

using namespace op;

namespace {

Option base() {
    return Option{100.0, 100.0, 0.05, 0.02, 0.2, 1.0, OptionType::Call, Exercise::European};
}

}  // namespace

TEST("finite difference: European price matches the closed form") {
    for (auto type : {OptionType::Call, OptionType::Put}) {
        for (double S : {80.0, 100.0, 120.0}) {
            auto o = base();
            o.type = type;
            o.S = S;
            fd::Config cfg;
            cfg.space_steps = 1200;
            cfg.time_steps = 600;
            const auto sol = fd::solve(o, cfg);
            testing::near_rel(sol.greeks.price, bs::price(o), 1e-4,
                              std::string(to_string(type)) + " price at S=" +
                                  std::to_string(S));
        }
    }
}

TEST("finite difference: grid Greeks match the closed form") {
    const auto o = base();
    const auto exact = bs::greeks(o);
    fd::Config cfg;
    cfg.space_steps = 1600;
    cfg.time_steps = 800;
    const auto sol = fd::solve(o, cfg);

    testing::near_rel(sol.greeks.delta, exact.delta, 1e-4, "delta");
    testing::near_rel(sol.greeks.gamma, exact.gamma, 1e-3, "gamma");
    testing::near_rel(sol.greeks.theta, exact.theta, 1e-3, "theta");
}

TEST("finite difference: vega and rho from bumped solves") {
    const auto o = base();
    const auto exact = bs::greeks(o);
    fd::Config cfg;
    cfg.space_steps = 800;
    cfg.time_steps = 400;
    const auto g = fd::greeks(o, cfg);
    testing::near_rel(g.vega, exact.vega, 1e-3, "vega");
    testing::near_rel(g.rho, exact.rho, 1e-3, "rho");
}

TEST("finite difference: Crank-Nicolson is second order in space") {
    // Halving dx should quarter the error. A first-order bug still passes a
    // loose absolute tolerance, so check the order instead.
    const auto o = base();
    const double exact = bs::price(o);

    std::vector<double> errors;
    for (std::size_t n : {200u, 400u, 800u, 1600u}) {
        fd::Config cfg;
        cfg.space_steps = n;
        cfg.time_steps = 2000;   // time error held negligible
        errors.push_back(std::abs(fd::solve(o, cfg).greeks.price - exact));
    }

    for (std::size_t i = 1; i < errors.size(); ++i) {
        if (errors[i] < 1e-11) continue;   // at the noise floor, ratio is meaningless
        const double order = std::log2(errors[i - 1] / errors[i]);
        testing::check(order > 1.5,
                       "observed spatial order " + std::to_string(order) +
                           " should be near 2");
    }
}

TEST("finite difference: Rannacher damping beats plain Crank-Nicolson on gamma") {
    // Plain CN oscillates on a kinked payoff: invisible in the price, obvious
    // in gamma. Coarse time grid, where the effect is pronounced.
    const auto o = base();
    const double exact_gamma = bs::greeks(o).gamma;

    fd::Config cn;
    cn.space_steps = 800;
    cn.time_steps = 25;
    cn.scheme = fd::Scheme::CrankNicolson;
    cn.smooth_payoff = false;   // isolate the scheme, not the initial condition

    fd::Config rann = cn;
    rann.scheme = fd::Scheme::Rannacher;

    const double err_cn = std::abs(fd::solve(o, cn).greeks.gamma - exact_gamma);
    const double err_rann = std::abs(fd::solve(o, rann).greeks.gamma - exact_gamma);

    testing::check(err_rann < err_cn,
                   "Rannacher gamma error " + std::to_string(err_rann) +
                       " should be below plain CN " + std::to_string(err_cn));
}

TEST("finite difference: payoff smoothing improves accuracy") {
    const auto o = base();
    const double exact = bs::price(o);

    fd::Config rough;
    rough.space_steps = 200;
    rough.time_steps = 200;
    rough.smooth_payoff = false;

    fd::Config smooth = rough;
    smooth.smooth_payoff = true;

    const double err_rough = std::abs(fd::solve(o, rough).greeks.price - exact);
    const double err_smooth = std::abs(fd::solve(o, smooth).greeks.price - exact);
    testing::check(err_smooth <= err_rough,
                   "cell-averaged payoff error " + std::to_string(err_smooth) +
                       " should not exceed sampled " + std::to_string(err_rough));
}

TEST("finite difference: American call with no dividend equals European") {
    // Early exercise is never optimal without dividends, so the two prices
    // must coincide. Tests the PSOR constraint handling.
    Option o = base();
    o.q = 0.0;
    o.type = OptionType::Call;

    fd::Config cfg;
    cfg.space_steps = 800;
    cfg.time_steps = 400;

    Option amer = o;
    amer.exercise = Exercise::American;

    const double euro = fd::solve(o, cfg).greeks.price;
    const double american = fd::solve(amer, cfg).greeks.price;

    testing::near_rel(american, euro, 1e-4, "American call = European call when q=0");
}

TEST("finite difference: American put carries an early exercise premium") {
    Option o = base();
    o.type = OptionType::Put;
    o.S = 90.0;      // in the money, where early exercise has value
    o.r = 0.08;      // a high rate makes the premium unmistakable
    o.q = 0.0;

    fd::Config cfg;
    cfg.space_steps = 800;
    cfg.time_steps = 400;

    Option amer = o;
    amer.exercise = Exercise::American;

    const double euro = fd::solve(o, cfg).greeks.price;
    const double american = fd::solve(amer, cfg).greeks.price;

    testing::check(american > euro,
                   "American put " + std::to_string(american) +
                       " must exceed European " + std::to_string(euro));
    // Never worth less than immediate exercise.
    testing::check(american >= o.payoff(o.S) - 1e-8,
                   "American put must be at least its intrinsic value");
}

TEST("finite difference: American value dominates intrinsic everywhere on the grid") {
    Option o = base();
    o.type = OptionType::Put;
    o.exercise = Exercise::American;
    o.r = 0.08;

    fd::Config cfg;
    cfg.space_steps = 600;
    cfg.time_steps = 300;
    const auto sol = fd::solve(o, cfg);

    for (std::size_t i = 0; i < sol.spots.size(); ++i) {
        const double intrinsic = o.payoff(sol.spots[i]);
        testing::check(sol.values[i] >= intrinsic - 1e-6,
                       "value " + std::to_string(sol.values[i]) +
                           " below intrinsic " + std::to_string(intrinsic) +
                           " at S=" + std::to_string(sol.spots[i]));
    }
}

TEST("finite difference: rejects degenerate inputs") {
    Option o = base();
    o.sigma = 0.0;
    bool threw = false;
    try {
        (void)fd::solve(o);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    testing::check(threw, "zero volatility must be rejected, not silently divided by");
}

// A q=0 call is never exercised early, so PSOR solves the same system as the
// linear path and must return the same price. Narrow grids are included: a
// boundary applied twice only reaches the spot when the edge is close.
TEST("finite difference: American solve agrees with European when exercise never binds") {
    for (double num_std : {2.5, 3.0, 4.0, 6.0}) {
        Option o = base();
        o.q = 0.0;
        o.type = OptionType::Call;

        fd::Config cfg;
        cfg.space_steps = 400;
        cfg.time_steps = 200;
        cfg.num_std = num_std;

        o.exercise = Exercise::European;
        const double european = fd::solve(o, cfg).greeks.price;
        o.exercise = Exercise::American;
        const double american = fd::solve(o, cfg).greeks.price;

        // Only PSOR's own convergence tolerance should separate them.
        testing::check(std::abs(american - european) < 1e-6,
                       "American/European disagree by " +
                           std::to_string(std::abs(american - european)) +
                           " at num_std=" + std::to_string(num_std) +
                           " (boundary applied twice?)");
    }
}
