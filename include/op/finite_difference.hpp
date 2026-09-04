#pragma once

// Black-Scholes PDE on a log-spot grid.
//
// Three departures from the textbook scheme: Rannacher startup (two implicit
// steps to damp the oscillation Crank-Nicolson produces on a kinked payoff),
// a cell-averaged initial condition, and theta taken from the PDE rather than
// from a second time level.
//
// Log space makes the diffusion coefficient constant and the operator
// diagonally dominant for any sensible dx.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "op/math.hpp"
#include "op/option.hpp"

namespace op::fd {

enum class Scheme {
    Implicit,        ///< Fully implicit (backward Euler). First order in time, unconditionally stable.
    CrankNicolson,   ///< Second order in time. Oscillates on non-smooth payoffs unless damped.
    Rannacher,       ///< Crank-Nicolson with two implicit startup steps. The default, and the right one.
};

struct Config {
    std::size_t space_steps{800};
    std::size_t time_steps{400};
    /// Half-width in standard deviations. Below about 4, boundary truncation
    /// starts to dominate the discretisation error.
    double num_std{6.0};
    Scheme scheme{Scheme::Rannacher};
    /// Average the payoff over each cell instead of sampling it at the node.
    bool smooth_payoff{true};
    /// PSOR parameters, American exercise only.
    double psor_omega{1.2};
    double psor_tol{1e-10};
    int psor_max_iter{5000};
};

struct Solution {
    std::vector<double> spots;   ///< Grid in spot space.
    std::vector<double> values;  ///< Option value at t = 0.
    Greeks greeks;               ///< Evaluated at the option's spot.
    std::size_t spot_index{0};   ///< Index of that spot in the grid.
};

namespace detail {

/// Payoff averaged over the cell, integrated analytically.
[[nodiscard]] inline double averaged_payoff(const Option& o, double x, double dx) {
    const double lo = x - 0.5 * dx;
    const double hi = x + 0.5 * dx;
    const double xk = std::log(o.K);

    // Cell entirely on one side of the strike: no averaging needed.
    if (o.type == OptionType::Call) {
        if (hi <= xk) return 0.0;
        const double a = std::max(lo, xk);
        // (1/dx) * int_a^hi (e^y - K) dy
        return ((std::exp(hi) - std::exp(a)) - o.K * (hi - a)) / dx;
    }
    if (lo >= xk) return 0.0;
    const double b = std::min(hi, xk);
    // (1/dx) * int_lo^b (K - e^y) dy
    return (o.K * (b - lo) - (std::exp(b) - std::exp(lo))) / dx;
}

/// Dirichlet boundary values at remaining time tau.
///
/// American exercise needs the max with intrinsic: PSOR only enforces
/// V >= intrinsic on interior nodes, so a European boundary leaves a deep ITM
/// put below its exercise value at the grid edge.
[[nodiscard]] inline double boundary_value(const Option& o, double spot, double tau) {
    const double df_r = std::exp(-o.r * tau);
    const double df_q = std::exp(-o.q * tau);

    const double european = o.type == OptionType::Call
                                ? std::max(spot * df_q - o.K * df_r, 0.0)
                                : std::max(o.K * df_r - spot * df_q, 0.0);

    if (o.exercise == Exercise::European) return european;
    return std::max(european, o.payoff(spot));
}

}  // namespace detail

/// Solve the PDE and return the grid, the value function and the Greeks.
[[nodiscard]] inline Solution solve(const Option& o, const Config& cfg = {}) {
    o.validate();
    if (cfg.space_steps < 4 || cfg.time_steps < 1) {
        throw std::invalid_argument("finite difference grid is too coarse");
    }
    if (o.T <= 0.0 || o.sigma <= 0.0) {
        throw std::invalid_argument(
            "finite difference needs positive time and volatility; use the closed "
            "form for the degenerate cases");
    }

    const std::size_t N = cfg.space_steps;   // interior + 2 boundary nodes = N + 1
    const std::size_t M = cfg.time_steps;

    // Centred on ln(S) so the spot lands on a node, where the Greeks are
    // wanted.
    const double x_center = std::log(o.S);
    const double half_width = cfg.num_std * o.sigma * std::sqrt(o.T);
    const double x_min = x_center - half_width;
    const double x_max = x_center + half_width;

    // Force an odd node count so the centre node is exactly x_center.
    const std::size_t n_nodes = (N % 2 == 0) ? N + 1 : N;
    const double dx = (x_max - x_min) / static_cast<double>(n_nodes - 1);
    const std::size_t center_idx = (n_nodes - 1) / 2;
    const double dt = o.T / static_cast<double>(M);

    std::vector<double> x(n_nodes);
    std::vector<double> spots(n_nodes);
    for (std::size_t i = 0; i < n_nodes; ++i) {
        x[i] = x_min + static_cast<double>(i) * dx;
        spots[i] = std::exp(x[i]);
    }

    // --- Terminal condition -------------------------------------------------
    std::vector<double> V(n_nodes);
    for (std::size_t i = 0; i < n_nodes; ++i) {
        V[i] = cfg.smooth_payoff ? detail::averaged_payoff(o, x[i], dx) : o.payoff(spots[i]);
    }

    // Exercise value, needed every step for American options.
    std::vector<double> exercise(n_nodes);
    for (std::size_t i = 0; i < n_nodes; ++i) exercise[i] = o.payoff(spots[i]);

    // --- Operator -----------------------------------------------------------
    // L V = a*V_xx + b*V_x - r*V, discretised with central differences.
    const double a = 0.5 * o.sigma * o.sigma;
    const double b = o.r - o.q - 0.5 * o.sigma * o.sigma;
    const double inv_dx2 = 1.0 / (dx * dx);
    const double inv_2dx = 1.0 / (2.0 * dx);

    const double L_lower = a * inv_dx2 - b * inv_2dx;
    const double L_diag = -2.0 * a * inv_dx2 - o.r;
    const double L_upper = a * inv_dx2 + b * inv_2dx;

    // Interior system: nodes 1 .. n_nodes-2.
    const std::size_t n_int = n_nodes - 2;
    std::vector<double> lower(n_int), diag(n_int), upper(n_int), rhs(n_int), sol(n_int);

    // --- Time stepping ------------------------------------------------------
    for (std::size_t step = 0; step < M; ++step) {
        // Two implicit steps to damp the CN oscillation.
        double theta = 0.5;
        if (cfg.scheme == Scheme::Implicit) {
            theta = 1.0;
        } else if (cfg.scheme == Scheme::Rannacher && step < 2) {
            theta = 1.0;
        }

        const double tau_new = static_cast<double>(step + 1) * dt;

        const double bv_low = detail::boundary_value(o, spots.front(), tau_new);
        const double bv_high = detail::boundary_value(o, spots.back(), tau_new);

        for (std::size_t k = 0; k < n_int; ++k) {
            const std::size_t i = k + 1;
            lower[k] = -dt * theta * L_lower;
            diag[k] = 1.0 - dt * theta * L_diag;
            upper[k] = -dt * theta * L_upper;

            const double explicit_part =
                V[i] + dt * (1.0 - theta) *
                           (L_lower * V[i - 1] + L_diag * V[i] + L_upper * V[i + 1]);
            rhs[k] = explicit_part;
        }
        // Dirichlet contributions move to the right-hand side.
        rhs.front() += dt * theta * L_lower * bv_low;
        rhs.back() += dt * theta * L_upper * bv_high;

        if (o.exercise == Exercise::European) {
            solve_tridiagonal(lower, diag, upper, rhs, sol);
            for (std::size_t k = 0; k < n_int; ++k) V[k + 1] = sol[k];
        } else {
            // Projected SOR. The American problem is a linear complementarity
            // problem: applying max(V, payoff) after the solve is a different
            // problem, and the error is visible on a deep put.
            for (int iter = 0; iter < cfg.psor_max_iter; ++iter) {
                double residual = 0.0;
                for (std::size_t k = 0; k < n_int; ++k) {
                    // Edge rows carry no neighbour term: rhs already holds their
                    // Dirichlet contribution.
                    const double left = (k == 0) ? 0.0 : V[k];          // V[k-1+1]
                    const double right = (k == n_int - 1) ? 0.0 : V[k + 2];
                    const double gauss_seidel =
                        (rhs[k] - lower[k] * left - upper[k] * right) / diag[k];
                    double next = V[k + 1] + cfg.psor_omega * (gauss_seidel - V[k + 1]);
                    next = std::max(next, exercise[k + 1]);
                    residual = std::max(residual, std::abs(next - V[k + 1]));
                    V[k + 1] = next;
                }
                if (residual < cfg.psor_tol) break;
            }
        }

        V.front() = bv_low;
        V.back() = bv_high;
    }

    // --- Greeks -------------------------------------------------------------
    Solution out;
    out.spots = std::move(spots);
    out.values = V;
    out.spot_index = center_idx;

    const std::size_t i = center_idx;
    const double S = out.spots[i];
    out.greeks.price = V[i];

    // V_S = V_x / S, V_SS = (V_xx - V_x) / S^2.
    const double V_x = (V[i + 1] - V[i - 1]) * inv_2dx;
    const double V_xx = (V[i + 1] - 2.0 * V[i] + V[i - 1]) * inv_dx2;
    out.greeks.delta = V_x / S;
    out.greeks.gamma = (V_xx - V_x) / (S * S);

    // V_t = rV - a*V_xx - b*V_x, exact from the PDE.
    out.greeks.theta = o.r * V[i] - a * V_xx - b * V_x;

    return out;
}

/// Convenience wrapper returning only the Greeks.
[[nodiscard]] inline Greeks greeks(const Option& o, const Config& cfg = {}) {
    Greeks g = solve(o, cfg).greeks;

    // Vega and rho are sensitivities to parameters of the operator, not to
    // state variables, so they need bumped re-solves rather than the grid.
    constexpr double h_vol = 1e-3;
    Option vu = o, vd = o;
    vu.sigma += h_vol;
    vd.sigma -= h_vol;
    g.vega = (solve(vu, cfg).greeks.price - solve(vd, cfg).greeks.price) / (2.0 * h_vol);

    constexpr double h_r = 1e-4;
    Option ru = o, rd = o;
    ru.r += h_r;
    rd.r -= h_r;
    g.rho = (solve(ru, cfg).greeks.price - solve(rd, cfg).greeks.price) / (2.0 * h_r);

    return g;
}

}  // namespace op::fd
