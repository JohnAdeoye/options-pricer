#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace op {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kInvSqrt2Pi = 0.39894228040143267794;
inline constexpr double kSqrt2 = 1.41421356237309504880;

[[nodiscard]] inline double norm_pdf(double x) noexcept {
    return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

/// Standard normal CDF.
///
/// Uses erfc rather than a polynomial approximation: the usual Abramowitz-Stegun
/// fit is accurate to ~7.5e-8, which a central difference amplifies by 1e4 and a
/// second difference by 1e8. The erfc form also avoids the cancellation in
/// 0.5*(1+erf(x)) for x < -6.
[[nodiscard]] inline double norm_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * (1.0 / kSqrt2));
}

/// Inverse standard normal CDF.
///
/// Acklam's rational approximation (~1.15e-9 relative) plus one Halley step,
/// giving full double precision.
[[nodiscard]] inline double norm_inv_cdf(double p) noexcept {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();

    static constexpr double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
                                   -2.759285104469687e+02, 1.383577518672690e+02,
                                   -3.066479806614716e+01, 2.506628277459239e+00};
    static constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
                                   -1.556989798598866e+02, 6.680131188771972e+01,
                                   -1.328068155288572e+01};
    static constexpr double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
                                   -2.400758277161838e+00, -2.549732539343734e+00,
                                   4.374664141464968e+00,  2.938163982698783e+00};
    static constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
                                   2.445134137142996e+00, 3.754408661907416e+00};

    constexpr double p_low = 0.02425;
    constexpr double p_high = 1.0 - p_low;

    double x = 0.0;
    if (p < p_low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= p_high) {
        const double q = p - 0.5;
        const double r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    } else {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }

    const double e = 0.5 * std::erfc(-x / kSqrt2) - p;
    const double u = e * kSqrt2 * std::sqrt(kPi) * std::exp(0.5 * x * x);
    x -= u / (1.0 + 0.5 * x * u);
    return x;
}

/// Thomas algorithm for a tridiagonal system. O(n), no pivoting.
///
/// Unpivoted Thomas is stable only for diagonally dominant systems, which is
/// what finite_difference.hpp produces. It will silently return garbage
/// otherwise.
inline void solve_tridiagonal(std::span<const double> lower, std::span<const double> diag,
                              std::span<const double> upper, std::span<const double> rhs,
                              std::span<double> out) {
    const std::size_t n = diag.size();
    if (lower.size() != n || upper.size() != n || rhs.size() != n || out.size() != n) {
        throw std::invalid_argument("solve_tridiagonal: mismatched band sizes");
    }
    if (n == 0) return;

    thread_local std::vector<double> c_star;
    thread_local std::vector<double> d_star;
    c_star.assign(n, 0.0);
    d_star.assign(n, 0.0);

    if (diag[0] == 0.0) throw std::runtime_error("solve_tridiagonal: zero pivot at row 0");
    c_star[0] = upper[0] / diag[0];
    d_star[0] = rhs[0] / diag[0];

    for (std::size_t i = 1; i < n; ++i) {
        const double m = diag[i] - lower[i] * c_star[i - 1];
        if (m == 0.0) throw std::runtime_error("solve_tridiagonal: zero pivot");
        c_star[i] = upper[i] / m;
        d_star[i] = (rhs[i] - lower[i] * d_star[i - 1]) / m;
    }

    out[n - 1] = d_star[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) {
        out[i] = d_star[i] - c_star[i] * out[i + 1];
    }
}

}  // namespace op
