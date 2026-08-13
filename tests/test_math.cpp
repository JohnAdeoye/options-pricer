#include <cmath>
#include <string>
#include <vector>

#include "op/math.hpp"
#include "testing.hpp"

using namespace op;

TEST("norm_cdf: known values") {
    testing::near(norm_cdf(0.0), 0.5, 1e-15, "N(0)");
    testing::near(norm_cdf(1.0), 0.8413447460685429, 1e-15, "N(1)");
    testing::near(norm_cdf(-1.0), 0.15865525393145705, 1e-15, "N(-1)");
    testing::near(norm_cdf(1.96), 0.9750021048517795, 1e-15, "N(1.96)");
}

TEST("norm_cdf: symmetry to full precision") {
    // Exact. A polynomial fit satisfies this only to about 7e-8.
    for (double x = -8.0; x <= 8.0; x += 0.013) {
        testing::near(norm_cdf(x) + norm_cdf(-x), 1.0, 1e-15, "symmetry at " + std::to_string(x));
    }
}

TEST("norm_cdf: far tail keeps relative accuracy") {
    // 0.5*(1+erf(-10/sqrt2)) cancels to zero here; erfc does not.
    testing::near_rel(norm_cdf(-10.0), 7.619853024160526e-24, 1e-12, "N(-10)");
    testing::near_rel(norm_cdf(-20.0), 2.753624e-89, 1e-5, "N(-20)");

    // Beyond about -38 the result underflows to zero, which is a property of
    // the format rather than of this implementation.
    testing::check(norm_cdf(-36.0) > 0.0, "N(-36) should still be representable");
    testing::check(norm_cdf(-36.0) < 1e-280, "N(-36) should be very small");
}

TEST("norm_inv_cdf: inverts norm_cdf") {
    // Past |x| ~ 5.5 the limit is the spacing of doubles near 1, not the
    // algorithm: dx = dp / pdf(x) ~ 1.7e-9 at x = 5.52.
    for (double x = -5.0; x <= 5.0; x += 0.01) {
        const double p = norm_cdf(x);
        if (p <= 0.0 || p >= 1.0) continue;
        testing::near(norm_inv_cdf(p), x, 1e-10, "round-trip at " + std::to_string(x));
    }

    // Full relative precision in p space, including the far tail.
    for (double logp = -1.0; logp >= -30.0; logp -= 0.25) {
        const double p = std::pow(10.0, logp);
        testing::near_rel(norm_cdf(norm_inv_cdf(p)), p, 1e-11,
                          "p-space round-trip at 1e" + std::to_string(logp));
    }
}

TEST("norm_inv_cdf: known quantiles") {
    testing::near(norm_inv_cdf(0.5), 0.0, 1e-15, "median");
    testing::near(norm_inv_cdf(0.975), 1.959963984540054, 1e-11, "97.5th percentile");
    testing::near(norm_inv_cdf(0.025), -1.959963984540054, 1e-11, "2.5th percentile");
    testing::near(norm_inv_cdf(0.001), -3.090232306167813, 1e-10, "0.1th percentile");
}

TEST("norm_pdf: integrates to one") {
    // Simpson's rule over [-10, 10]; checks the normalising constant.
    const int n = 20000;
    const double a = -10.0, b = 10.0;
    const double h = (b - a) / n;
    double sum = norm_pdf(a) + norm_pdf(b);
    for (int i = 1; i < n; ++i) {
        sum += norm_pdf(a + i * h) * (i % 2 == 0 ? 2.0 : 4.0);
    }
    testing::near(sum * h / 3.0, 1.0, 1e-12, "integral of the density");
}

TEST("solve_tridiagonal: solves a known system") {
    // Diagonally dominant, known solution.
    const std::vector<double> lower{0.0, 1.0, 1.0, 1.0};
    const std::vector<double> diag{4.0, 4.0, 4.0, 4.0};
    const std::vector<double> upper{1.0, 1.0, 1.0, 0.0};
    const std::vector<double> x_true{1.0, 2.0, 3.0, 4.0};

    // Build the right-hand side by multiplying through.
    std::vector<double> rhs(4);
    for (std::size_t i = 0; i < 4; ++i) {
        rhs[i] = diag[i] * x_true[i];
        if (i > 0) rhs[i] += lower[i] * x_true[i - 1];
        if (i + 1 < 4) rhs[i] += upper[i] * x_true[i + 1];
    }

    std::vector<double> out(4);
    solve_tridiagonal(lower, diag, upper, rhs, out);
    for (std::size_t i = 0; i < 4; ++i) {
        testing::near(out[i], x_true[i], 1e-13, "solution component " + std::to_string(i));
    }
}

TEST("solve_tridiagonal: rejects mismatched sizes") {
    const std::vector<double> a{1.0, 1.0};
    const std::vector<double> b{1.0};
    std::vector<double> out{0.0, 0.0};
    bool threw = false;
    try {
        solve_tridiagonal(a, a, a, b, out);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    testing::check(threw, "mismatched band sizes must throw");
}
