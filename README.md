# options-pricer

Three ways to price a European option — closed-form Black-Scholes, Monte Carlo, and a
Crank-Nicolson finite difference solver — implemented from scratch in C++20, plus the
harness that puts their Greeks side by side and measures the disagreement.

Header-only, no dependencies, 40 tests.

```
$ opricer compare -S 100 -K 100 -v 0.2 -T 1 -r 0.05 -q 0.02 --paths 500000

european call  S=100  K=100  r=0.05  q=0.02  vol=0.2  T=1

method                  price        delta        gamma         vega        theta
---------------------------------------------------------------------------------
Black-Scholes        9.227006     0.586851     0.018951    37.901158    -5.089319
MC pathwise          9.226538     0.586838     0.018805    37.827088    -5.089101
MC likelihood        9.226538     0.585404     0.018805    37.610678    -5.089101
MC bump              9.226538     0.586933     0.019855    37.896418    -5.089101
Finite diff          9.227021     0.586854     0.018951    37.901343    -5.089339

absolute error vs closed form
---------------------------------------------------------------------------------
MC pathwise          4.68e-04     1.28e-05     1.45e-04     7.41e-02     2.18e-04
MC likelihood        4.68e-04     1.45e-03     1.45e-04     2.90e-01     2.18e-04
MC bump              4.68e-04     8.23e-05     9.04e-04     4.74e-03     2.18e-04
Finite diff          1.59e-05     2.79e-06     6.42e-08     1.85e-04     2.04e-05
```

That table is the point of the project. Every method gets the price roughly right; where
they differ is in the Greeks, and the pattern of the differences is not arbitrary.

## What the comparison actually shows

**Pathwise beats likelihood ratio on delta by two orders of magnitude — and cannot do
gamma at all.** The pathwise estimator differentiates the payoff along each path, which
requires the payoff to be Lipschitz in the parameter. A call's delta has a jump at the
strike, so its derivative is a delta function that sampling cannot see. The engine does
not quietly return a bad number for pathwise gamma; it falls back to the likelihood
ratio estimator, which differentiates the density instead and works for any payoff at
the cost of variance.

**Bump-and-revalue is competitive on vega and worst on gamma.** Gamma is a second
difference, so the O(h²) truncation error and the O(ε/h²) round-off both bite. It only
works at all because the bumped runs reuse the same random numbers — with independent
draws the variance of the difference is O(1/h²) and the estimate is useless.

**Finite difference wins on every Greek by 2–4 orders of magnitude, in a fraction of the
time.** Delta, gamma and theta come out of the grid essentially free: the solver already
has the value function in a neighbourhood, so differentiating it costs nothing extra.
Theta comes straight from the PDE rather than from a second time level.

The honest summary: for a vanilla European, Monte Carlo is the wrong tool. It is here
because it is the method that survives contact with path dependence and multi-factor
models, and because having an exact answer to check against is the only way to know
whether an implementation of it is right.

## Build

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/op_tests        # 40 tests
./build/opricer compare
./build/op_bench
```

Requires a C++20 compiler. Nothing else — no Boost, no Eigen, no test framework. Drop
`include/op` into another project and it works.

## Commands

```bash
opricer price -S 100 -K 95 -v 0.25 --method fd     # one method, all Greeks
opricer compare --put -S 90 -T 0.5                 # every method side by side
opricer compare --put --american -S 90 -r 0.08     # early exercise premium
opricer converge -S 100 -K 110 -v 0.3              # error vs work
opricer iv -S 100 -K 100 -T 0.5 --price 6.89       # implied volatility
```

## Implementation notes

The things that are easy to get subtly wrong, and what this does about them.

### Normal CDF via `erfc`, not a polynomial fit

The Abramowitz-Stegun 7.1.26 approximation is accurate to 7.5e-8. That is fine for a
price and useless for a Greek: a central difference with h = 1e-4 amplifies it by 1e4,
and gamma — a second difference — by 1e8. `erfc` is correctly rounded to an ulp or two
and removes the problem.

It also behaves in the tail. Computing `N(x)` as `0.5*(1 + erf(x/√2))` cancels
catastrophically for x < -6 and can return a negative "price" for a deep out-of-the-money
option. `0.5*erfc(-x/√2)` computes the small quantity directly. There is a test
asserting `N(-10)` is accurate to 1e-12 relative, and one asserting a deep OTM call price
is never negative.

### Antithetic pairs are one sample, not two

A path and its mirror are perfectly negatively correlated. Averaging the payoff over all
2n draws and dividing the standard deviation by √(2n) understates the standard error, and
the reported 95% confidence interval then covers the true value about 80% of the time.

The engine averages each pair into a single sample before accumulating. There is a test
that runs 20 independent seeds and asserts the exact price falls inside the interval in
at least 17 of them.

### Welford, not sums of squares

With a million paths and payoffs around 10, `Σx²` and `n·mean²` agree to eight
significant figures, so their difference — the variance — keeps almost none. Welford's
recurrence does not have that cancellation.

### Rannacher startup on the PDE

Plain Crank-Nicolson applied to a kinked payoff produces oscillations that decay slowly.
They are invisible in the price and obvious in gamma, which visibly ripples near the
strike. Two fully-implicit steps at the start damp the high-frequency modes. There is a
test asserting the damped scheme's gamma error is lower on a coarse time grid.

### Cell-averaged initial condition

The strike almost never lands on a grid node. Sampling the payoff at nodes leaves an
O(dx) error that dominates gamma; integrating the payoff over each cell — analytically,
since it is piecewise exponential — removes it.

### PSOR for American exercise, not a projection afterwards

The American problem is a linear complementarity problem. Solving the linear system and
then applying `max(V, payoff)` is a different, easier and wrong problem — the constraint
has to hold during the solve. The error is small for a call and clearly visible on a deep
in-the-money put.

The boundary needs the same treatment, which is subtler: PSOR only touches interior
nodes, so a Dirichlet boundary pinned to the discounted European value leaves a deep ITM
American put worth **less than immediate exercise** at the edge of the grid. There is a
test that walks every node and asserts the value dominates intrinsic.

### Implied volatility converges in vol space

Newton on vega diverges when vega underflows, which it does for deep out-of-the-money
options — the step `diff/vega` explodes and the iterate leaves the domain. The standard
fix is a maintained bracket with bisection fallback.

The less obvious bug is the stopping rule. A test on `|price - target|` succeeds
immediately for an option worth 1e-88, because every volatility produces a price below
any absolute tolerance — so the solver returns its initial guess and reports success.
This converges on the bracket width instead, and exposes `vol_is_identifiable()` so
callers can tell the difference between "the answer is 0.2" and "there is no answer".

## Benchmarks

Apple M-series, clang 21, `-O2`. Reproduce with `./build/op_bench`.

| Operation | Time |
|---|---|
| Black-Scholes price | 43 ns |
| Black-Scholes all Greeks | 52 ns |
| Implied volatility | 367 ns |

Monte Carlo, error against the closed form:

| Paths | Time | Std error | error·√t |
|---|---|---|---|
| 10⁴ | 0.4 ms | 2.9e-02 | 0.018 |
| 10⁵ | 3.3 ms | 9.0e-03 | 0.016 |
| 10⁶ | 32 ms | 2.9e-03 | 0.016 |
| 10⁷ | 328 ms | 9.0e-04 | 0.016 |

`error·√t` is flat, which is the 1/√n rate confirmed rather than assumed.

Variance reduction at 10⁶ paths — the last column is the figure of merit, since it is
what stays constant as you buy accuracy with compute:

| Variant | Time | Std error | error·√t |
|---|---|---|---|
| plain | 57 ms | 1.38e-02 | 0.104 |
| antithetic | 31 ms | 1.03e-02 | 0.057 |
| control variate | 58 ms | 5.67e-03 | 0.043 |
| both | 32 ms | 2.85e-03 | **0.016** |

A 6.5x improvement in error per unit of compute.

Finite difference:

| Grid | Time | Abs error |
|---|---|---|
| 100 × 50 | 0.04 ms | 1.0e-03 |
| 200 × 100 | 0.10 ms | 2.5e-04 |
| 400 × 200 | 0.41 ms | 6.4e-05 |
| 800 × 400 | 1.6 ms | 1.6e-05 |
| 1600 × 800 | 6.5 ms | 4.0e-06 |

Error falls 4x per halving of dx — second order, as Crank-Nicolson should be. A 400×200
grid reaches 6e-5 in 0.4 ms; Monte Carlo needs on the order of 10⁹ paths and several
minutes for the same accuracy.

## Tests

```bash
./build/op_tests     # 40 tests
```

The assertions are mostly identities and rates rather than golden numbers, because a
golden number only proves the code still does what it did:

- **Put-call parity** across a grid of spot, vol, expiry and dividend yield. Model-free:
  any implementation that violates it is wrong regardless of what it agrees with.
- **Every analytic Greek** checked against numerical differentiation of the price
  function, including vanna and volga.
- **Convergence order**, not tolerance — the FD test asserts the observed spatial order
  is near 2, which a first-order bug fails even though it would pass a loose absolute
  check.
- **Confidence interval coverage** across 20 seeds.
- **American call with no dividend equals the European call**, which is a real test of
  the PSOR solver rather than of arithmetic.
- **Degenerate inputs**: T = 0, σ = 0, deep OTM, prices outside the no-arbitrage bounds.

Build with `-DOP_SANITIZE=ON` to run under ASan and UBSan.

## Layout

```
include/op/
├── math.hpp                normal CDF/PDF/quantile, tridiagonal solver
├── option.hpp              Option, Greeks, MCResult
├── black_scholes.hpp       closed form, all Greeks, implied vol
├── monte_carlo.hpp         GBM simulation, variance reduction, 3 Greek estimators
└── finite_difference.hpp   Crank-Nicolson / Rannacher, PSOR for American
src/cli.cpp                 opricer
tests/                      40 tests + a ~100-line harness
bench/bench.cpp
docs/methodology.md         the derivations
```

## Not implemented

Stated so the scope is clear:

- **Longstaff-Schwartz.** American options go through the PDE solver. LSM is the right
  answer in higher dimensions, where a grid does not fit.
- **Stochastic volatility.** GBM only, so no smile.
- **Quasi-Monte Carlo.** The Sobol sequence plus Brownian bridge construction would beat
  the 1/√n rate. `norm_inv_cdf` is refined to full double precision specifically so it
  would not be the bottleneck if added.
- **Path-dependent payoffs.** The MC engine jumps straight to expiry rather than stepping
  a path, which is exact for a vanilla and unusable for a barrier or an Asian.

## License

MIT
