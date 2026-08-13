# Methodology

Derivations for what the code does, at the level of detail needed to check it.

## 1. The model

Under the risk-neutral measure the underlying follows

    dS_t = (r - q) S_t dt + sigma S_t dW_t

with constant `r`, `q` and `sigma`. Integrating exactly (Ito on `ln S`):

    S_T = S_0 exp( (r - q - sigma^2/2) T + sigma W_T ),   W_T ~ N(0, T)

That the SDE has a closed-form solution is why the Monte Carlo engine samples `S_T`
directly instead of stepping a path. For a vanilla there is **no discretisation error at
all** — only sampling error. A Euler scheme would add bias for nothing. It also means the
engine cannot price a barrier or an Asian, which need the path.

## 2. Black-Scholes-Merton

With `d1 = [ln(S/K) + (r - q + sigma^2/2)T] / (sigma sqrt(T))` and `d2 = d1 - sigma sqrt(T)`:

    C = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    P = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)

Carrying `q` explicitly means the same code prices equity index options (`q` = dividend
yield) and FX options (`q` = foreign rate — the Garman-Kohlhagen case) with no second
implementation.

### Greeks

| Greek | Call | Put |
|---|---|---|
| Delta | `e^{-qT} N(d1)` | `-e^{-qT} N(-d1)` |
| Gamma | `e^{-qT} n(d1) / (S sigma sqrt(T))` | same |
| Vega | `S e^{-qT} n(d1) sqrt(T)` | same |
| Theta | `-S e^{-qT} n(d1) sigma / (2 sqrt(T)) - rK e^{-rT} N(d2) + qS e^{-qT} N(d1)` | `... + rK e^{-rT} N(-d2) - qS e^{-qT} N(-d1)` |
| Rho | `KT e^{-rT} N(d2)` | `-KT e^{-rT} N(-d2)` |
| Vanna | `-e^{-qT} n(d1) d2 / sigma` | same |
| Volga | `vega * d1 d2 / sigma` | same |

Gamma, vega, vanna and volga are identical for calls and puts because the two differ by
a forward, which is linear in `S` and independent of `sigma`. That identity is asserted
in the tests — it catches a sign error in one of the four immediately.

### Degenerate limits

As `sigma -> 0` or `T -> 0` the formula divides by zero. Both limits are the discounted
intrinsic value on the forward:

    V = e^{-rT} max(F - K, 0),   F = S e^{(r-q)T}

Handled explicitly. These are not exotic inputs — they are what a pricing library sees
on expiry day.

## 3. Monte Carlo

    V = e^{-rT} E[ payoff(S_T) ]

estimated by the sample mean over `n` draws. Error is `O(1/sqrt(n))` regardless of
dimension, which is the entire reason the method exists.

### Antithetic variates

For each `z`, also use `-z`. The pair average has variance

    Var[(f(z) + f(-z))/2] = (Var[f] + Cov[f(z), f(-z)]) / 2

so any negative correlation between the mirrored payoffs is a gain. For a monotone
payoff like a call the correlation is strongly negative and the reduction is large.

**The pair is one sample, not two.** They are perfectly dependent by construction, so
computing the standard error over `2n` values understates it. Empirically the nominal
95% interval then covers about 80% of the time. The engine averages each pair first.

### Control variates

Take `Y = S_T`, whose expectation is known exactly: `E[S_T] = S_0 e^{(r-q)T}`. Then

    V_cv = mean(X) - beta (mean(Y) - E[Y])

is unbiased for any `beta`, and the variance-minimising choice is

    beta* = Cov(X, Y) / Var(Y)

giving `Var(V_cv) = Var(X)(1 - rho^2)`. Estimating `beta` from the same sample it is
applied to introduces an `O(1/n)` bias, which is well below the standard error at any
useful path count — a separate pilot run costs more than it saves here.

Measured: the two together improve error-per-unit-compute by about 6.5x.

### Greek estimators

**Pathwise.** Differentiate the payoff along the path:

    dV/dS_0 = e^{-rT} E[ 1{S_T > K} * dS_T/dS_0 ],   dS_T/dS_0 = S_T / S_0

Very low variance. Requires the payoff to be Lipschitz in the parameter, which holds for
delta and vega on a vanilla. It does **not** hold for gamma: `d(payoff)/dS` is a step
function, and its derivative is a Dirac delta that sampling cannot represent. The engine
therefore does not report a pathwise gamma — it falls back to the likelihood ratio.

For vega, with `W = sqrt(T) z`:

    dS_T/dsigma = S_T (W - sigma T)

**Likelihood ratio.** Differentiate the density instead of the payoff, so the payoff can
be discontinuous. With the lognormal density,

    Delta_LR = e^{-rT} E[ payoff * z / (S_0 sigma sqrt(T)) ]
    Gamma_LR = e^{-rT} E[ payoff * ( (z^2 - 1) / (S_0^2 sigma^2 T) - z / (S_0^2 sigma sqrt(T)) ) ]
    Vega_LR  = e^{-rT} E[ payoff * ( (z^2 - 1) / sigma - z sqrt(T) ) ]

Works everywhere, higher variance. The comparison table shows delta about 100x worse than
pathwise, which is the trade being made.

**Bump and revalue.** Central difference on the price. Only viable with **common random
numbers** — the same seed for both runs. With independent draws the difference of two
noisy estimates has variance `O(1/h^2)`; at `h = 1e-4` that is unusable. The relative
bump is `1e-4`, near the optimum where truncation error `O(h^2)` and round-off `O(eps/h)`
balance.

Theta has no pathwise estimator here at all: the simulation jumps straight to expiry, so
there is no intermediate time to differentiate against. It is obtained by bumping `T`.

## 4. Finite difference

Substituting `x = ln S` turns the Black-Scholes PDE into a constant-coefficient equation:

    V_tau = (sigma^2/2) V_xx + (r - q - sigma^2/2) V_x - r V

where `tau = T - t`. Constant coefficients make the discrete operator diagonally
dominant for any sensible `dx`, which is what justifies the unpivoted Thomas solver.

### theta-scheme

    (V^{n+1} - V^n)/dt = theta L V^{n+1} + (1 - theta) L V^n

with `theta = 1` fully implicit (first order, unconditionally stable) and `theta = 1/2`
Crank-Nicolson (second order). Central differences in space give a tridiagonal system
solved in `O(N)`.

### Rannacher startup

Crank-Nicolson's amplification factor tends to `-1` for high-frequency modes, so they
alternate in sign and decay only slowly. A kinked payoff is full of them. The price looks
fine; gamma near the strike visibly ripples.

Two fully-implicit steps at the start damp those modes — implicit Euler's amplification
factor goes to 0 — after which Crank-Nicolson runs with second-order accuracy on a now
smooth solution. Cost: two steps. The test asserts the damped scheme has lower gamma
error on a coarse time grid.

### Cell-averaged initial condition

The strike rarely lands on a node. Sampling the payoff there leaves an `O(dx)` error that
dominates gamma. Averaging over the cell is exact and cheap, since the payoff is
piecewise exponential in `x`:

    (1/dx) * integral over [a, b] of (e^y - K) dy = [e^b - e^a - K(b - a)] / dx

### Greeks from the grid

The solver already has the value function in a neighbourhood, so delta and gamma cost
nothing extra. Converting from log space:

    V_S  = V_x / S
    V_SS = (V_xx - V_x) / S^2

Theta comes from the PDE itself, with no second time level and no differencing error:

    V_t = rV - (sigma^2/2) V_xx - (r - q - sigma^2/2) V_x

Vega and rho cannot come from the grid — they are sensitivities to *parameters of the
operator*, not to state variables — so they are bumped re-solves. `fd::greeks()` does
this; the docstring says so rather than implying all Greeks are free.

### American exercise

The American problem is a linear complementarity problem:

    min( V_tau - L V,  V - payoff ) = 0

Solving the linear system and then applying `max(V, payoff)` is a different problem. The
constraint must hold *during* the solve, which is what projected SOR does:

    V_i <- max( payoff_i, V_i + omega (GS_i - V_i) )

with `GS_i` the Gauss-Seidel update, iterated to convergence each timestep.

**The boundary needs the same treatment.** PSOR only touches interior nodes; the
Dirichlet boundaries never enter the system. Pinning them to the discounted European
value leaves a deep in-the-money American put worth less than immediate exercise at the
edge of the grid — an arbitrage introduced by the solver. The boundary is therefore
`max(European boundary, intrinsic)`. There is a test that walks every node.

Validation: an American call on a non-dividend-paying underlying must equal the European
call, since early exercise is never optimal. That is a real test of the constraint
handling rather than of arithmetic.

## 5. Implied volatility

Invert `price(sigma) = market`. Price is strictly increasing in `sigma`, so a bracket
from the sign of the residual is always valid.

Newton alone fails where vega underflows: the step `diff/vega` explodes and leaves the
domain. Bracket plus bisection fallback fixes that.

The subtler failure is the stopping rule. Testing `|price - target| < tol` succeeds
immediately for an option worth `1e-88` — every volatility gives a price under any
absolute tolerance — so the solver returns its initial guess while reporting success.
Convergence is therefore measured on the **bracket width**.

Where vega underflows the problem is genuinely ill-posed: many volatilities give the
same double-precision price. `vol_is_identifiable()` exposes that, so a caller sweeping a
surface can distinguish "the answer is 0.2" from "there is no answer".

## References

- Black & Scholes (1973), *The Pricing of Options and Corporate Liabilities*
- Merton (1973), *Theory of Rational Option Pricing* — the dividend yield extension
- Glasserman (2003), *Monte Carlo Methods in Financial Engineering* — chapter 7 for the
  pathwise and likelihood ratio estimators
- Rannacher (1984), *Finite element solution of diffusion problems with irregular data*
- Wilmott, Howison & Dewynne (1995), *The Mathematics of Financial Derivatives*
- Acklam's inverse normal CDF approximation
