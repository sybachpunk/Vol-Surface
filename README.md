# Reading the Market's Fear Gauge

A toolkit that turns real option prices into a map of expected market swings,
fits two industry-standard models to that map, and uses them to price
complex options that no market quotes directly.

An option is insurance on a stock's price. Its price reveals how much movement
the market expects, called implied volatility. If markets were as simple as the
classic textbook model, every option on the same stock would imply the same
volatility. They do not: insurance against crashes costs more than the textbook
says, and the pattern changes with time to expiry. Plot it and you get a curved
surface, often called the volatility smile.

This project fits models that reproduce that surface, then uses them to price
exotic options, the way a bank prices a product it cannot look up on a screen.

## Portolio Goals

- **Numerical methods:** Fourier pricing (COS method), stable complex arithmetic,
  quasi-random Monte Carlo with Andersen quadratic-exponential stepping, and
  analytic gradients.
- **Optimization:** a calibration that fits 2,771 quotes in 1.22 seconds, with its
  global search spread across 12 CPU cores, at a median error of 0.71 vol points
  (4.5% inside the bid-ask spread).
- **Judgment:** showing where a good fit to liquid vanilla options still leaves
  large pricing uncertainty on path-dependent exotics.

## Results at a glance

| Item | Value |
|---|---|
| Snapshot ticker and date | SPY (2024-06-14) |
| Quotes kept after cleaning | 2,771 of 9,164 |
| Heston fit error (median / 90th pct, vol points) | 0.71 / 1.88 |
| Heston quotes inside bid-ask spread | 4.5% |
| SABR fit error (median / 90th pct, vol points) | 0.26 / 0.77 |
| Calibration time (global search on 12 cores) | 1.22 s |
| Feller condition satisfied? | No (ratio = 0.11, typical for equity skew) |
| Monte Carlo error reduction vs plain sampling | 26.4x |
| Exotic price spread across reasonable calibrations | 25.5% |

## How it works

1. Snapshot every listed option on SPY alongside US Treasury yields and discard unreliable quotes.
2. Convert prices into implied volatilities and draw the raw surface.
3. Fit the Heston and SABR models to the surface.
4. Simulate thousands of future price paths under the fitted model.
5. Price barrier and Asian options, and measure how much those prices depend
   on choices made during fitting.

## Visual overview

- [Raw implied volatility surface](reports/raw_iv_surface.png)
- [SABR smiles across expiries](reports/sabr_smiles.png)
- [Heston calibration error heatmap](reports/heston_calib_heatmap.png)
- [Monte Carlo convergence (plain vs Sobol+bridge vs control variate)](reports/mc_convergence.png)
- [Model risk: exotic price dispersion across calibrations](reports/model_risk.png)

## Efficiencies that are easy to miss

Every optimization below was benchmarked directly on this codebase and snapshot:

| Optimization | Why it is easy to miss | Expected effect | Measured result | Where else it applies |
|---|---|---|---|---|
| Stable characteristic function ("Little Heston Trap") | The original 1993 formula is what most tutorials copy | Removes silent price jumps at long maturities that wreck calibration | 1993 formula errs by $6.45 (on $100 spot) at T=10y; stable CF matches QuantLib to <1e-6 | Any complex-valued numerics with branch cuts: signal processing, physics |
| COS method pricing all strikes per expiry in one pass | Pricing one option per call is the natural API | One characteristic-function evaluation reused across every strike | 25.7x faster on 146 strikes (2.14 ms vs 55.0 ms) | Batch evaluation of any expensive shared computation |
| Reuse the parameter-free half of the pricer between calibration steps | The integration interval and strike phase table look like part of every price | Each step pays only for the characteristic function and one matrix-vector product, not for rebuilding the strike-by-frequency table | 2.5x faster per surface evaluation (12.7 ms vs 31.4 ms; 0 of 870 grids rebuilt over 30 steps) | Caching any setup that depends on the data but not on the parameters being fitted |
| Analytic gradient instead of finite differences | Finite differences need no derivation | 5 parameters by finite differences cost about 6 price evaluations per step; the analytic gradient costs about 1 | 2.7x faster (0.26s, 21 surface passes vs 0.71s, 126 passes) | Gradient-based fitting anywhere; the same idea as backpropagation |
| Global search, then local polish | A single local optimizer "usually converges" | Avoids local minima without paying global-search cost all the way | 0.73 vol pts (p90 1.91) in 2.48s vs 0.82 vol pts (p90 2.13) from DE alone | Hyperparameter tuning, nonconvex engineering fits |
| Run independent fits on every core | Multistart and scenario fits are naturally written as one loop | Up to one fit's worth of speedup per core, since the fits share nothing; short fits give some of it back to inter-process overhead | 4.1x faster for 12 independent fits on 12 processes (0.72s vs 3.00s) | Cross-validation folds, parameter sweeps, backtests |
| Calibrate in implied volatility / vega-weighted space | Price errors are simpler to compute | Stops expensive ITM/long-dated options from dominating the fit | p90 vol error 1.91 vol pts (vega-weighted) vs 4.53 vol pts (raw price) | Normalizing errors by scale in any multi-target regression |
| Scrambled Sobol sequences with a Brownian bridge | Pseudo-random numbers are the default | Often an order of magnitude lower error at the same path count | 1.3x lower Asian SE at 16,384 paths vs pseudo-random | Risk simulation, uncertainty quantification, rendering |
| Unbiased control variate (COS vanilla / geometric Asian) | Requires knowing a related exact answer under the right measure | Large variance reduction on arithmetic Asians and barriers | additional 20.0x SE cut on Asian (26.4x total vs plain; 4.6x total on barrier) | CUPED in A/B testing uses the same idea to cut experiment run time |
| Draw the random numbers once and reuse them across scenarios | Letting every pricing call generate its own paths is the simplest API | Repricing under another calibration skips the Sobol and Brownian-bridge work, and scenario differences carry no extra sampling noise | 5.2x faster repricing of 32,768 paths (97 ms vs 506 ms with fresh draws) | Sensitivity analysis and side-by-side simulation of any stochastic model |
| Quadratic-exponential variance scheme (QE-M) | Euler with truncation looks fine | Fewer time steps needed for the same bias, no negative variance | at 24 steps/yr: QE-M bias $0.0008 vs Euler-truncation bias $3.6229 | Simulating any process that must stay positive: rates, queue lengths |
| Vectorized implied volatility inversion | Looping a root finder over quotes is the obvious code | One array call instead of thousands of solver calls | 632.8x faster on 2,771 quotes (6.0 ms vs 3810 ms) | Bulk inversion of any monotone function |

## Glossary

- **Option:** A contract giving the right (not the obligation) to buy (call) or sell (put) an asset at a fixed price on or before a future date.
- **Strike:** The fixed buy or sell price written into an option contract.
- **Expiry:** The date on which an option contract settles or expires.
- **Implied volatility:** The constant annual volatility that makes the textbook Black-Scholes formula match an option's observed market price.
- **Volatility smile:** The curved pattern of implied volatility across strikes for a single expiry (in equity markets, crash-protecting puts usually trade at higher implied volatility than upside calls, creating a skew).
- **Calibration:** Choosing a model's parameters so its theoretical option prices match the live market surface as closely as possible.
- **Heston model:** A stochastic volatility model where variance itself moves randomly around a long-run mean (`theta`) at mean-reversion speed (`kappa`), with volatility-of-volatility (`xi`), starting variance (`v0`), and correlation (`rho`) between price shocks and variance shocks.
- **SABR model:** A per-expiry stochastic volatility approximation parameterized by initial volatility (`alpha`), backbone exponent (`beta`), correlation (`rho`), and volatility-of-volatility (`nu`).
- **Monte Carlo:** Pricing an option by simulating thousands of possible future price paths and averaging the discounted payoffs.
- **Quasi-random numbers:** Low-discrepancy sequences (such as scrambled Sobol sequences) that fill probability space more evenly than pseudo-random draws, lowering sampling error.
- **Control variate:** Using a closely related payoff with a known exact price to cancel random sampling noise without biasing the estimate.
- **Barrier option:** An option that activates or cancels (such as a down-and-out call) if the underlying price crosses a preset level during its life.
- **Asian option:** An option whose payoff depends on the average asset price over a schedule of dates rather than only the final price.
- **Model risk:** The risk that two models—or two calibrations of the same model—agree closely on liquid market quotes yet give meaningfully different prices for an exotic contract.

## Run it yourself

```bash
uv sync && make report    # uses the committed snapshots offline; make snapshot to refresh during market hours
make test                 # runs the full offline validation suite (including QuantLib oracle checks)
```

`make report` runs independent fits in parallel on every CPU core and the Monte Carlo paths
on all cores as well, then rewrites this README from the measured results.

## Limitations and what I would do next

A few historical snapshots, not a multi-year intraday history; American-style equity options treated as European (mitigated by restricting to out-of-the-money quotes and near-the-money put-call parity pairs); static single-regime Heston parameters across all expiries; no transaction costs on hedges. Next: Dupire local volatility vs stochastic volatility comparison, rough volatility models, calibration through time, and hedging performance tests.

## Questions this project prepares me to answer

- Why does the equity volatility smile exist, and why is it downward-sloping?
- What do each of the five Heston parameters (kappa, theta, xi, rho, v0) control on the surface?
- Why calibrate in implied volatility or vega-weighted space rather than raw dollar price space?
- How do control variates and scrambled Sobol sequences reduce Monte Carlo error without adding bias?
- Why can two calibrations with nearly identical vanilla fit disagree sharply on a down-and-out barrier option?
