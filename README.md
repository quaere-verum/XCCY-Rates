# xccy-swap

`xccy-swap` is a numpy-first framework for pricing, hedging, and PnL explain of
cross-currency swaps under a simple multi-curve setup.

![Hedged XCCY swap PnL attribution](examples/output/hedge_xccy_swap_attribution.png)

The repo is intentionally focused on one desk-style workflow:

1. build domestic and foreign discount/projection curves from market quotes
2. price a cross-currency swap off those curves plus FX spot and basis
3. simulate rates, FX, and basis forward in time
4. hedge with domestic IRS, foreign IRS, and FX forwards from a user-specified
   hedge universe
5. explain portfolio PnL via sequential revaluation and compare that with a
   first-order benchmark

The point is not just valuation. The examples are built to surface the practical
behavior of a hedged XCCY swap book: MTM risk drops materially after IRS/FX
hedging, but residual PnL still comes from basis and non-linear interaction that
the first-order explain does not fully capture.

## Core Ideas

- Products are static arrays over coupon periods.
- Market states carry the dynamic axes:
  - schedules: `(period,)`
  - curves: `(scenario, path, node)`
  - FX spots: `(scenario, path)`
  - priced cashflows: `(scenario, path, payment)`
- The same pricing kernels are reused for:
  - deterministic pricing
  - bump-and-revalue sensitivities
  - path simulation
  - hedge backtests
  - sequential PnL explain

## Current Scope

The repository currently supports:

- vectorized `np.datetime64` schedules and cashflow generation
- discount and projection curves per currency
- term basis curves
- fixed legs, floating legs, IRS, FX forwards, and cross-currency swaps
- deterministic pricing for fixed-fixed and float-float XCCY swaps
- par spread and par swap-rate solving
- bump-based curve, spread, basis, and FX sensitivities
- a quote-built multi-curve market bootstrap
- simple correlated simulation of curve factors, FX, and basis
- hedge construction from a configurable universe of IRS and FX forwards
- sequential revaluation PnL explain split into:
  - cash
  - roll
  - carry
  - domestic rates
  - foreign rates
  - FX
  - basis
- a first-order sensitivity benchmark alongside the sequential explain

## What “Market-Built” Means Here

The curve bootstrap in this repo is deliberately lightweight.

- Discount curves are bootstrapped from spot-starting par swap quotes.
- Projection curves are bootstrapped from spot-starting par IRS quotes using an
  existing discount curve.
- Basis curves are built from quoted term spreads.
- All quote inputs can be scalar, pathwise, or scenario-path arrays.

Current bootstrap assumptions:

- quotes are spot-starting
- quotes are sorted by maturity
- quote maturities are coupon-aligned for the chosen payment frequency

That keeps the builder simple, vectorized, and easy to audit.

## Repository Layout

- `src/xccy_swap/core`
  - conventions, schedules, and cashflow blocks
- `src/xccy_swap/market_data`
  - discount curves, basis curves, fixings, markets, and quote-based builders
- `src/xccy_swap/instruments`
  - swap legs, IRS, FX forwards, and XCCY swaps
- `src/xccy_swap/pricing`
  - vectorized pricers and par solvers
- `src/xccy_swap/analytics`
  - bump-based risk reports
- `src/xccy_swap/simulation`
  - factor models and path generation
- `src/xccy_swap/hedging`
  - hedge universe templates, best-fit hedge strategy, backtest engine, and PnL explain

The older duplicate hedging stack has been removed. The canonical hedge/PnL
explain path is now `src/xccy_swap/hedging`.

## Examples

### Deterministic Pricing

Run:

```bash
python examples/price_xccy_swap.py
```

This example:

- bootstraps EUR and USD OIS / 3M curves from quote strips
- builds a term basis curve from quoted spreads
- prices fixed-fixed and float-float XCCY swaps
- solves a par spread
- reports curve, basis, and FX risk

### Hedging And PnL Explain

Run:

```bash
python examples/hedge_xccy_swap.py
```

This example:

- bootstraps the base market from domestic/foreign quote strips
- simulates correlated OIS curves, projection curves, FX, and basis
- hedges the swap using a configurable universe of:
  - domestic IRS
  - foreign IRS
  - FX forwards
- attributes portfolio PnL using sequential revaluation
- compares the sequential explain with a first-order benchmark
- produces a plot in `examples/output/hedge_xccy_swap_attribution.png`

The plot is structured to answer three desk-relevant questions:

- how much MTM risk did the hedge remove?
- what still moves the hedged MTM?
- how do cash and roll drive total return through time?

## Typical Result

On the current hedge example, the headline story is:

- swap MTM volatility drops materially after hedging
- basis remains a visible residual risk driver
- the sequential explain reconciles almost exactly
- the first-order residual remains materially larger than the sequential residual

That is the intended desk narrative of the repository.

## Testing

Run the full suite with:

```bash
pytest -q
```

Key test coverage includes:

- curve interpolation and forwards
- quote-built discount and projection curves repricing their calibration quotes
- vectorized multi-curve hedge construction
- pathwise cashflow realization
- sequential PnL explain reconciliation
- simulation consistency and fixing freezing

## Main Public API

Some of the most useful entry points are:

- market construction
  - `SwapRateQuote`
  - `BasisSpreadQuote`
  - `CurrencyCurveBootstrapSpec`
  - `build_discount_curve_from_swap_quotes`
  - `build_projection_curve_from_swap_quotes`
  - `build_multi_curve_market`
- pricing
  - `CrossCurrencySwapPricer`
  - `InterestRateSwapPricer`
  - `FXForwardPricer`
- simulation
  - `SimpleXCCYSimulator`
  - `HullWhiteModel`
  - `LognormalFXModel`
  - `MeanRevertingBasisModel`
- hedging and explain
  - `HedgeUniverse`
  - `InterestRateSwapTemplate`
  - `FXForwardTemplate`
  - `BestFitHedgeStrategy`
  - `run_hedge_backtest`
  - `explain_hedged_pnl`

## Limitations

This is still a compact research-style framework, not a full production rates
stack. It does not yet include:

- market-standard separate fixed/floating frequency handling in the bootstrap
- full collateral/CSA treatment
- MtM-reset XCCY structures
- transaction costs, turnover constraints, or execution logic in hedging
- calibration to real market datasets
- a full portfolio container with trade aggregation and reporting packs

Those are natural extensions, but the current repo is already designed to show a
coherent pricing-hedging-explain workflow for XCCY swaps.
