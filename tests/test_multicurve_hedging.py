from __future__ import annotations

import numpy as np

from xccy_swap import (
    ACT_365F,
    BasisCurve,
    BestFitHedgeStrategy,
    CrossCurrencySwap,
    CrossCurrencySwapPricer,
    DiscountCurve,
    FXForwardTemplate,
    FloatingLeg,
    HedgeUniverse,
    HullWhiteModel,
    InterestRateSwapTemplate,
    LognormalFXModel,
    Market,
    MeanRevertingBasisModel,
    PAY,
    RECEIVE,
    SimpleXCCYSimulator,
    default_multi_curve_risk_factors,
    explain_hedged_pnl,
    generate_schedule,
    run_hedge_backtest,
    year_fraction,
)


def flat_curve(
    reference_date: np.datetime64,
    zero_rate: float,
    currency: str,
) -> DiscountCurve:
    node_dates = np.asarray(
        ["2026-10-01", "2027-04-01", "2028-04-01", "2029-04-01"],
        dtype="datetime64[D]",
    )
    times = year_fraction(reference_date, node_dates, ACT_365F)
    return DiscountCurve(
        reference_date=reference_date,
        node_dates=node_dates,
        discount_factors=np.exp(-zero_rate * times),
        currency=currency,
    )


def factor_correlation() -> np.ndarray:
    loadings = np.asarray(
        [
            [0.45, 0.55, 0.00, 0.00, 0.00],
            [0.45, 0.65, 0.00, 0.12, 0.00],
            [0.45, 0.00, 0.55, 0.00, 0.00],
            [0.45, 0.00, 0.65, 0.12, 0.00],
            [-0.15, 0.00, -0.10, 0.80, 0.00],
            [0.15, 0.20, 0.00, 0.00, 0.75],
        ],
        dtype=np.float64,
    )
    raw_covariance = loadings @ loadings.T + 0.20 * np.eye(loadings.shape[0], dtype=np.float64)
    scale = np.sqrt(np.diag(raw_covariance))
    return raw_covariance / np.outer(scale, scale)


def multi_curve_market(reference_date: np.datetime64) -> Market:
    return Market(
        discount_curves={
            "EUR_OIS": flat_curve(reference_date, 0.018, "EUR"),
            "EUR_3M": flat_curve(reference_date, 0.021, "EUR"),
            "USD_OIS": flat_curve(reference_date, 0.038, "USD"),
            "USD_3M": flat_curve(reference_date, 0.042, "USD"),
        },
        fx_rates={
            ("EUR", "USD"): np.asarray([1.10], dtype=np.float64),
        },
        basis_curves={
            "EUR_BASIS": BasisCurve(
                reference_date=reference_date,
                node_dates=np.asarray(
                    ["2026-07-01", "2027-01-01", "2027-07-01"],
                    dtype="datetime64[D]",
                ),
                spreads=np.asarray([[0.0010, 0.0014, 0.0012]], dtype=np.float64),
                key="EUR_BASIS",
            ),
        },
    )


def multi_curve_simulation(
    reference_date: np.datetime64,
    observation_dates: np.ndarray,
    n_paths: int,
    seed: int = 9,
) -> SimpleXCCYSimulator:
    simulator = SimpleXCCYSimulator(
        base_market=multi_curve_market(reference_date),
        observation_dates=observation_dates,
        curve_models={
            "EUR_OIS": HullWhiteModel(curve_key="EUR_OIS", mean_reversion=0.15, volatility=0.008),
            "EUR_3M": HullWhiteModel(curve_key="EUR_3M", mean_reversion=0.18, volatility=0.010),
            "USD_OIS": HullWhiteModel(curve_key="USD_OIS", mean_reversion=0.12, volatility=0.010),
            "USD_3M": HullWhiteModel(curve_key="USD_3M", mean_reversion=0.16, volatility=0.012),
        },
        fx_models={
            ("EUR", "USD"): LognormalFXModel(
                pair=("EUR", "USD"),
                base_curve_key="EUR_OIS",
                quote_curve_key="USD_OIS",
                volatility=0.10,
            ),
        },
        basis_models={
            "EUR_BASIS": MeanRevertingBasisModel(
                basis_curve_key="EUR_BASIS",
                mean_reversion=0.30,
                volatility=0.002,
                term_decay=0.40,
            ),
        },
        factor_correlation=factor_correlation(),
        seed=seed,
    )
    return simulator.simulate(n_paths=n_paths)


def hedge_universe(schedule) -> HedgeUniverse:
    return HedgeUniverse(
        templates=(
            InterestRateSwapTemplate(
                name="EUR 12M IRS",
                currency="EUR",
                schedule=schedule,
                discount_curve_key="EUR_OIS",
                projection_curve_key="EUR_3M",
            ),
            InterestRateSwapTemplate(
                name="USD 12M IRS",
                currency="USD",
                schedule=schedule,
                discount_curve_key="USD_OIS",
                projection_curve_key="USD_3M",
            ),
            FXForwardTemplate(
                name="EURUSD Roll",
                base_currency="EUR",
                quote_currency="USD",
                base_discount_curve_key="EUR_OIS",
                quote_discount_curve_key="USD_OIS",
                settlement_mode="next_step",
            ),
        ),
    )


def richer_hedge_universe(short_schedule, long_schedule) -> HedgeUniverse:
    return HedgeUniverse(
        templates=(
            InterestRateSwapTemplate(
                name="EUR 6M IRS",
                currency="EUR",
                schedule=short_schedule,
                discount_curve_key="EUR_OIS",
                projection_curve_key="EUR_3M",
            ),
            InterestRateSwapTemplate(
                name="EUR 12M IRS",
                currency="EUR",
                schedule=long_schedule,
                discount_curve_key="EUR_OIS",
                projection_curve_key="EUR_3M",
            ),
            InterestRateSwapTemplate(
                name="USD 6M IRS",
                currency="USD",
                schedule=short_schedule,
                discount_curve_key="USD_OIS",
                projection_curve_key="USD_3M",
            ),
            InterestRateSwapTemplate(
                name="USD 12M IRS",
                currency="USD",
                schedule=long_schedule,
                discount_curve_key="USD_OIS",
                projection_curve_key="USD_3M",
            ),
            FXForwardTemplate(
                name="EURUSD Roll",
                base_currency="EUR",
                quote_currency="USD",
                base_discount_curve_key="EUR_OIS",
                quote_discount_curve_key="USD_OIS",
                settlement_mode="next_step",
            ),
        ),
    )


def xccy_swap(schedule) -> CrossCurrencySwap:
    return CrossCurrencySwap(
        leg_1=FloatingLeg(
            currency="EUR",
            schedule=schedule,
            notional=100_000_000.0,
            spread=0.0,
            basis_curve_key="EUR_BASIS",
            pay_receive=RECEIVE,
            projection_curve_key="EUR_3M",
            discount_curve_key="EUR_OIS",
        ),
        leg_2=FloatingLeg(
            currency="USD",
            schedule=schedule,
            notional=110_000_000.0,
            spread=0.0,
            basis_spread=0.0005,
            pay_receive=PAY,
            projection_curve_key="USD_3M",
            discount_curve_key="USD_OIS",
        ),
    )


def average_step_std(increments: np.ndarray) -> float:
    return float(np.mean(np.std(increments, axis=1, ddof=1)))


def test_correlated_multi_curve_simulator_respects_factor_correlation() -> None:
    reference_date = np.datetime64("2026-03-27")
    observation_dates = np.asarray(
        ["2026-03-27", "2026-04-01"],
        dtype="datetime64[D]",
    )
    simulation = multi_curve_simulation(reference_date, observation_dates, n_paths=4096, seed=3)

    target_corr = factor_correlation()[0, 1]
    sample_corr = np.corrcoef(
        simulation.curve_factors["EUR_OIS"][1],
        simulation.curve_factors["EUR_3M"][1],
    )[0, 1]

    np.testing.assert_allclose(sample_corr, target_corr, rtol=0.0, atol=0.05)


def test_best_fit_hedge_universe_reduces_multi_curve_mtm_risk() -> None:
    reference_date = np.datetime64("2026-03-27")
    observation_dates = np.asarray(
        [
            "2026-03-27",
            "2026-04-01",
            "2026-07-01",
            "2026-10-01",
            "2027-01-01",
            "2027-04-01",
        ],
        dtype="datetime64[D]",
    )
    schedule = generate_schedule(
        start_date=np.datetime64("2026-04-01"),
        end_date=np.datetime64("2027-04-01"),
        frequency="3M",
    )
    simulation = multi_curve_simulation(reference_date, observation_dates, n_paths=512)
    strategy = BestFitHedgeStrategy(
        hedge_universe=hedge_universe(schedule),
        risk_factors=default_multi_curve_risk_factors(simulation, "EUR"),
        ridge=1.0e-6,
    )
    pricer = CrossCurrencySwapPricer()
    backtest = run_hedge_backtest(
        target_instrument=xccy_swap(schedule),
        target_pricer=pricer,
        simulation_result=simulation,
        reporting_currency="EUR",
        hedging_strategy=strategy,
    )
    attribution = explain_hedged_pnl(
        target_instrument=xccy_swap(schedule),
        target_pricer=pricer,
        simulation_result=simulation,
        reporting_currency="EUR",
        hedging_strategy=strategy,
        backtest_result=backtest,
    )

    unhedged_mtm = backtest.target_total_increments - backtest.target_cash_increments
    hedged_mtm = attribution.portfolio_increment - attribution.cash_increment

    assert set(backtest.hedge_steps[0].quantities) == {"EUR 12M IRS", "USD 12M IRS", "EURUSD Roll"}
    assert average_step_std(hedged_mtm) < 0.60 * average_step_std(unhedged_mtm)
    assert average_step_std(attribution.basis_increment) > average_step_std(attribution.domestic_rates_increment)
    assert average_step_std(attribution.basis_increment) > average_step_std(attribution.foreign_rates_increment)


def test_best_fit_strategy_supports_richer_hedge_universe() -> None:
    reference_date = np.datetime64("2026-03-27")
    observation_dates = np.asarray(
        [
            "2026-03-27",
            "2026-04-01",
            "2026-07-01",
            "2026-10-01",
            "2027-01-01",
            "2027-04-01",
        ],
        dtype="datetime64[D]",
    )
    swap_schedule = generate_schedule(
        start_date=np.datetime64("2026-04-01"),
        end_date=np.datetime64("2027-04-01"),
        frequency="3M",
    )
    short_hedge_schedule = generate_schedule(
        start_date=np.datetime64("2026-04-01"),
        end_date=np.datetime64("2026-10-01"),
        frequency="3M",
    )
    simulation = multi_curve_simulation(reference_date, observation_dates, n_paths=256, seed=13)
    strategy = BestFitHedgeStrategy(
        hedge_universe=richer_hedge_universe(short_hedge_schedule, swap_schedule),
        risk_factors=default_multi_curve_risk_factors(simulation, "EUR"),
        instrument_penalties={
            "EUR 6M IRS": 1.00,
            "EUR 12M IRS": 1.15,
            "USD 6M IRS": 1.00,
            "USD 12M IRS": 1.15,
            "EURUSD Roll": 0.85,
        },
        ridge=1.0e-6,
    )
    pricer = CrossCurrencySwapPricer()
    backtest = run_hedge_backtest(
        target_instrument=xccy_swap(swap_schedule),
        target_pricer=pricer,
        simulation_result=simulation,
        reporting_currency="EUR",
        hedging_strategy=strategy,
    )

    unhedged_mtm = backtest.target_total_increments - backtest.target_cash_increments
    hedge_total_increment = sum(backtest.hedge_total_increments.values())
    hedge_cash_increment = sum(backtest.hedge_cash_increments.values())
    hedged_mtm = unhedged_mtm + hedge_total_increment - hedge_cash_increment

    assert set(backtest.hedge_steps[0].quantities) == {
        "EUR 6M IRS",
        "EUR 12M IRS",
        "USD 6M IRS",
        "USD 12M IRS",
        "EURUSD Roll",
    }
    assert average_step_std(hedged_mtm) < average_step_std(unhedged_mtm)


def test_best_fit_strategy_returns_pathwise_quantity_vectors() -> None:
    reference_date = np.datetime64("2026-03-27")
    observation_dates = np.asarray(
        [
            "2026-03-27",
            "2026-04-01",
            "2026-07-01",
            "2026-10-01",
            "2027-01-01",
            "2027-04-01",
        ],
        dtype="datetime64[D]",
    )
    schedule = generate_schedule(
        start_date=np.datetime64("2026-04-01"),
        end_date=np.datetime64("2027-04-01"),
        frequency="3M",
    )
    simulation = multi_curve_simulation(reference_date, observation_dates, n_paths=512, seed=19)
    strategy = BestFitHedgeStrategy(
        hedge_universe=hedge_universe(schedule),
        risk_factors=default_multi_curve_risk_factors(simulation, "EUR"),
        ridge=1.0e-6,
    )
    pricer = CrossCurrencySwapPricer()
    valuation_market = simulation.markets_for_floating_legs(xccy_swap(schedule).floating_legs())[0]
    hedge_step = strategy.hedge_step(
        target_instrument=xccy_swap(schedule),
        target_pricer=pricer,
        simulation_result=simulation,
        valuation_market=valuation_market,
        step_index=0,
        reporting_currency="EUR",
    )

    assert set(hedge_step.quantities) == {"EUR 12M IRS", "USD 12M IRS", "EURUSD Roll"}
    for quantity in hedge_step.quantities.values():
        assert quantity.shape == (512,)


def test_backtest_realized_cash_matches_coupon_cashflows() -> None:
    reference_date = np.datetime64("2026-03-27")
    observation_dates = np.asarray(
        [
            "2026-03-27",
            "2026-04-01",
            "2026-07-01",
            "2026-10-01",
            "2027-01-01",
            "2027-04-01",
        ],
        dtype="datetime64[D]",
    )
    schedule = generate_schedule(
        start_date=np.datetime64("2026-04-01"),
        end_date=np.datetime64("2027-04-01"),
        frequency="3M",
    )
    simulation = multi_curve_simulation(reference_date, observation_dates, n_paths=64, seed=17)
    strategy = BestFitHedgeStrategy(
        hedge_universe=hedge_universe(schedule),
        risk_factors=default_multi_curve_risk_factors(simulation, "EUR"),
        ridge=1.0e-6,
    )
    swap = xccy_swap(schedule)
    pricer = CrossCurrencySwapPricer()
    backtest = run_hedge_backtest(
        target_instrument=swap,
        target_pricer=pricer,
        simulation_result=simulation,
        reporting_currency="EUR",
        hedging_strategy=strategy,
    )
    cash_market = simulation.markets_for_floating_legs(swap.floating_legs())[2]

    expected_eur_cash = pricer.leg_cashflows(swap.leg_1, cash_market).amounts[0, :, 0]
    expected_usd_cash = pricer.leg_cashflows(swap.leg_2, cash_market).amounts[0, :, 0]
    expected_total_cash = expected_eur_cash + cash_market.convert(
        expected_usd_cash[np.newaxis, :],
        "USD",
        "EUR",
    )[0]

    np.testing.assert_allclose(
        backtest.target_cash_increments[1],
        expected_total_cash,
        rtol=0.0,
        atol=1.0e-9,
    )


def test_sequential_explain_splits_cash_roll_carry_and_reconciles() -> None:
    reference_date = np.datetime64("2026-03-27")
    observation_dates = np.asarray(
        [
            "2026-03-27",
            "2026-04-01",
            "2026-07-01",
            "2026-10-01",
            "2027-01-01",
            "2027-04-01",
        ],
        dtype="datetime64[D]",
    )
    schedule = generate_schedule(
        start_date=np.datetime64("2026-04-01"),
        end_date=np.datetime64("2027-04-01"),
        frequency="3M",
    )
    simulation = multi_curve_simulation(reference_date, observation_dates, n_paths=256, seed=7)
    strategy = BestFitHedgeStrategy(
        hedge_universe=hedge_universe(schedule),
        risk_factors=default_multi_curve_risk_factors(simulation, "EUR"),
        ridge=1.0e-6,
    )
    pricer = CrossCurrencySwapPricer()
    backtest = run_hedge_backtest(
        target_instrument=xccy_swap(schedule),
        target_pricer=pricer,
        simulation_result=simulation,
        reporting_currency="EUR",
        hedging_strategy=strategy,
    )
    attribution = explain_hedged_pnl(
        target_instrument=xccy_swap(schedule),
        target_pricer=pricer,
        simulation_result=simulation,
        reporting_currency="EUR",
        hedging_strategy=strategy,
        backtest_result=backtest,
    )

    np.testing.assert_allclose(
        attribution.portfolio_increment,
        attribution.cash_increment
        + attribution.roll_increment
        + attribution.carry_increment
        + attribution.domestic_rates_increment
        + attribution.foreign_rates_increment
        + attribution.fx_increment
        + attribution.basis_increment
        + attribution.sequential_residual_increment,
        rtol=0.0,
        atol=1.0e-9,
    )
    np.testing.assert_allclose(
        attribution.sequential_explained_increment,
        attribution.cash_increment
        + attribution.roll_increment
        + attribution.carry_increment
        + attribution.domestic_rates_increment
        + attribution.foreign_rates_increment
        + attribution.fx_increment
        + attribution.basis_increment,
        rtol=0.0,
        atol=1.0e-9,
    )
    assert float(np.max(np.abs(attribution.sequential_residual_increment))) < 2.0e-7
    assert average_step_std(attribution.first_order_residual_increment) > 0.15 * average_step_std(
        attribution.portfolio_increment - attribution.cash_increment
    )
    assert np.max(np.abs(attribution.cash_increment)) > 0.0
    assert np.max(np.abs(attribution.roll_increment)) > 0.0
