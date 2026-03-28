from __future__ import annotations

import numpy as np

from xccy_swap import (
    ACT_365F,
    BasisCurve,
    PAY,
    RECEIVE,
    CrossCurrencySwap,
    CrossCurrencySwapPricer,
    DiscountCurve,
    FXForward,
    FXForwardPricer,
    FixedLeg,
    FloatingLeg,
    InterestRateSwap,
    InterestRateSwapPricer,
    Market,
    bucketed_basis_curve_delta,
    bucketed_curve_delta,
    bucketed_spread_delta,
    fx_delta,
    generate_schedule,
    parallel_basis_curve_delta,
    parallel_curve_delta,
    parallel_spread_delta,
    risk_report,
    year_fraction,
)


def flat_curve(reference_date: np.datetime64, zero_rates_by_path: np.ndarray) -> DiscountCurve:
    node_dates = np.asarray(["2026-07-01", "2027-01-01", "2028-01-01"], dtype="datetime64[D]")
    times = year_fraction(reference_date, node_dates, ACT_365F)
    discount_factors = np.exp(-zero_rates_by_path[:, np.newaxis] * times[np.newaxis, :])
    return DiscountCurve(
        reference_date=reference_date,
        node_dates=node_dates,
        discount_factors=discount_factors,
    )


def term_basis_curve(
    reference_date: np.datetime64,
    node_dates: np.ndarray,
    spreads_by_path: np.ndarray,
) -> BasisCurve:
    return BasisCurve(
        reference_date=reference_date,
        node_dates=node_dates,
        spreads=spreads_by_path,
    )


def test_fixed_fixed_pricing_is_vectorised_over_paths() -> None:
    reference_date = np.datetime64("2026-01-01")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="12M",
    )
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.0, 0.0])),
            "USD": flat_curve(reference_date, np.asarray([0.0, 0.0])),
        },
        fx_rates={("EUR", "USD"): np.asarray([1.20, 1.10])},
    )
    swap = CrossCurrencySwap(
        leg_1=FixedLeg(
            currency="EUR",
            schedule=schedule,
            notional=100.0,
            fixed_rate=0.02,
            pay_receive=RECEIVE,
        ),
        leg_2=FixedLeg(
            currency="USD",
            schedule=schedule,
            notional=120.0,
            fixed_rate=0.03,
            pay_receive=PAY,
        ),
    )

    pricer = CrossCurrencySwapPricer()
    pv = pricer.present_value(swap, market, reporting_currency="EUR")[0]
    accrual_factor = schedule.accrual_factor[0]
    expected = np.asarray(
        [
            100.0 * 0.02 * accrual_factor - (120.0 * 0.03 * accrual_factor) / 1.20,
            100.0 * 0.02 * accrual_factor - (120.0 * 0.03 * accrual_factor) / 1.10,
        ]
    )

    np.testing.assert_allclose(pv, expected, rtol=0.0, atol=1.0e-12)


def test_par_spread_reprices_float_float_swap_to_zero_for_base_market() -> None:
    reference_date = np.datetime64("2026-01-01")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="3M",
    )
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.02])),
            "USD": flat_curve(reference_date, np.asarray([0.04])),
        },
        fx_rates={("EUR", "USD"): np.asarray([1.20])},
    )
    swap = CrossCurrencySwap(
        leg_1=FloatingLeg(
            currency="EUR",
            schedule=schedule,
            notional=100.0,
            spread=0.0,
            pay_receive=RECEIVE,
        ),
        leg_2=FloatingLeg(
            currency="USD",
            schedule=schedule,
            notional=120.0,
            spread=0.0,
            pay_receive=PAY,
        ),
    )

    pricer = CrossCurrencySwapPricer()
    par_spread = pricer.solve_par_spread(swap, market, reporting_currency="EUR", leg_index=0)
    repriced = swap.with_updated_leg(0, swap.leg_1.with_spread(par_spread[0, 0]))

    assert par_spread[0, 0] > 0.0
    np.testing.assert_allclose(
        pricer.present_value(repriced, market, reporting_currency="EUR"),
        np.zeros((1, 1)),
        rtol=0.0,
        atol=1.0e-12,
    )


def test_basis_spread_adds_linearly_to_floating_leg_pv() -> None:
    reference_date = np.datetime64("2026-01-01")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="12M",
    )
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.0])),
        },
        fx_rates={},
    )
    leg = FloatingLeg(
        currency="EUR",
        schedule=schedule,
        notional=100.0,
        spread=0.0,
        basis_spread=0.01,
        pay_receive=RECEIVE,
    )
    pricer = CrossCurrencySwapPricer()

    pv = pricer.leg_present_value_local(leg, market)
    expected = np.asarray([[100.0 * 0.01 * schedule.accrual_factor[0]]])

    np.testing.assert_allclose(pv, expected, rtol=0.0, atol=1.0e-12)


def test_term_basis_curve_adds_term_structured_margin_to_floating_leg_pv() -> None:
    reference_date = np.datetime64("2025-12-31")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="3M",
    )
    basis_levels = np.asarray([[0.0010, 0.0015, 0.0020, 0.0025]], dtype=np.float64)
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.0])),
        },
        fx_rates={},
        basis_curves={
            "EUR_BASIS": term_basis_curve(reference_date, schedule.fixing_date, basis_levels),
        },
    )
    leg = FloatingLeg(
        currency="EUR",
        schedule=schedule,
        notional=100.0,
        spread=0.0,
        basis_spread=0.0,
        basis_curve_key="EUR_BASIS",
        pay_receive=RECEIVE,
    )
    pricer = CrossCurrencySwapPricer()

    pv = pricer.leg_present_value_local(leg, market)
    expected = np.asarray([[100.0 * np.sum(basis_levels[0] * schedule.accrual_factor)]])

    np.testing.assert_allclose(pv, expected, rtol=0.0, atol=1.0e-12)


def test_spread_shock_deltas_match_coupon_pv01() -> None:
    reference_date = np.datetime64("2026-01-01")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="3M",
    )
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.0])),
            "USD": flat_curve(reference_date, np.asarray([0.0])),
        },
        fx_rates={("EUR", "USD"): np.asarray([1.20])},
    )
    swap = CrossCurrencySwap(
        leg_1=FloatingLeg(
            currency="EUR",
            schedule=schedule,
            notional=100.0,
            spread=0.0,
            basis_spread=0.0,
            pay_receive=RECEIVE,
        ),
        leg_2=FixedLeg(
            currency="USD",
            schedule=schedule,
            notional=0.0,
            fixed_rate=0.0,
            pay_receive=PAY,
        ),
    )
    pricer = CrossCurrencySwapPricer()

    expected_parallel = pricer.coupon_pv01(swap.leg_1, market, "EUR")[0]
    basis_parallel = parallel_spread_delta(
        pricer,
        swap,
        market,
        reporting_currency="EUR",
        leg_index=0,
        spread_type="basis_spread",
        bump_size=1.0e-4,
    )
    spread_parallel = parallel_spread_delta(
        pricer,
        swap,
        market,
        reporting_currency="EUR",
        leg_index=0,
        spread_type="spread",
        bump_size=1.0e-4,
    )
    bucketed = bucketed_spread_delta(
        pricer,
        swap,
        market,
        reporting_currency="EUR",
        leg_index=0,
        spread_type="basis_spread",
        bump_size=1.0e-4,
    )
    expected_bucketed = (100.0 * schedule.accrual_factor).reshape(1, -1)

    np.testing.assert_allclose(basis_parallel, expected_parallel, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(spread_parallel, expected_parallel, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(bucketed, expected_bucketed, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(bucketed.sum(axis=1), basis_parallel, rtol=0.0, atol=1.0e-12)


def test_curve_and_fx_risk_are_available_for_hedging() -> None:
    reference_date = np.datetime64("2026-01-01")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="12M",
    )
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.02])),
            "USD": flat_curve(reference_date, np.asarray([0.0])),
        },
        fx_rates={("EUR", "USD"): np.asarray([1.20])},
    )
    swap = CrossCurrencySwap(
        leg_1=FixedLeg(
            currency="EUR",
            schedule=schedule,
            notional=100.0,
            fixed_rate=0.02,
            pay_receive=RECEIVE,
        ),
        leg_2=FixedLeg(
            currency="USD",
            schedule=schedule,
            notional=120.0,
            fixed_rate=0.03,
            pay_receive=PAY,
        ),
    )
    pricer = CrossCurrencySwapPricer()

    parallel = parallel_curve_delta(pricer, swap, market, "EUR", "EUR")
    bucketed = bucketed_curve_delta(pricer, swap, market, "EUR", "EUR")
    usd_leg_local_pv = pricer.leg_present_value_local(swap.leg_2, market)[0, 0]
    expected_fx_delta = -usd_leg_local_pv / (1.20**2)
    actual_fx_delta = fx_delta(
        pricer,
        swap,
        market,
        reporting_currency="EUR",
        base_currency="EUR",
        quote_currency="USD",
        bump_size=1.0e-6,
    )[0]

    np.testing.assert_allclose(bucketed.sum(axis=1), parallel, rtol=5.0e-4, atol=5.0e-4)
    np.testing.assert_allclose(actual_fx_delta, expected_fx_delta, rtol=1.0e-4, atol=1.0e-4)


def test_term_basis_curve_shocks_match_bucketed_coupon_exposure() -> None:
    reference_date = np.datetime64("2025-12-31")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="3M",
    )
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.0])),
            "USD": flat_curve(reference_date, np.asarray([0.0])),
        },
        fx_rates={("EUR", "USD"): np.asarray([1.20])},
        basis_curves={
            "EUR_BASIS": term_basis_curve(
                reference_date,
                schedule.fixing_date,
                np.asarray([[0.0010, 0.0015, 0.0020, 0.0025]], dtype=np.float64),
            ),
        },
    )
    swap = CrossCurrencySwap(
        leg_1=FloatingLeg(
            currency="EUR",
            schedule=schedule,
            notional=100.0,
            spread=0.0,
            basis_curve_key="EUR_BASIS",
            pay_receive=RECEIVE,
        ),
        leg_2=FixedLeg(
            currency="USD",
            schedule=schedule,
            notional=0.0,
            fixed_rate=0.0,
            pay_receive=PAY,
        ),
    )
    pricer = CrossCurrencySwapPricer()

    parallel = parallel_basis_curve_delta(
        pricer,
        swap,
        market,
        reporting_currency="EUR",
        basis_curve_key="EUR_BASIS",
        bump_size=1.0e-4,
    )
    bucketed = bucketed_basis_curve_delta(
        pricer,
        swap,
        market,
        reporting_currency="EUR",
        basis_curve_key="EUR_BASIS",
        bump_size=1.0e-4,
    )
    expected_bucketed = (100.0 * schedule.accrual_factor).reshape(1, -1)

    np.testing.assert_allclose(bucketed, expected_bucketed, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(bucketed.sum(axis=1), parallel, rtol=0.0, atol=1.0e-12)


def test_risk_report_includes_basis_spread_deltas() -> None:
    reference_date = np.datetime64("2025-12-31")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="3M",
    )
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.01])),
            "USD": flat_curve(reference_date, np.asarray([0.02])),
        },
        fx_rates={("EUR", "USD"): np.asarray([1.20])},
        basis_curves={
            "EUR_BASIS": term_basis_curve(
                reference_date,
                schedule.fixing_date,
                np.asarray([[0.0010, 0.0015, 0.0020, 0.0025]], dtype=np.float64),
            ),
        },
    )
    swap = CrossCurrencySwap(
        leg_1=FloatingLeg(
            currency="EUR",
            schedule=schedule,
            notional=100.0,
            spread=0.0,
            basis_spread=0.0,
            basis_curve_key="EUR_BASIS",
            pay_receive=RECEIVE,
        ),
        leg_2=FloatingLeg(
            currency="USD",
            schedule=schedule,
            notional=120.0,
            spread=0.0,
            basis_spread=0.0,
            pay_receive=PAY,
        ),
    )
    pricer = CrossCurrencySwapPricer()

    report = risk_report(pricer, swap, market, reporting_currency="EUR")

    assert (0, "basis_spread") in report.spread_deltas
    assert (1, "basis_spread") in report.spread_deltas
    assert "EUR_BASIS" in report.basis_curve_deltas
    assert report.spread_deltas[(0, "basis_spread")].shape == (1, schedule.period_count)
    assert report.basis_curve_deltas["EUR_BASIS"].shape == (1, schedule.period_count)


def test_interest_rate_swap_par_rate_reprices_to_zero() -> None:
    reference_date = np.datetime64("2026-01-01")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="3M",
    )
    market = Market(
        discount_curves={"EUR": flat_curve(reference_date, np.asarray([0.02]))},
        fx_rates={},
    )
    swap = InterestRateSwap(
        fixed_leg=FixedLeg(
            currency="EUR",
            schedule=schedule,
            notional=100.0,
            fixed_rate=0.0,
            pay_receive=RECEIVE,
        ),
        floating_leg=FloatingLeg(
            currency="EUR",
            schedule=schedule,
            notional=100.0,
            spread=0.0,
            pay_receive=PAY,
        ),
    )
    pricer = InterestRateSwapPricer()

    par_rate = pricer.solve_par_rate(swap, market)
    repriced = swap.with_fixed_leg(swap.fixed_leg.with_fixed_rate(par_rate[0, 0]))

    assert par_rate[0, 0] > 0.0
    np.testing.assert_allclose(
        pricer.present_value(repriced, market),
        np.zeros((1, 1)),
        rtol=0.0,
        atol=1.0e-12,
    )


def test_fx_forward_par_strike_reprices_to_zero() -> None:
    reference_date = np.datetime64("2026-01-01")
    settlement_date = np.datetime64("2027-01-01")
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.02])),
            "USD": flat_curve(reference_date, np.asarray([0.04])),
        },
        fx_rates={("EUR", "USD"): np.asarray([1.20])},
    )
    pricer = FXForwardPricer()

    par_forward = pricer.solve_forward_rate("EUR", "USD", settlement_date, market)
    forward = FXForward(
        base_currency="EUR",
        quote_currency="USD",
        settlement_date=settlement_date,
        base_notional=100.0,
        forward_rate=par_forward,
    )

    expected_forward = (
        market.fx_rate("EUR", "USD")
        * market.discount_curve("EUR").discount_factor(np.asarray([settlement_date], dtype="datetime64[D]"))[..., 0]
        / market.discount_curve("USD").discount_factor(np.asarray([settlement_date], dtype="datetime64[D]"))[..., 0]
    )

    np.testing.assert_allclose(par_forward, expected_forward, rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        pricer.present_value(forward, market, reporting_currency="EUR"),
        np.zeros((1, 1)),
        rtol=0.0,
        atol=1.0e-12,
    )


def test_fx_forward_net_settlement_cashflow_matches_forward_pnl() -> None:
    reference_date = np.datetime64("2026-01-01")
    settlement_date = np.datetime64("2026-04-01")
    market = Market(
        discount_curves={
            "EUR": flat_curve(reference_date, np.asarray([0.00])),
            "USD": flat_curve(reference_date, np.asarray([0.00])),
        },
        fx_rates={("EUR", "USD"): np.asarray([1.25])},
    )
    forward = FXForward(
        base_currency="EUR",
        quote_currency="USD",
        settlement_date=settlement_date,
        base_notional=100.0,
        forward_rate=1.20,
        settlement_type="net",
    )
    pricer = FXForwardPricer()

    blocks = pricer.cashflow_blocks(forward, market)

    assert len(blocks) == 1
    assert blocks[0].currency == "USD"
    np.testing.assert_allclose(
        blocks[0].amounts,
        np.asarray([[[5.0]]]),
        rtol=0.0,
        atol=1.0e-12,
    )


def test_floating_leg_uses_projection_curve_separately_from_discount_curve() -> None:
    reference_date = np.datetime64("2026-01-01")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=np.datetime64("2027-01-01"),
        frequency="12M",
    )
    market = Market(
        discount_curves={
            "EUR_OIS": flat_curve(reference_date, np.asarray([0.00])),
            "EUR_3M": flat_curve(reference_date, np.asarray([0.05])),
        },
        fx_rates={},
    )
    leg = FloatingLeg(
        currency="EUR",
        schedule=schedule,
        notional=100.0,
        spread=0.0,
        pay_receive=RECEIVE,
        projection_curve_key="EUR_3M",
        discount_curve_key="EUR_OIS",
    )
    pricer = CrossCurrencySwapPricer()

    forward = market.discount_curve("EUR_3M").forward_rate(
        schedule.accrual_start[:1],
        schedule.accrual_end[:1],
        leg.day_count,
    )[0, 0, 0]
    expected = np.asarray([[100.0 * forward * schedule.accrual_factor[0]]])

    np.testing.assert_allclose(
        pricer.leg_present_value_local(leg, market),
        expected,
        rtol=0.0,
        atol=1.0e-12,
    )
