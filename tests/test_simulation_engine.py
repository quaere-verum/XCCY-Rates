from __future__ import annotations

import numpy as np

from xccy_swap import (
    ACT_360,
    ACT_365F,
    BasisCurve,
    CrossCurrencySwap,
    CrossCurrencySwapPricer,
    DiscountCurve,
    FixedLeg,
    FloatingLeg,
    HullWhiteModel,
    LognormalFXModel,
    Market,
    MeanRevertingBasisModel,
    PAY,
    RECEIVE,
    SimpleXCCYSimulator,
    generate_schedule,
    year_fraction,
)


def flat_curve(
    reference_date: np.datetime64,
    zero_rate: float,
    currency: str,
) -> DiscountCurve:
    node_dates = np.asarray(
        ["2027-03-29", "2028-03-29", "2029-03-29"],
        dtype="datetime64[D]",
    )
    times = year_fraction(reference_date, node_dates, ACT_365F)
    return DiscountCurve(
        reference_date=reference_date,
        node_dates=node_dates,
        discount_factors=np.exp(-zero_rate * times),
        currency=currency,
    )


def base_market(reference_date: np.datetime64) -> Market:
    return Market(
        discount_curves={
            "EUR": flat_curve(reference_date, 0.0200, "EUR"),
            "USD": flat_curve(reference_date, 0.0400, "USD"),
        },
        fx_rates={
            ("EUR", "USD"): np.asarray([1.10], dtype=np.float64),
        },
        basis_curves={
            "EUR_BASIS": BasisCurve(
                reference_date=reference_date,
                node_dates=np.asarray(
                    ["2026-07-01", "2027-01-01", "2027-07-01", "2028-01-01"],
                    dtype="datetime64[D]",
                ),
                spreads=np.asarray([[0.0010, 0.0014, 0.0012, 0.0010]], dtype=np.float64),
                key="EUR_BASIS",
            ),
        },
    )


def simulator(reference_date: np.datetime64, observation_dates: np.ndarray, seed: int = 7) -> SimpleXCCYSimulator:
    return SimpleXCCYSimulator(
        base_market=base_market(reference_date),
        observation_dates=observation_dates,
        curve_models={
            "EUR": HullWhiteModel(curve_key="EUR", mean_reversion=0.15, volatility=0.010),
            "USD": HullWhiteModel(curve_key="USD", mean_reversion=0.12, volatility=0.012),
        },
        fx_models={
            ("EUR", "USD"): LognormalFXModel(
                pair=("EUR", "USD"),
                base_curve_key="EUR",
                quote_curve_key="USD",
                volatility=0.10,
            ),
        },
        basis_models={
            "EUR_BASIS": MeanRevertingBasisModel(
                basis_curve_key="EUR_BASIS",
                mean_reversion=0.30,
                volatility=0.002,
                term_decay=0.50,
            ),
        },
        seed=seed,
    )


def test_simple_xccy_simulator_produces_consistent_market_paths() -> None:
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

    simulation = simulator(reference_date, observation_dates).simulate(n_paths=64)

    assert len(simulation.markets) == observation_dates.shape[0]
    assert simulation.market_at(2).discount_curve("EUR").discount_factors.shape[:2] == (1, 64)
    assert simulation.market_at(2).discount_curve("USD").discount_factors.shape[:2] == (1, 64)
    assert np.all(simulation.market_at(2).discount_curve("EUR").discount_factors > 0.0)
    assert np.all(simulation.market_at(2).basis_curve("EUR_BASIS").spreads.shape[:2] == (1, 64))

    pair = ("EUR", "USD")
    step_index = 2
    node_dates = simulation.fx_forward_node_dates[pair]
    market = simulation.market_at(step_index)
    expected_forward = (
        simulation.fx_spots[pair][step_index][:, np.newaxis]
        * market.discount_curve("EUR").discount_factor(node_dates)[0]
        / market.discount_curve("USD").discount_factor(node_dates)[0]
    )

    np.testing.assert_allclose(
        simulation.fx_forward_curves[pair][step_index],
        expected_forward,
        rtol=0.0,
        atol=1.0e-12,
    )


def test_swap_markets_freeze_realized_fixings_after_fixing_date() -> None:
    reference_date = np.datetime64("2026-03-27")
    observation_dates = np.asarray(
        [
            "2026-03-27",
            "2026-04-01",
            "2026-05-15",
            "2026-07-01",
        ],
        dtype="datetime64[D]",
    )
    schedule = generate_schedule(
        start_date=np.datetime64("2026-04-01"),
        end_date=np.datetime64("2026-10-01"),
        frequency="3M",
    )
    swap = CrossCurrencySwap(
        leg_1=FloatingLeg(
            currency="EUR",
            schedule=schedule,
            notional=100_000_000.0,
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

    simulation = simulator(reference_date, observation_dates, seed=11).simulate(n_paths=64)
    valuation_markets = simulation.markets_for_swap(swap)
    pricer = CrossCurrencySwapPricer()

    first_coupon_fixing = simulation.market_at(1).discount_curve("EUR").forward_rate(
        schedule.accrual_start[:1],
        schedule.accrual_end[:1],
        ACT_360,
    )[0, :, 0]
    fixed_coupon_amount = pricer.leg_cashflows(swap.leg_1, valuation_markets[2]).amounts[0, :, 0]
    raw_coupon_amount = pricer.leg_cashflows(swap.leg_1, simulation.market_at(2)).amounts[0, :, 0]

    accrual = schedule.accrual_factor[0]
    notional = swap.leg_1.notional[0, 0, 0]
    fixed_coupon_rate = fixed_coupon_amount / (notional * accrual)
    raw_coupon_rate = raw_coupon_amount / (notional * accrual)

    np.testing.assert_allclose(
        fixed_coupon_rate,
        first_coupon_fixing,
        rtol=0.0,
        atol=1.0e-12,
    )
    assert np.max(np.abs(raw_coupon_rate - first_coupon_fixing)) > 1.0e-6
