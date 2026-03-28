from __future__ import annotations

import numpy as np

from xccy_swap import (
    ACT_365F,
    BasisSpreadQuote,
    CurrencyCurveBootstrapSpec,
    DiscountCurve,
    FixedLeg,
    FloatingLeg,
    InterestRateSwap,
    InterestRateSwapPricer,
    Market,
    PAY,
    RECEIVE,
    SwapRateQuote,
    build_basis_curve_from_quotes,
    build_discount_curve_from_swap_quotes,
    build_multi_curve_market,
    build_projection_curve_from_swap_quotes,
    generate_schedule,
    year_fraction,
)


def flat_curve(
    reference_date: np.datetime64,
    zero_rates_by_path: np.ndarray,
    currency: str,
) -> DiscountCurve:
    node_dates = np.asarray(
        ["2026-07-01", "2027-01-01", "2028-01-01", "2029-01-01"],
        dtype="datetime64[D]",
    )
    times = year_fraction(reference_date, node_dates, ACT_365F)
    discount_factors = np.exp(-zero_rates_by_path[np.newaxis, :, np.newaxis] * times[np.newaxis, np.newaxis, :])
    return DiscountCurve(
        reference_date=reference_date,
        node_dates=node_dates,
        discount_factors=discount_factors,
        currency=currency,
    )


def build_swap_for_quote(
    currency: str,
    end_date: np.datetime64,
    frequency: str,
    fixed_rate: np.ndarray | float,
    discount_curve_key: str,
    projection_curve_key: str,
) -> InterestRateSwap:
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-01"),
        end_date=end_date,
        frequency=frequency,
    )
    fixed_rate_array = np.asarray(fixed_rate, dtype=np.float64)
    if fixed_rate_array.ndim == 0:
        normalized_fixed_rate = float(fixed_rate_array)
    elif fixed_rate_array.ndim == 1:
        normalized_fixed_rate = np.repeat(
            fixed_rate_array[np.newaxis, :, np.newaxis],
            schedule.period_count,
            axis=-1,
        )
    elif fixed_rate_array.ndim == 2:
        normalized_fixed_rate = np.repeat(
            fixed_rate_array[..., np.newaxis],
            schedule.period_count,
            axis=-1,
        )
    else:
        normalized_fixed_rate = fixed_rate_array
    return InterestRateSwap(
        fixed_leg=FixedLeg(
            currency=currency,
            schedule=schedule,
            notional=1.0,
            fixed_rate=normalized_fixed_rate,
            pay_receive=RECEIVE,
            discount_curve_key=discount_curve_key,
        ),
        floating_leg=FloatingLeg(
            currency=currency,
            schedule=schedule,
            notional=1.0,
            pay_receive=PAY,
            discount_curve_key=discount_curve_key,
            projection_curve_key=projection_curve_key,
        ),
    )


def par_quote_from_market(
    currency: str,
    end_date: np.datetime64,
    frequency: str,
    market: Market,
    discount_curve_key: str,
    projection_curve_key: str,
) -> np.ndarray:
    pricer = InterestRateSwapPricer()
    par_swap = build_swap_for_quote(
        currency=currency,
        end_date=end_date,
        frequency=frequency,
        fixed_rate=0.0,
        discount_curve_key=discount_curve_key,
        projection_curve_key=projection_curve_key,
    )
    return pricer.solve_par_rate(par_swap, market)[0]


def test_discount_curve_bootstrap_reprices_par_swap_quotes() -> None:
    reference_date = np.datetime64("2026-01-01")
    true_curve = flat_curve(reference_date, np.asarray([0.0200, 0.0230]), "EUR")
    true_market = Market(discount_curves={"EUR_OIS": true_curve}, fx_rates={})
    maturities = (
        np.datetime64("2026-07-01"),
        np.datetime64("2027-01-01"),
        np.datetime64("2027-07-01"),
        np.datetime64("2028-01-01"),
    )
    quotes = tuple(
        SwapRateQuote(
            end_date=maturity,
            rate=par_quote_from_market("EUR", maturity, "6M", true_market, "EUR_OIS", "EUR_OIS"),
            payment_frequency="6M",
        )
        for maturity in maturities
    )

    bootstrapped_curve = build_discount_curve_from_swap_quotes(reference_date, "EUR", quotes)
    bootstrapped_market = Market(discount_curves={"EUR_OIS": bootstrapped_curve}, fx_rates={})
    pricer = InterestRateSwapPricer()

    for quote in quotes:
        swap = build_swap_for_quote("EUR", quote.end_date, "6M", quote.rate[0], "EUR_OIS", "EUR_OIS")
        np.testing.assert_allclose(
            pricer.present_value(swap, bootstrapped_market, "EUR"),
            np.zeros((1, 2)),
            rtol=0.0,
            atol=1.0e-10,
        )


def test_projection_curve_bootstrap_reprices_par_irs_quotes_under_discount_curve() -> None:
    reference_date = np.datetime64("2026-01-01")
    true_discount_curve = flat_curve(reference_date, np.asarray([0.0180, 0.0200]), "EUR")
    true_projection_curve = flat_curve(reference_date, np.asarray([0.0220, 0.0240]), "EUR")
    true_market = Market(
        discount_curves={
            "EUR_OIS": true_discount_curve,
            "EUR_3M": true_projection_curve,
        },
        fx_rates={},
    )

    ois_quotes = tuple(
        SwapRateQuote(
            end_date=maturity,
            rate=par_quote_from_market("EUR", maturity, "6M", true_market, "EUR_OIS", "EUR_OIS"),
            payment_frequency="6M",
        )
        for maturity in (np.datetime64("2026-07-01"), np.datetime64("2027-01-01"))
    )
    discount_curve = build_discount_curve_from_swap_quotes(reference_date, "EUR", ois_quotes)

    projection_quotes = tuple(
        SwapRateQuote(
            end_date=maturity,
            rate=par_quote_from_market("EUR", maturity, "3M", true_market, "EUR_OIS", "EUR_3M"),
            payment_frequency="3M",
        )
        for maturity in (
            np.datetime64("2026-04-01"),
            np.datetime64("2026-07-01"),
            np.datetime64("2026-10-01"),
            np.datetime64("2027-01-01"),
        )
    )
    projection_curve = build_projection_curve_from_swap_quotes(
        reference_date,
        "EUR",
        discount_curve,
        projection_quotes,
    )
    market = Market(
        discount_curves={
            "EUR_OIS": discount_curve,
            "EUR_3M": projection_curve,
        },
        fx_rates={},
    )
    pricer = InterestRateSwapPricer()

    for quote in projection_quotes:
        swap = build_swap_for_quote("EUR", quote.end_date, "3M", quote.rate[0], "EUR_OIS", "EUR_3M")
        np.testing.assert_allclose(
            pricer.present_value(swap, market, "EUR"),
            np.zeros((1, 2)),
            rtol=0.0,
            atol=1.0e-10,
        )


def test_multi_curve_market_builder_supports_vectorized_quotes_and_basis() -> None:
    reference_date = np.datetime64("2026-01-01")
    eur_discount_curve = flat_curve(reference_date, np.asarray([0.0180, 0.0200]), "EUR")
    eur_projection_curve = flat_curve(reference_date, np.asarray([0.0210, 0.0230]), "EUR")
    usd_discount_curve = flat_curve(reference_date, np.asarray([0.0380, 0.0400]), "USD")
    usd_projection_curve = flat_curve(reference_date, np.asarray([0.0420, 0.0440]), "USD")
    true_market = Market(
        discount_curves={
            "EUR_OIS": eur_discount_curve,
            "EUR_3M": eur_projection_curve,
            "USD_OIS": usd_discount_curve,
            "USD_3M": usd_projection_curve,
        },
        fx_rates={("EUR", "USD"): np.asarray([1.10, 1.12])},
    )

    def ois_quotes(currency: str, curve_key: str) -> tuple[SwapRateQuote, ...]:
        return tuple(
            SwapRateQuote(
                end_date=maturity,
                rate=par_quote_from_market(currency, maturity, "6M", true_market, curve_key, curve_key),
                payment_frequency="6M",
            )
            for maturity in (np.datetime64("2026-07-01"), np.datetime64("2027-01-01"))
        )

    def projection_quotes(currency: str, discount_curve_key: str, projection_curve_key: str) -> tuple[SwapRateQuote, ...]:
        return tuple(
            SwapRateQuote(
                end_date=maturity,
                rate=par_quote_from_market(currency, maturity, "3M", true_market, discount_curve_key, projection_curve_key),
                payment_frequency="3M",
            )
            for maturity in (
                np.datetime64("2026-04-01"),
                np.datetime64("2026-07-01"),
                np.datetime64("2026-10-01"),
                np.datetime64("2027-01-01"),
            )
        )

    market = build_multi_curve_market(
        reference_date=reference_date,
        curve_specs=(
            CurrencyCurveBootstrapSpec(
                currency="EUR",
                discount_curve_key="EUR_OIS",
                discount_quotes=ois_quotes("EUR", "EUR_OIS"),
                projection_curve_key="EUR_3M",
                projection_quotes=projection_quotes("EUR", "EUR_OIS", "EUR_3M"),
                basis_curve_key="EUR_BASIS",
                basis_quotes=(
                    BasisSpreadQuote(np.datetime64("2026-07-01"), np.asarray([0.0010, 0.0012])),
                    BasisSpreadQuote(np.datetime64("2027-01-01"), np.asarray([0.0014, 0.0016])),
                ),
            ),
            CurrencyCurveBootstrapSpec(
                currency="USD",
                discount_curve_key="USD_OIS",
                discount_quotes=ois_quotes("USD", "USD_OIS"),
                projection_curve_key="USD_3M",
                projection_quotes=projection_quotes("USD", "USD_OIS", "USD_3M"),
            ),
        ),
        fx_rates={("EUR", "USD"): np.asarray([1.10, 1.12])},
    )

    assert set(market.discount_curves) == {"EUR_OIS", "EUR_3M", "USD_OIS", "USD_3M"}
    assert set(market.basis_curves) == {"EUR_BASIS"}
    assert market.discount_curve("EUR_OIS").discount_factors.shape[:2] == (1, 2)
    np.testing.assert_allclose(
        market.basis_curve("EUR_BASIS").spread(np.asarray(["2026-07-01", "2027-01-01"], dtype="datetime64[D]"))[0],
        np.asarray([[0.0010, 0.0014], [0.0012, 0.0016]]),
        rtol=0.0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        market.fx_rate("USD", "EUR"),
        1.0 / np.asarray([[1.10, 1.12]]),
        rtol=0.0,
        atol=1.0e-12,
    )

    pricer = InterestRateSwapPricer()
    eur_swap = build_swap_for_quote("EUR", np.datetime64("2027-01-01"), "3M", 0.0, "EUR_OIS", "EUR_3M")
    eur_par_rate = pricer.solve_par_rate(eur_swap, market)
    eur_quoted_swap = build_swap_for_quote("EUR", np.datetime64("2027-01-01"), "3M", eur_par_rate[0], "EUR_OIS", "EUR_3M")
    np.testing.assert_allclose(
        pricer.present_value(eur_quoted_swap, market, "EUR"),
        np.zeros((1, 2)),
        rtol=0.0,
        atol=1.0e-10,
    )


def test_basis_curve_builder_reproduces_quote_nodes() -> None:
    reference_date = np.datetime64("2026-01-01")
    curve = build_basis_curve_from_quotes(
        reference_date=reference_date,
        basis_curve_key="EUR_BASIS",
        quotes=(
            BasisSpreadQuote(np.datetime64("2026-07-01"), np.asarray([0.0010, 0.0015])),
            BasisSpreadQuote(np.datetime64("2027-01-01"), np.asarray([0.0020, 0.0025])),
        ),
    )

    np.testing.assert_allclose(
        curve.spread(np.asarray(["2026-07-01", "2027-01-01"], dtype="datetime64[D]"))[0],
        np.asarray([[0.0010, 0.0020], [0.0015, 0.0025]]),
        rtol=0.0,
        atol=1.0e-12,
    )
