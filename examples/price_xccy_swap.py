from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xccy_swap import (
    BasisSpreadQuote,
    CrossCurrencySwap,
    CrossCurrencySwapPricer,
    CurrencyCurveBootstrapSpec,
    FixedLeg,
    FloatingLeg,
    ForwardRateFixings,
    Market,
    PAY,
    RECEIVE,
    SwapRateQuote,
    bucketed_basis_curve_delta,
    build_multi_curve_market,
    generate_schedule,
    parallel_curve_delta,
    risk_report,
)


def built_market(reference_date: np.datetime64):
    return build_multi_curve_market(
        reference_date=reference_date,
        curve_specs=(
            CurrencyCurveBootstrapSpec(
                currency="EUR",
                discount_curve_key="EUR_OIS",
                discount_quotes=(
                    SwapRateQuote(np.datetime64("2026-10-01"), np.asarray([0.0180, 0.0195]), payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2027-04-01"), np.asarray([0.0184, 0.0199]), payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2027-10-01"), np.asarray([0.0190, 0.0204]), payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2028-04-01"), np.asarray([0.0196, 0.0210]), payment_frequency="6M"),
                ),
                projection_curve_key="EUR_3M",
                projection_quotes=(
                    SwapRateQuote(np.datetime64("2026-07-01"), np.asarray([0.0206, 0.0220]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2026-10-01"), np.asarray([0.0210, 0.0224]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-01-01"), np.asarray([0.0213, 0.0227]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-04-01"), np.asarray([0.0216, 0.0230]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-07-01"), np.asarray([0.0219, 0.0233]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-10-01"), np.asarray([0.0221, 0.0235]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2028-01-01"), np.asarray([0.0223, 0.0237]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2028-04-01"), np.asarray([0.0225, 0.0239]), payment_frequency="3M"),
                ),
                basis_curve_key="EUR_BASIS",
                basis_quotes=(
                    BasisSpreadQuote(np.datetime64("2026-07-01"), np.asarray([0.0010, 0.0012])),
                    BasisSpreadQuote(np.datetime64("2026-10-01"), np.asarray([0.0015, 0.0017])),
                    BasisSpreadQuote(np.datetime64("2027-01-01"), np.asarray([0.0020, 0.0022])),
                    BasisSpreadQuote(np.datetime64("2027-04-01"), np.asarray([0.0025, 0.0027])),
                    BasisSpreadQuote(np.datetime64("2027-07-01"), np.asarray([0.0025, 0.0027])),
                    BasisSpreadQuote(np.datetime64("2027-10-01"), np.asarray([0.0020, 0.0022])),
                    BasisSpreadQuote(np.datetime64("2028-01-01"), np.asarray([0.0015, 0.0017])),
                    BasisSpreadQuote(np.datetime64("2028-04-01"), np.asarray([0.0010, 0.0012])),
                ),
            ),
            CurrencyCurveBootstrapSpec(
                currency="USD",
                discount_curve_key="USD_OIS",
                discount_quotes=(
                    SwapRateQuote(np.datetime64("2026-10-01"), np.asarray([0.0380, 0.0395]), payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2027-04-01"), np.asarray([0.0386, 0.0400]), payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2027-10-01"), np.asarray([0.0392, 0.0406]), payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2028-04-01"), np.asarray([0.0398, 0.0412]), payment_frequency="6M"),
                ),
                projection_curve_key="USD_3M",
                projection_quotes=(
                    SwapRateQuote(np.datetime64("2026-07-01"), np.asarray([0.0408, 0.0422]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2026-10-01"), np.asarray([0.0412, 0.0426]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-01-01"), np.asarray([0.0415, 0.0429]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-04-01"), np.asarray([0.0418, 0.0432]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-07-01"), np.asarray([0.0421, 0.0435]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-10-01"), np.asarray([0.0423, 0.0437]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2028-01-01"), np.asarray([0.0425, 0.0439]), payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2028-04-01"), np.asarray([0.0427, 0.0441]), payment_frequency="3M"),
                ),
            ),
        ),
        fx_rates={
            ("EUR", "USD"): np.asarray([1.10, 1.12], dtype=np.float64),
        },
    )


def single_path_market(market: Market, path_index: int = 0) -> Market:
    curves = {
        key: curve.with_discount_factors(curve.discount_factors[:, path_index : path_index + 1])
        for key, curve in market.discount_curves.items()
    }
    basis_curves = {
        key: curve.with_spreads(curve.spreads[:, path_index : path_index + 1])
        for key, curve in market.basis_curves.items()
    }
    fx_rates = {
        pair: values[:, path_index : path_index + 1]
        for pair, values in market.fx_rates.items()
    }
    forward_fixings = {
        key: ForwardRateFixings(
            start_dates=fixings.start_dates,
            end_dates=fixings.end_dates,
            rates=fixings.rates[:, path_index : path_index + 1],
        )
        for key, fixings in market.forward_fixings.items()
    }
    return Market(
        discount_curves=curves,
        fx_rates=fx_rates,
        basis_curves=basis_curves,
        forward_fixings=forward_fixings,
    )


def main() -> None:
    reference_date = np.datetime64("2026-04-01")
    schedule = generate_schedule(
        start_date=np.datetime64("2026-04-01"),
        end_date=np.datetime64("2028-04-01"),
        frequency="3M",
    )
    market = built_market(reference_date)

    fixed_fixed = CrossCurrencySwap(
        leg_1=FixedLeg(
            currency="EUR",
            schedule=schedule,
            notional=100_000_000.0,
            fixed_rate=0.0240,
            pay_receive=RECEIVE,
            discount_curve_key="EUR_OIS",
        ),
        leg_2=FixedLeg(
            currency="USD",
            schedule=schedule,
            notional=110_000_000.0,
            fixed_rate=0.0440,
            pay_receive=PAY,
            discount_curve_key="USD_OIS",
        ),
    )

    float_float = CrossCurrencySwap(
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

    pricer = CrossCurrencySwapPricer()
    fixed_fixed_pv = pricer.present_value(fixed_fixed, market, reporting_currency="EUR")
    float_float_pv = pricer.present_value(float_float, market, reporting_currency="EUR")

    deterministic_market = single_path_market(market, path_index=0)

    par_spread = pricer.solve_par_spread(
        float_float,
        deterministic_market,
        reporting_currency="EUR",
        leg_index=0,
    )
    risks = risk_report(
        pricer,
        fixed_fixed,
        deterministic_market,
        reporting_currency="EUR",
    )

    print(f"Built market curves: {tuple(market.discount_curves)}")
    print(f"Fixed-fixed PV by path (EUR): {fixed_fixed_pv[0]}")
    print(f"Float-float PV by path (EUR): {float_float_pv[0]}")
    print(f"Par spread on EUR floating leg (bp): {par_spread[0, 0] * 10_000:.2f}")
    print(
        "Parallel EUR OIS curve delta (EUR per 1.0): "
        f"{parallel_curve_delta(pricer, fixed_fixed, deterministic_market, 'EUR', 'EUR_OIS')[0]:,.2f}"
    )
    print(
        "Bucketed EUR basis-curve delta: "
        f"{bucketed_basis_curve_delta(pricer, float_float, deterministic_market, 'EUR', 'EUR_BASIS')[0]}"
    )
    print(f"FX delta dPV/d(EURUSD): {risks.fx_deltas[('USD', 'EUR')][0]:,.2f}")


if __name__ == "__main__":
    main()
