from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xccy_swap import (
    BasisSpreadQuote,
    BestFitHedgeStrategy,
    CrossCurrencySwap,
    CrossCurrencySwapPricer,
    CurrencyCurveBootstrapSpec,
    FXForwardTemplate,
    FloatingLeg,
    HedgeUniverse,
    HullWhiteModel,
    InterestRateSwapTemplate,
    LognormalFXModel,
    MeanRevertingBasisModel,
    PAY,
    RECEIVE,
    SimpleXCCYSimulator,
    SwapRateQuote,
    build_multi_curve_market,
    default_multi_curve_risk_factors,
    explain_hedged_pnl,
    generate_schedule,
    run_hedge_backtest,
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


def multi_curve_market(reference_date: np.datetime64):
    return build_multi_curve_market(
        reference_date=reference_date,
        curve_specs=(
            CurrencyCurveBootstrapSpec(
                currency="EUR",
                discount_curve_key="EUR_OIS",
                discount_quotes=(
                    SwapRateQuote(np.datetime64("2026-10-01"), 0.0178, payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2027-04-01"), 0.0182, payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2027-10-01"), 0.0188, payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2028-04-01"), 0.0194, payment_frequency="6M"),
                ),
                projection_curve_key="EUR_3M",
                projection_quotes=(
                    SwapRateQuote(np.datetime64("2026-07-01"), 0.0208, payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2026-10-01"), 0.0210, payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-01-01"), 0.0214, payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-04-01"), 0.0218, payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-07-01"), 0.0220, payment_frequency="3M"),
                ),
                basis_curve_key="EUR_BASIS",
                basis_quotes=(
                    BasisSpreadQuote(np.datetime64("2026-07-01"), 0.0010),
                    BasisSpreadQuote(np.datetime64("2026-10-01"), 0.0012),
                    BasisSpreadQuote(np.datetime64("2027-01-01"), 0.0014),
                    BasisSpreadQuote(np.datetime64("2027-04-01"), 0.0013),
                    BasisSpreadQuote(np.datetime64("2027-07-01"), 0.0012),
                ),
            ),
            CurrencyCurveBootstrapSpec(
                currency="USD",
                discount_curve_key="USD_OIS",
                discount_quotes=(
                    SwapRateQuote(np.datetime64("2026-10-01"), 0.0378, payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2027-04-01"), 0.0384, payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2027-10-01"), 0.0390, payment_frequency="6M"),
                    SwapRateQuote(np.datetime64("2028-04-01"), 0.0395, payment_frequency="6M"),
                ),
                projection_curve_key="USD_3M",
                projection_quotes=(
                    SwapRateQuote(np.datetime64("2026-07-01"), 0.0410, payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2026-10-01"), 0.0416, payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-01-01"), 0.0420, payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-04-01"), 0.0424, payment_frequency="3M"),
                    SwapRateQuote(np.datetime64("2027-07-01"), 0.0426, payment_frequency="3M"),
                ),
            ),
        ),
        fx_rates={
            ("EUR", "USD"): np.asarray([1.10], dtype=np.float64),
        },
    )


def multi_curve_simulation(
    reference_date: np.datetime64,
    observation_dates: np.ndarray,
    n_paths: int,
    seed: int = 11,
):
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


def hedge_universe(short_schedule, long_schedule) -> HedgeUniverse:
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


def cumulative_mean_pnl(increments: np.ndarray) -> np.ndarray:
    return np.concatenate(([0.0], np.cumsum(np.mean(increments, axis=1))))


def average_step_std(increments: np.ndarray) -> float:
    return float(np.mean(np.std(increments, axis=1, ddof=1)))


def mean_abs_step_pnl(increments: np.ndarray) -> float:
    return float(np.mean(np.abs(increments)))


def final_cumulative_mean_pnl(increments: np.ndarray) -> float:
    return float(cumulative_mean_pnl(increments)[-1])


def render_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    widths = [
        max(len(header), *(len(str(row[index])) for row in rows))
        for index, header in enumerate(headers)
    ]
    header_line = " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers))
    separator = "-+-".join("-" * width for width in widths)
    body = [
        " | ".join(str(value).ljust(widths[index]) for index, value in enumerate(row))
        for row in rows
    ]
    return "\n".join([header_line, separator, *body])


def aggregate_hedge_usage(backtest, ordered_names: tuple[str, ...]) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for name in ordered_names:
        active_quantities = [
            step.quantities[name].reshape(-1)
            for step in backtest.hedge_steps
            if name in step.quantities
        ]
        if not active_quantities:
            continue
        quantity_vector = np.concatenate(active_quantities)
        rows.append(
            (
                name,
                f"{float(np.mean(quantity_vector)):,.0f}",
                f"{float(np.mean(np.abs(quantity_vector))):,.0f}",
                str(len(active_quantities)),
            )
        )
    return rows


def _annotate_bars(axis, values: list[float], scale: float, decimals: int = 0) -> None:
    offset = max(values) * 0.03 if values else 0.0
    for index, value in enumerate(values):
        axis.text(
            index,
            value + offset,
            f"{value / scale:.{decimals}f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def _annotate_horizontal_bars(axis, values: list[float], scale: float, decimals: int = 0) -> None:
    offset = max(values) * 0.03 if values else 0.0
    for index, value in enumerate(values):
        axis.text(
            value + offset,
            index,
            f"{value / scale:.{decimals}f}",
            va="center",
            ha="left",
            fontsize=9,
        )


def save_report_plot(
    output_path: Path,
    observation_dates: np.ndarray,
    mtm_risk_summary: dict[str, float],
    hedged_mtm_driver_risk: dict[str, float],
    total_return_cumulative_series: dict[str, np.ndarray],
    factor_cumulative_series: dict[str, np.ndarray],
) -> None:
    figure, axes = plt.subplot_mosaic(
        [["risk", "drivers"], ["total_return", "factors"]],
        figsize=(15, 10),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [0.9, 1.1]},
    )
    colors = {
        "Cash": "#355070",
        "Roll": "#6d597a",
        "Carry": "#b56576",
        "Domestic Rates": "#4f772d",
        "Foreign Rates": "#90a955",
        "FX": "#bc4749",
        "Basis": "#7b6d8d",
        "Sequential Residual": "#7d8597",
        "Swap MTM": "#1d3557",
        "Hedged MTM": "#2a9d8f",
        "Hedged Total Return": "#3a86ff",
        "First-Order Residual": "#d00000",
        "Cash + Roll": "#6c757d",
        "Factor Explain": "#8338ec",
    }

    million_formatter = FuncFormatter(lambda value, _: f"{value / 1_000_000:.1f}m")
    thousand_formatter = FuncFormatter(lambda value, _: f"{value / 1_000:.0f}k")

    risk_axis = axes["risk"]
    risk_labels = list(mtm_risk_summary)
    risk_values = [mtm_risk_summary[label] for label in risk_labels]
    risk_axis.bar(
        risk_labels,
        risk_values,
        color=[colors.get(label, "#457b9d") for label in risk_labels],
        width=0.68,
    )
    _annotate_bars(risk_axis, risk_values, scale=1_000.0, decimals=0)
    risk_axis.set_title("MTM Risk Reduction")
    risk_axis.set_ylabel("EUR")
    risk_axis.yaxis.set_major_formatter(thousand_formatter)
    risk_axis.grid(axis="y", alpha=0.25)

    driver_axis = axes["drivers"]
    sorted_driver_items = sorted(
        hedged_mtm_driver_risk.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    driver_labels = [label for label, _ in sorted_driver_items]
    driver_values = [value for _, value in sorted_driver_items]
    driver_axis.barh(
        driver_labels,
        driver_values,
        color=[colors.get(label, "#577590") for label in driver_labels],
        height=0.68,
    )
    _annotate_horizontal_bars(driver_axis, driver_values, scale=1_000.0, decimals=0)
    driver_axis.set_title("What Still Moves The Hedged MTM")
    driver_axis.set_xlabel("Average One-Step Std (EUR)")
    driver_axis.xaxis.set_major_formatter(thousand_formatter)
    driver_axis.grid(axis="x", alpha=0.25)
    driver_axis.invert_yaxis()

    total_return_axis = axes["total_return"]
    x_axis = np.arange(observation_dates.shape[0])
    x_labels = observation_dates.astype("datetime64[D]").astype(str)
    for label, series in total_return_cumulative_series.items():
        line_width = 2.8 if label == "Hedged Total Return" else 2.0
        line_style = "--" if label == "Cash + Roll" else "-"
        total_return_axis.plot(
            x_axis,
            series,
            label=label,
            color=colors[label],
            linewidth=line_width,
            linestyle=line_style,
            marker="o",
            markersize=5,
        )
        total_return_axis.text(
            x_axis[-1] + 0.06,
            series[-1],
            f"{series[-1] / 1_000_000:.2f}m",
            color=colors[label],
            va="center",
            fontsize=9,
        )
    total_return_axis.axhline(0.0, color="#666666", linewidth=1.0)
    total_return_axis.set_xticks(x_axis)
    total_return_axis.set_xticklabels(x_labels, rotation=0)
    total_return_axis.set_xlim(x_axis[0], x_axis[-1] + 0.8)
    total_return_axis.set_title("Cumulative Mean Total-Return Drivers Through Time")
    total_return_axis.set_ylabel("EUR")
    total_return_axis.yaxis.set_major_formatter(million_formatter)
    total_return_axis.grid(alpha=0.25)
    total_return_axis.legend(loc="best", ncol=2, frameon=False)

    factor_axis = axes["factors"]
    for label, series in factor_cumulative_series.items():
        line_width = 2.6 if label == "Factor Explain" else 2.0
        line_style = "--" if label == "Factor Explain" else "-"
        factor_axis.plot(
            x_axis,
            series,
            label=label,
            color=colors[label],
            linewidth=line_width,
            linestyle=line_style,
            marker="o",
            markersize=4,
        )
        factor_axis.text(
            x_axis[-1] + 0.06,
            series[-1],
            f"{series[-1] / 1_000:.0f}k",
            color=colors[label],
            va="center",
            fontsize=9,
        )
    factor_axis.axhline(0.0, color="#666666", linewidth=1.0)
    factor_axis.set_xticks(x_axis)
    factor_axis.set_xticklabels(x_labels, rotation=0)
    factor_axis.set_xlim(x_axis[0], x_axis[-1] + 0.8)
    factor_axis.set_title("Cumulative Mean Factor Contributions")
    factor_axis.set_ylabel("EUR")
    factor_axis.yaxis.set_major_formatter(thousand_formatter)
    factor_axis.grid(alpha=0.25)
    factor_axis.legend(loc="best", ncol=2, frameon=False)

    for axis in axes.values():
        axis.set_facecolor("#fbfbfa")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    reference_date = np.datetime64("2026-04-01")
    observation_dates = np.asarray(
        [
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
    long_hedge_schedule = generate_schedule(
        start_date=np.datetime64("2026-04-01"),
        end_date=np.datetime64("2027-04-01"),
        frequency="3M",
    )

    simulation = multi_curve_simulation(
        reference_date=reference_date,
        observation_dates=observation_dates,
        n_paths=512,
    )
    pricer = CrossCurrencySwapPricer()
    swap = xccy_swap(swap_schedule)
    strategy = BestFitHedgeStrategy(
        hedge_universe=hedge_universe(short_hedge_schedule, long_hedge_schedule),
        risk_factors=default_multi_curve_risk_factors(simulation, reporting_currency="EUR"),
        instrument_penalties={
            "EUR 6M IRS": 1.00,
            "EUR 12M IRS": 1.15,
            "USD 6M IRS": 1.00,
            "USD 12M IRS": 1.15,
            "EURUSD Roll": 0.85,
        },
        ridge=1.0e-6,
    )
    backtest = run_hedge_backtest(
        target_instrument=swap,
        target_pricer=pricer,
        simulation_result=simulation,
        reporting_currency="EUR",
        hedging_strategy=strategy,
    )
    attribution = explain_hedged_pnl(
        target_instrument=swap,
        target_pricer=pricer,
        simulation_result=simulation,
        reporting_currency="EUR",
        hedging_strategy=strategy,
        backtest_result=backtest,
    )

    sequential_reconciliation_error = float(
        np.max(
            np.abs(
                attribution.portfolio_increment
                - (
                    attribution.cash_increment
                    + attribution.roll_increment
                    + attribution.carry_increment
                    + attribution.domestic_rates_increment
                    + attribution.foreign_rates_increment
                    + attribution.fx_increment
                    + attribution.basis_increment
                    + attribution.sequential_residual_increment
                )
            )
        )
    )
    benchmark_reconciliation_error = float(
        np.max(
            np.abs(
                attribution.portfolio_increment
                - (
                    attribution.cash_increment
                    + attribution.roll_increment
                    + attribution.carry_increment
                    + attribution.first_order_domestic_rates_increment
                    + attribution.first_order_foreign_rates_increment
                    + attribution.first_order_fx_increment
                    + attribution.first_order_basis_increment
                    + attribution.first_order_residual_increment
                )
            )
        )
    )

    swap_mtm_increment = backtest.target_total_increments - backtest.target_cash_increments
    hedged_mtm_increment = attribution.portfolio_increment - attribution.cash_increment
    swap_mtm_std = average_step_std(swap_mtm_increment)
    hedged_mtm_std = average_step_std(hedged_mtm_increment)
    sequential_residual_std = average_step_std(attribution.sequential_residual_increment)
    first_order_residual_std = average_step_std(attribution.first_order_residual_increment)

    if sequential_reconciliation_error > 1.0e-9 or benchmark_reconciliation_error > 1.0e-9:
        raise RuntimeError("PnL attribution failed reconciliation checks")
    if hedged_mtm_std >= swap_mtm_std:
        raise RuntimeError("Hedge construction did not reduce MTM risk")
    if sequential_residual_std >= first_order_residual_std:
        raise RuntimeError("Sequential explain should outperform the first-order benchmark")

    mtm_risk_summary = {
        "Swap MTM": swap_mtm_std,
        "Hedged MTM": hedged_mtm_std,
        "First-Order Residual": first_order_residual_std,
        "Sequential Residual": sequential_residual_std,
    }

    hedged_mtm_driver_risk = {
        "Roll": average_step_std(attribution.roll_increment),
        "Domestic Rates": average_step_std(attribution.domestic_rates_increment),
        "Foreign Rates": average_step_std(attribution.foreign_rates_increment),
        "FX": average_step_std(attribution.fx_increment),
        "Basis": average_step_std(attribution.basis_increment),
        "Carry": average_step_std(attribution.carry_increment),
    }

    total_return_cumulative_series = {
        "Hedged Total Return": cumulative_mean_pnl(attribution.portfolio_increment),
        "Cash": cumulative_mean_pnl(attribution.cash_increment),
        "Roll": cumulative_mean_pnl(attribution.roll_increment),
        "Cash + Roll": cumulative_mean_pnl(
            attribution.cash_increment + attribution.roll_increment
        ),
    }
    factor_cumulative_series = {
        "Domestic Rates": cumulative_mean_pnl(attribution.domestic_rates_increment),
        "Foreign Rates": cumulative_mean_pnl(attribution.foreign_rates_increment),
        "FX": cumulative_mean_pnl(attribution.fx_increment),
        "Basis": cumulative_mean_pnl(attribution.basis_increment),
        "Factor Explain": cumulative_mean_pnl(
            attribution.domestic_rates_increment
            + attribution.foreign_rates_increment
            + attribution.fx_increment
            + attribution.basis_increment
        ),
    }

    summary_rows = [
        (
            "Swap MTM",
            f"{final_cumulative_mean_pnl(swap_mtm_increment):,.2f}",
            f"{mean_abs_step_pnl(swap_mtm_increment):,.2f}",
            f"{swap_mtm_std:,.2f}",
        ),
        (
            "Hedged MTM",
            f"{final_cumulative_mean_pnl(hedged_mtm_increment):,.2f}",
            f"{mean_abs_step_pnl(hedged_mtm_increment):,.2f}",
            f"{hedged_mtm_std:,.2f}",
        ),
        (
            "Hedged Total Return",
            f"{final_cumulative_mean_pnl(attribution.portfolio_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.portfolio_increment):,.2f}",
            f"{average_step_std(attribution.portfolio_increment):,.2f}",
        ),
        (
            "Cash",
            f"{final_cumulative_mean_pnl(attribution.cash_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.cash_increment):,.2f}",
            f"{average_step_std(attribution.cash_increment):,.2f}",
        ),
        (
            "Roll",
            f"{final_cumulative_mean_pnl(attribution.roll_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.roll_increment):,.2f}",
            f"{average_step_std(attribution.roll_increment):,.2f}",
        ),
        (
            "Carry",
            f"{final_cumulative_mean_pnl(attribution.carry_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.carry_increment):,.2f}",
            f"{average_step_std(attribution.carry_increment):,.2f}",
        ),
        (
            "Domestic Rates",
            f"{final_cumulative_mean_pnl(attribution.domestic_rates_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.domestic_rates_increment):,.2f}",
            f"{average_step_std(attribution.domestic_rates_increment):,.2f}",
        ),
        (
            "Foreign Rates",
            f"{final_cumulative_mean_pnl(attribution.foreign_rates_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.foreign_rates_increment):,.2f}",
            f"{average_step_std(attribution.foreign_rates_increment):,.2f}",
        ),
        (
            "FX",
            f"{final_cumulative_mean_pnl(attribution.fx_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.fx_increment):,.2f}",
            f"{average_step_std(attribution.fx_increment):,.2f}",
        ),
        (
            "Basis",
            f"{final_cumulative_mean_pnl(attribution.basis_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.basis_increment):,.2f}",
            f"{average_step_std(attribution.basis_increment):,.2f}",
        ),
        (
            "Sequential Residual",
            f"{final_cumulative_mean_pnl(attribution.sequential_residual_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.sequential_residual_increment):,.2f}",
            f"{sequential_residual_std:,.2f}",
        ),
        (
            "First-Order Residual",
            f"{final_cumulative_mean_pnl(attribution.first_order_residual_increment):,.2f}",
            f"{mean_abs_step_pnl(attribution.first_order_residual_increment):,.2f}",
            f"{first_order_residual_std:,.2f}",
        ),
    ]

    hedge_rows = aggregate_hedge_usage(
        backtest,
        (
            "EUR 6M IRS",
            "EUR 12M IRS",
            "USD 6M IRS",
            "USD 12M IRS",
            "EURUSD Roll",
        ),
    )

    output_path = Path(__file__).resolve().parent / "output" / "hedge_xccy_swap_attribution.png"
    save_report_plot(
        output_path=output_path,
        observation_dates=observation_dates,
        mtm_risk_summary=mtm_risk_summary,
        hedged_mtm_driver_risk=hedged_mtm_driver_risk,
        total_return_cumulative_series=total_return_cumulative_series,
        factor_cumulative_series=factor_cumulative_series,
    )

    print(f"Initial swap PV mean (EUR): {backtest.target_values[0].mean():,.2f}")
    print(f"Monte Carlo paths: {backtest.target_values.shape[1]}")
    print(f"Attribution plot: {output_path}")
    print(
        "Explain checks: "
        f"sequential={sequential_reconciliation_error:.3e}, "
        f"first_order={benchmark_reconciliation_error:.3e}"
    )
    print(
        "Risk story: "
        f"swap MTM std={swap_mtm_std:,.0f}, "
        f"hedged MTM std={hedged_mtm_std:,.0f}, "
        f"basis std={average_step_std(attribution.basis_increment):,.0f}, "
        f"seq residual std={sequential_residual_std:,.0f}, "
        f"1st-order residual std={first_order_residual_std:,.0f}"
    )
    print()
    print(
        render_table(
            headers=(
                "Bucket",
                "Final Cum Mean PnL (EUR)",
                "Mean Abs One-Step PnL (EUR)",
                "Avg Step Std (EUR)",
            ),
            rows=summary_rows,
        )
    )
    print()
    print(
        render_table(
            headers=(
                "Hedge Instrument",
                "Mean Signed Qty",
                "Mean Abs Qty",
                "Active Steps",
            ),
            rows=hedge_rows,
        )
    )


if __name__ == "__main__":
    main()
