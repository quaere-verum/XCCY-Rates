from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..instruments.base import Instrument
from ..instruments.products import FloatingLeg
from ..market_data.fixings import ForwardRateFixings
from ..market_data.market import Market
from ..pricing.base import BasePricer
from ..simulation.engine import SimulationResult
from .base import HedgeTrade, RiskFactor
from .strategies import BestFitHedgeStrategy, HedgeStepResult


@dataclass(frozen=True)
class PortfolioHedgeBacktestResult:
    reporting_currency: str
    observation_dates: NDArray[np.datetime64]
    target_values: NDArray[np.float64]
    target_cash_increments: NDArray[np.float64]
    target_total_increments: NDArray[np.float64]
    hedge_steps: tuple[HedgeStepResult, ...]
    hedge_value_increments: dict[str, NDArray[np.float64]]
    hedge_cash_increments: dict[str, NDArray[np.float64]]
    hedge_total_increments: dict[str, NDArray[np.float64]]
    unhedged_pnl: NDArray[np.float64]
    hedged_pnl: NDArray[np.float64]


@dataclass(frozen=True)
class PortfolioPnLExplain:
    observation_dates: NDArray[np.datetime64]
    target_total_increment: NDArray[np.float64]
    portfolio_increment: NDArray[np.float64]
    cash_increment: NDArray[np.float64]
    roll_increment: NDArray[np.float64]
    carry_increment: NDArray[np.float64]
    domestic_rates_increment: NDArray[np.float64]
    foreign_rates_increment: NDArray[np.float64]
    fx_increment: NDArray[np.float64]
    basis_increment: NDArray[np.float64]
    sequential_explained_increment: NDArray[np.float64]
    sequential_residual_increment: NDArray[np.float64]
    first_order_domestic_rates_increment: NDArray[np.float64]
    first_order_foreign_rates_increment: NDArray[np.float64]
    first_order_fx_increment: NDArray[np.float64]
    first_order_basis_increment: NDArray[np.float64]
    first_order_factor_explained_increment: NDArray[np.float64]
    first_order_explained_increment: NDArray[np.float64]
    first_order_residual_increment: NDArray[np.float64]


def _attach_forward_fixings(market: Market, reference_market: Market) -> Market:
    updated_market = market
    for curve_key, fixings in reference_market.forward_fixings.items():
        updated_market = updated_market.with_forward_fixings(curve_key, fixings)
    return updated_market


def _project_market_to_step(
    simulation_result: SimulationResult,
    source_step_index: int,
    target_step_index: int,
) -> Market:
    target_date = simulation_result.observation_dates[target_step_index]

    curves = {
        curve_key: model.curve_from_factor(
            simulation_result.base_market.discount_curve(curve_key),
            target_date,
            simulation_result.curve_factors[curve_key][source_step_index],
        )
        for curve_key, model in simulation_result.curve_models.items()
    }
    basis_curves = {
        basis_curve_key: model.curve_from_factor(
            simulation_result.base_market.basis_curve(basis_curve_key),
            target_date,
            simulation_result.basis_factors[basis_curve_key][source_step_index],
        )
        for basis_curve_key, model in simulation_result.basis_models.items()
    }
    fx_rates = {
        pair: values[source_step_index]
        for pair, values in simulation_result.fx_spots.items()
    }
    return Market(
        discount_curves=curves,
        fx_rates=fx_rates,
        basis_curves=basis_curves,
    )


def _floating_projection_periods_from_legs(
    floating_legs: tuple[FloatingLeg, ...],
) -> dict[str, dict[str, object]]:
    curve_periods: dict[str, dict[str, object]] = {}

    for leg in floating_legs:
        curve_key = leg.projection_curve_key.upper()
        if curve_key in curve_periods and curve_periods[curve_key]["day_count"] != leg.day_count:
            raise ValueError(
                f"Projection curve {curve_key} is used with multiple day-count conventions"
            )
        curve_periods.setdefault(
            curve_key,
            {
                "day_count": leg.day_count,
                "start_dates": [],
                "end_dates": [],
                "fixing_dates": [],
            },
        )
        curve_periods[curve_key]["start_dates"].append(leg.schedule.accrual_start)
        curve_periods[curve_key]["end_dates"].append(leg.schedule.accrual_end)
        curve_periods[curve_key]["fixing_dates"].append(leg.schedule.fixing_date)

    normalized_periods: dict[str, dict[str, object]] = {}
    for curve_key, metadata in curve_periods.items():
        encoded_periods = np.stack(
            [
                np.concatenate(metadata["start_dates"]).astype("datetime64[D]").astype(np.int64),
                np.concatenate(metadata["end_dates"]).astype("datetime64[D]").astype(np.int64),
                np.concatenate(metadata["fixing_dates"]).astype("datetime64[D]").astype(np.int64),
            ],
            axis=1,
        )
        unique_periods = np.unique(encoded_periods, axis=0)
        normalized_periods[curve_key] = {
            "day_count": metadata["day_count"],
            "start_dates": unique_periods[:, 0].astype("datetime64[D]"),
            "end_dates": unique_periods[:, 1].astype("datetime64[D]"),
            "fixing_dates": unique_periods[:, 2].astype("datetime64[D]"),
        }
    return normalized_periods


def _build_projected_market(
    simulation_result: SimulationResult,
    source_step_index: int,
    target_step_index: int,
    source_market: Market,
    floating_legs: tuple[FloatingLeg, ...],
    fixing_mode: str,
) -> Market:
    if fixing_mode not in {"roll", "carry"}:
        raise ValueError("fixing_mode must be 'roll' or 'carry'")

    projected_market = _attach_forward_fixings(
        _project_market_to_step(
            simulation_result=simulation_result,
            source_step_index=source_step_index,
            target_step_index=target_step_index,
        ),
        source_market,
    )

    projection_periods = _floating_projection_periods_from_legs(floating_legs)
    target_date = simulation_result.observation_dates[target_step_index]

    for curve_key, metadata in projection_periods.items():
        existing_fixings = projected_market.forward_fixings.get(curve_key)
        start_dates = metadata["start_dates"]
        end_dates = metadata["end_dates"]
        fixing_dates = metadata["fixing_dates"]
        known_mask = fixing_dates <= target_date
        if not np.any(known_mask):
            continue

        known_start_dates = start_dates[known_mask]
        known_end_dates = end_dates[known_mask]
        known_fixing_dates = fixing_dates[known_mask]
        known_rates = np.full(
            (projected_market.n_paths, known_start_dates.shape[0]),
            np.nan,
            dtype=np.float64,
        )

        if existing_fixings is not None:
            lookup_rates, matched_mask = existing_fixings.lookup(known_start_dates, known_end_dates)
            lookup_rates = lookup_rates[0]
            known_rates[:, matched_mask] = lookup_rates[:, matched_mask]
        else:
            matched_mask = np.zeros(known_start_dates.shape[0], dtype=np.bool_)

        new_known_mask = ~matched_mask
        if np.any(new_known_mask):
            curve = source_market.discount_curve(curve_key) if fixing_mode == "carry" else projected_market.discount_curve(curve_key)
            known_rates[:, new_known_mask] = curve.forward_rate(
                known_start_dates[new_known_mask],
                known_end_dates[new_known_mask],
                metadata["day_count"],
            )[0]

        if np.any(np.isnan(known_rates)):
            missing_fixings = known_fixing_dates[np.any(np.isnan(known_rates), axis=0)]
            raise ValueError(f"Unable to construct projected fixings for {curve_key}: {missing_fixings}")

        projected_market = projected_market.with_forward_fixings(
            curve_key,
            ForwardRateFixings(
                start_dates=known_start_dates,
                end_dates=known_end_dates,
                rates=known_rates,
            ),
        )

    return projected_market


def _replace_curve_and_fixings(
    market: Market,
    target_market: Market,
    curve_keys: tuple[str, ...],
) -> Market:
    updated_market = market
    for curve_key in curve_keys:
        updated_market = updated_market.with_discount_curve(curve_key, target_market.discount_curve(curve_key))
        if curve_key in target_market.forward_fixings:
            updated_market = updated_market.with_forward_fixings(
                curve_key,
                target_market.forward_fixings[curve_key],
            )
    return updated_market


def _replace_basis_curves(
    market: Market,
    target_market: Market,
    basis_curve_keys: tuple[str, ...],
) -> Market:
    updated_market = market
    for basis_curve_key in basis_curve_keys:
        updated_market = updated_market.with_basis_curve(
            basis_curve_key,
            target_market.basis_curve(basis_curve_key),
        )
    return updated_market


def _replace_fx_rates(
    market: Market,
    target_market: Market,
    fx_pairs: tuple[tuple[str, str], ...],
) -> Market:
    updated_market = market
    for base_currency, quote_currency in fx_pairs:
        updated_market = updated_market.with_fx_rate(
            base_currency,
            quote_currency,
            target_market.fx_rate(base_currency, quote_currency),
        )
    return updated_market


def _portfolio_present_value(
    target_instrument: Instrument,
    target_pricer: BasePricer,
    hedge_step: HedgeStepResult,
    market: Market,
    reporting_currency: str,
) -> NDArray[np.float64]:
    total_value = target_pricer.present_value(target_instrument, market, reporting_currency)[0]
    for trade in hedge_step.trades:
        total_value = total_value + (
            hedge_step.quantities[trade.name]
            * trade.pricer.present_value(trade.instrument, market, reporting_currency)[0]
        )
    return total_value


def _realized_cash_increment(
    instrument: Instrument,
    pricer: BasePricer,
    market: Market,
    start_date: np.datetime64,
    end_date: np.datetime64,
    reporting_currency: str,
) -> NDArray[np.float64]:
    total_cash = np.zeros((market.n_paths,), dtype=np.float64)
    for block in pricer.cashflow_blocks(instrument, market):
        payment_mask = (block.payment_dates > start_date) & (block.payment_dates <= end_date)
        if not np.any(payment_mask):
            continue
        local_cash = np.sum(block.amounts[0][:, payment_mask], axis=-1)
        total_cash += market.convert(local_cash[np.newaxis, :], block.currency, reporting_currency)[0]
    return total_cash


def _factor_bucket(factor: RiskFactor, reporting_currency: str) -> str:
    if factor.category == "fx":
        return "fx"
    if factor.category == "basis":
        return "basis"
    currency = getattr(factor, "currency", reporting_currency.upper())
    return "domestic_rates" if currency == reporting_currency.upper() else "foreign_rates"


def run_hedge_backtest(
    target_instrument: Instrument,
    target_pricer: BasePricer,
    simulation_result: SimulationResult,
    reporting_currency: str,
    hedging_strategy: BestFitHedgeStrategy,
) -> PortfolioHedgeBacktestResult:
    reporting = reporting_currency.upper()
    observation_dates = simulation_result.observation_dates
    step_count = observation_dates.shape[0]
    floating_legs = target_instrument.floating_legs() + hedging_strategy.hedge_universe.floating_legs()
    valuation_markets = simulation_result.markets_for_floating_legs(floating_legs)
    path_count = valuation_markets[0].n_paths

    target_values = np.stack(
        [target_pricer.present_value(target_instrument, market, reporting)[0] for market in valuation_markets],
        axis=0,
    )
    target_cash_increments = np.zeros((step_count - 1, path_count), dtype=np.float64)
    target_total_increments = np.zeros((step_count - 1, path_count), dtype=np.float64)
    hedge_steps: list[HedgeStepResult] = []
    hedge_value_increments: dict[str, NDArray[np.float64]] = {}
    hedge_cash_increments: dict[str, NDArray[np.float64]] = {}
    hedge_total_increments: dict[str, NDArray[np.float64]] = {}

    for step_index in range(step_count - 1):
        start_date = observation_dates[step_index]
        end_date = observation_dates[step_index + 1]
        step_market = valuation_markets[step_index]
        next_market = valuation_markets[step_index + 1]
        hedge_step = hedging_strategy.hedge_step(
            target_instrument=target_instrument,
            target_pricer=target_pricer,
            simulation_result=simulation_result,
            valuation_market=step_market,
            step_index=step_index,
            reporting_currency=reporting,
        )
        hedge_steps.append(hedge_step)

        target_cash_increments[step_index] = _realized_cash_increment(
            target_instrument,
            target_pricer,
            next_market,
            start_date,
            end_date,
            reporting,
        )
        target_total_increments[step_index] = (
            target_values[step_index + 1] - target_values[step_index] + target_cash_increments[step_index]
        )

        for trade in hedge_step.trades:
            if trade.name not in hedge_value_increments:
                hedge_value_increments[trade.name] = np.zeros((step_count - 1, path_count), dtype=np.float64)
                hedge_cash_increments[trade.name] = np.zeros((step_count - 1, path_count), dtype=np.float64)
                hedge_total_increments[trade.name] = np.zeros((step_count - 1, path_count), dtype=np.float64)

            quantity = hedge_step.quantities[trade.name]
            step_value = trade.pricer.present_value(trade.instrument, step_market, reporting)[0]
            next_value = trade.pricer.present_value(trade.instrument, next_market, reporting)[0]
            cash_increment = _realized_cash_increment(
                trade.instrument,
                trade.pricer,
                next_market,
                start_date,
                end_date,
                reporting,
            )
            hedge_value_increments[trade.name][step_index] = quantity * (next_value - step_value)
            hedge_cash_increments[trade.name][step_index] = quantity * cash_increment
            hedge_total_increments[trade.name][step_index] = (
                hedge_value_increments[trade.name][step_index]
                + hedge_cash_increments[trade.name][step_index]
            )

    total_hedge_increment = (
        np.zeros((step_count - 1, path_count), dtype=np.float64)
        if not hedge_total_increments
        else sum(hedge_total_increments.values())
    )
    unhedged_pnl = np.vstack(
        [np.zeros((1, path_count), dtype=np.float64), np.cumsum(target_total_increments, axis=0)]
    )
    hedged_pnl = np.vstack(
        [
            np.zeros((1, path_count), dtype=np.float64),
            np.cumsum(target_total_increments + total_hedge_increment, axis=0),
        ]
    )

    return PortfolioHedgeBacktestResult(
        reporting_currency=reporting,
        observation_dates=observation_dates,
        target_values=target_values,
        target_cash_increments=target_cash_increments,
        target_total_increments=target_total_increments,
        hedge_steps=tuple(hedge_steps),
        hedge_value_increments=hedge_value_increments,
        hedge_cash_increments=hedge_cash_increments,
        hedge_total_increments=hedge_total_increments,
        unhedged_pnl=unhedged_pnl,
        hedged_pnl=hedged_pnl,
    )


def explain_hedged_pnl(
    target_instrument: Instrument,
    target_pricer: BasePricer,
    simulation_result: SimulationResult,
    reporting_currency: str,
    hedging_strategy: BestFitHedgeStrategy,
    backtest_result: PortfolioHedgeBacktestResult,
) -> PortfolioPnLExplain:
    if not np.array_equal(simulation_result.observation_dates, backtest_result.observation_dates):
        raise ValueError("Simulation and backtest observation grids must match")

    reporting = reporting_currency.upper()
    observation_dates = backtest_result.observation_dates
    step_count = observation_dates.shape[0]
    path_count = backtest_result.target_values.shape[1]
    expected_shape = (step_count - 1, path_count)
    floating_legs = target_instrument.floating_legs() + hedging_strategy.hedge_universe.floating_legs()
    valuation_markets = simulation_result.markets_for_floating_legs(floating_legs)

    cash_increment = np.zeros(expected_shape, dtype=np.float64)
    roll_increment = np.zeros(expected_shape, dtype=np.float64)
    carry_increment = np.zeros(expected_shape, dtype=np.float64)
    domestic_rates_increment = np.zeros(expected_shape, dtype=np.float64)
    foreign_rates_increment = np.zeros(expected_shape, dtype=np.float64)
    fx_increment = np.zeros(expected_shape, dtype=np.float64)
    basis_increment = np.zeros(expected_shape, dtype=np.float64)
    first_order_domestic_rates_increment = np.zeros(expected_shape, dtype=np.float64)
    first_order_foreign_rates_increment = np.zeros(expected_shape, dtype=np.float64)
    first_order_fx_increment = np.zeros(expected_shape, dtype=np.float64)
    first_order_basis_increment = np.zeros(expected_shape, dtype=np.float64)

    for step_index in range(step_count - 1):
        start_date = observation_dates[step_index]
        end_date = observation_dates[step_index + 1]
        source_market = valuation_markets[step_index]
        target_market = valuation_markets[step_index + 1]
        hedge_step = backtest_result.hedge_steps[step_index]
        active_floating_legs = target_instrument.floating_legs() + tuple(
            leg
            for trade in hedge_step.trades
            for leg in trade.floating_legs()
        )

        source_value = _portfolio_present_value(
            target_instrument,
            target_pricer,
            hedge_step,
            source_market,
            reporting,
        )
        cash_increment[step_index] = _realized_cash_increment(
            target_instrument,
            target_pricer,
            target_market,
            start_date,
            end_date,
            reporting,
        )
        for trade in hedge_step.trades:
            cash_increment[step_index] += hedge_step.quantities[trade.name] * _realized_cash_increment(
                trade.instrument,
                trade.pricer,
                target_market,
                start_date,
                end_date,
                reporting,
            )

        roll_market = _build_projected_market(
            simulation_result,
            step_index,
            step_index + 1,
            source_market,
            active_floating_legs,
            fixing_mode="roll",
        )
        roll_value = _portfolio_present_value(
            target_instrument,
            target_pricer,
            hedge_step,
            roll_market,
            reporting,
        )
        roll_increment[step_index] = roll_value - source_value

        carry_market = _build_projected_market(
            simulation_result,
            step_index,
            step_index + 1,
            source_market,
            active_floating_legs,
            fixing_mode="carry",
        )
        carry_value = _portfolio_present_value(
            target_instrument,
            target_pricer,
            hedge_step,
            carry_market,
            reporting,
        )
        carry_increment[step_index] = carry_value - roll_value

        domestic_curve_keys = tuple(
            factor.curve_key
            for factor in hedging_strategy.risk_factors
            if factor.category == "curve" and _factor_bucket(factor, reporting) == "domestic_rates"
        )
        foreign_curve_keys = tuple(
            factor.curve_key
            for factor in hedging_strategy.risk_factors
            if factor.category == "curve" and _factor_bucket(factor, reporting) == "foreign_rates"
        )
        basis_curve_keys = tuple(
            getattr(factor, "basis_curve_key")
            for factor in hedging_strategy.risk_factors
            if factor.category == "basis"
        )
        fx_pairs = tuple(
            factor.pair
            for factor in hedging_strategy.risk_factors
            if factor.category == "fx"
        )

        domestic_market = _replace_curve_and_fixings(carry_market, target_market, domestic_curve_keys)
        domestic_value = _portfolio_present_value(
            target_instrument,
            target_pricer,
            hedge_step,
            domestic_market,
            reporting,
        )
        domestic_rates_increment[step_index] = domestic_value - carry_value

        foreign_market = _replace_curve_and_fixings(domestic_market, target_market, foreign_curve_keys)
        foreign_value = _portfolio_present_value(
            target_instrument,
            target_pricer,
            hedge_step,
            foreign_market,
            reporting,
        )
        foreign_rates_increment[step_index] = foreign_value - domestic_value

        fx_market = _replace_fx_rates(foreign_market, target_market, fx_pairs)
        fx_value = _portfolio_present_value(
            target_instrument,
            target_pricer,
            hedge_step,
            fx_market,
            reporting,
        )
        fx_increment[step_index] = fx_value - foreign_value

        basis_market = _replace_basis_curves(fx_market, target_market, basis_curve_keys)
        basis_value = _portfolio_present_value(
            target_instrument,
            target_pricer,
            hedge_step,
            basis_market,
            reporting,
        )
        basis_increment[step_index] = basis_value - fx_value

        for factor in hedging_strategy.risk_factors:
            bumped_market = _attach_forward_fixings(
                factor.bumped_market(simulation_result, step_index),
                source_market,
            )
            bumped_value = _portfolio_present_value(
                target_instrument,
                target_pricer,
                hedge_step,
                bumped_market,
                reporting,
            )
            first_order_increment = (
                (bumped_value - source_value) / factor.bump_size * factor.realized_change(simulation_result, step_index)
            )
            bucket = _factor_bucket(factor, reporting)
            if bucket == "domestic_rates":
                first_order_domestic_rates_increment[step_index] += first_order_increment
            elif bucket == "foreign_rates":
                first_order_foreign_rates_increment[step_index] += first_order_increment
            elif bucket == "fx":
                first_order_fx_increment[step_index] += first_order_increment
            elif bucket == "basis":
                first_order_basis_increment[step_index] += first_order_increment

    portfolio_increment = np.diff(backtest_result.hedged_pnl, axis=0)
    sequential_explained_increment = (
        cash_increment
        + roll_increment
        + carry_increment
        + domestic_rates_increment
        + foreign_rates_increment
        + fx_increment
        + basis_increment
    )
    sequential_residual_increment = portfolio_increment - sequential_explained_increment
    first_order_factor_explained_increment = (
        first_order_domestic_rates_increment
        + first_order_foreign_rates_increment
        + first_order_fx_increment
        + first_order_basis_increment
    )
    first_order_explained_increment = (
        cash_increment + roll_increment + carry_increment + first_order_factor_explained_increment
    )
    first_order_residual_increment = portfolio_increment - first_order_explained_increment

    return PortfolioPnLExplain(
        observation_dates=observation_dates,
        target_total_increment=backtest_result.target_total_increments,
        portfolio_increment=portfolio_increment,
        cash_increment=cash_increment,
        roll_increment=roll_increment,
        carry_increment=carry_increment,
        domestic_rates_increment=domestic_rates_increment,
        foreign_rates_increment=foreign_rates_increment,
        fx_increment=fx_increment,
        basis_increment=basis_increment,
        sequential_explained_increment=sequential_explained_increment,
        sequential_residual_increment=sequential_residual_increment,
        first_order_domestic_rates_increment=first_order_domestic_rates_increment,
        first_order_foreign_rates_increment=first_order_foreign_rates_increment,
        first_order_fx_increment=first_order_fx_increment,
        first_order_basis_increment=first_order_basis_increment,
        first_order_factor_explained_increment=first_order_factor_explained_increment,
        first_order_explained_increment=first_order_explained_increment,
        first_order_residual_increment=first_order_residual_increment,
    )
