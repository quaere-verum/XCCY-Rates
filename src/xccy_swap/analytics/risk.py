from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..instruments.products import CrossCurrencySwap, FloatingLeg
from ..market_data.market import Market
from ..pricing.pricers import CrossCurrencySwapPricer


@dataclass(frozen=True)
class RiskReport:
    reporting_currency: str
    base_pv: NDArray[np.float64]
    curve_zero_rate_deltas: dict[str, NDArray[np.float64]]
    basis_curve_deltas: dict[str, NDArray[np.float64]]
    spread_deltas: dict[tuple[int, str], NDArray[np.float64]]
    fx_deltas: dict[tuple[str, str], NDArray[np.float64]]


def _require_base_scenario(market: Market) -> None:
    if market.n_scenarios != 1:
        raise ValueError("Risk bump builders expect a market with a single base scenario")


def _repeat_market_for_scenarios(market: Market, scenario_count: int) -> Market:
    return market.broadcast_to_scenarios(scenario_count)


def _bumped_curve_market(
    market: Market,
    curve_key: str,
    bump_size: float,
    bucketed: bool,
) -> Market:
    _require_base_scenario(market)
    curve = market.discount_curve(curve_key)
    base_zero_rates = -np.log(curve.discount_factors[0]) / curve.node_times.reshape(1, -1)

    if bucketed:
        scenario_count = curve.n_nodes + 1
        shocks = np.zeros((scenario_count, 1, curve.n_nodes), dtype=np.float64)
        shocks[1:, 0, :] = np.eye(curve.n_nodes, dtype=np.float64) * bump_size
    else:
        scenario_count = 2
        shocks = np.zeros((scenario_count, 1, curve.n_nodes), dtype=np.float64)
        shocks[1, 0, :] = bump_size

    bumped_zero_rates = base_zero_rates[np.newaxis, :, :] + shocks
    bumped_discount_factors = np.exp(
        -bumped_zero_rates * curve.node_times.reshape(1, 1, -1)
    )

    bumped_market = _repeat_market_for_scenarios(market, scenario_count)
    bumped_curve = curve.with_discount_factors(bumped_discount_factors)
    return bumped_market.with_discount_curve(curve_key, bumped_curve)


def _bumped_basis_curve_market(
    market: Market,
    basis_curve_key: str,
    bump_size: float,
    bucketed: bool,
) -> Market:
    _require_base_scenario(market)
    curve = market.basis_curve(basis_curve_key)

    if bucketed:
        scenario_count = curve.n_nodes + 1
        shocks = np.zeros((scenario_count, 1, curve.n_nodes), dtype=np.float64)
        shocks[1:, 0, :] = np.eye(curve.n_nodes, dtype=np.float64) * bump_size
    else:
        scenario_count = 2
        shocks = np.zeros((scenario_count, 1, curve.n_nodes), dtype=np.float64)
        shocks[1, 0, :] = bump_size

    bumped_market = _repeat_market_for_scenarios(market, scenario_count)
    bumped_curve = curve.with_spreads(curve.spreads + shocks)
    return bumped_market.with_basis_curve(basis_curve_key, bumped_curve)


def _floating_leg_from_swap(
    swap: CrossCurrencySwap,
    leg_index: int,
) -> FloatingLeg:
    try:
        leg = swap.legs[leg_index]
    except IndexError as exc:
        raise IndexError("leg_index must be 0 or 1") from exc
    if not isinstance(leg, FloatingLeg):
        raise TypeError("Spread shocks are only supported for FloatingLeg instances")
    return leg


def _normalize_spread_field(spread_type: str) -> str:
    normalized = spread_type.strip().lower()
    if normalized not in {"spread", "basis_spread"}:
        raise ValueError("spread_type must be 'spread' or 'basis_spread'")
    return normalized


def _bumped_spread_swap_and_market(
    swap: CrossCurrencySwap,
    market: Market,
    leg_index: int,
    spread_type: str,
    bump_size: float,
    bucketed: bool,
) -> tuple[CrossCurrencySwap, Market]:
    _require_base_scenario(market)
    target_leg = _floating_leg_from_swap(swap, leg_index)
    spread_field = _normalize_spread_field(spread_type)
    base_spread = getattr(target_leg, spread_field)
    if base_spread.shape[0] != 1:
        raise ValueError("Spread bump builders expect a single base scenario on the target leg")

    period_count = target_leg.schedule.period_count
    path_count = max(base_spread.shape[1], market.n_paths)
    if bucketed:
        scenario_count = period_count + 1
        shocks = np.zeros((scenario_count, 1, period_count), dtype=np.float64)
        shocks[1:, 0, :] = np.eye(period_count, dtype=np.float64) * bump_size
    else:
        scenario_count = 2
        shocks = np.zeros((scenario_count, 1, period_count), dtype=np.float64)
        shocks[1, 0, :] = bump_size

    base_values = np.broadcast_to(base_spread, (1, path_count, period_count))
    bumped_values = base_values + shocks
    if spread_field == "spread":
        bumped_leg = target_leg.with_spread(bumped_values)
    else:
        bumped_leg = target_leg.with_basis_spread(bumped_values)

    bumped_swap = swap.with_updated_leg(leg_index, bumped_leg)
    bumped_market = _repeat_market_for_scenarios(market, scenario_count)
    return bumped_swap, bumped_market


def parallel_curve_delta(
    pricer: CrossCurrencySwapPricer,
    swap: CrossCurrencySwap,
    market: Market,
    reporting_currency: str,
    curve_key: str,
    bump_size: float = 1.0e-4,
) -> NDArray[np.float64]:
    bumped_market = _bumped_curve_market(market, curve_key, bump_size, bucketed=False)
    pv = pricer.present_value(swap, bumped_market, reporting_currency)
    return (pv[1] - pv[0]) / bump_size


def bucketed_curve_delta(
    pricer: CrossCurrencySwapPricer,
    swap: CrossCurrencySwap,
    market: Market,
    reporting_currency: str,
    curve_key: str,
    bump_size: float = 1.0e-4,
) -> NDArray[np.float64]:
    bumped_market = _bumped_curve_market(market, curve_key, bump_size, bucketed=True)
    pv = pricer.present_value(swap, bumped_market, reporting_currency)
    return ((pv[1:] - pv[0]) / bump_size).transpose(1, 0)


def parallel_basis_curve_delta(
    pricer: CrossCurrencySwapPricer,
    swap: CrossCurrencySwap,
    market: Market,
    reporting_currency: str,
    basis_curve_key: str,
    bump_size: float = 1.0e-4,
) -> NDArray[np.float64]:
    bumped_market = _bumped_basis_curve_market(
        market,
        basis_curve_key,
        bump_size,
        bucketed=False,
    )
    pv = pricer.present_value(swap, bumped_market, reporting_currency)
    return (pv[1] - pv[0]) / bump_size


def bucketed_basis_curve_delta(
    pricer: CrossCurrencySwapPricer,
    swap: CrossCurrencySwap,
    market: Market,
    reporting_currency: str,
    basis_curve_key: str,
    bump_size: float = 1.0e-4,
) -> NDArray[np.float64]:
    bumped_market = _bumped_basis_curve_market(
        market,
        basis_curve_key,
        bump_size,
        bucketed=True,
    )
    pv = pricer.present_value(swap, bumped_market, reporting_currency)
    return ((pv[1:] - pv[0]) / bump_size).transpose(1, 0)


def parallel_spread_delta(
    pricer: CrossCurrencySwapPricer,
    swap: CrossCurrencySwap,
    market: Market,
    reporting_currency: str,
    leg_index: int,
    spread_type: str = "basis_spread",
    bump_size: float = 1.0e-4,
) -> NDArray[np.float64]:
    bumped_swap, bumped_market = _bumped_spread_swap_and_market(
        swap,
        market,
        leg_index,
        spread_type,
        bump_size,
        bucketed=False,
    )
    pv = pricer.present_value(bumped_swap, bumped_market, reporting_currency)
    return (pv[1] - pv[0]) / bump_size


def bucketed_spread_delta(
    pricer: CrossCurrencySwapPricer,
    swap: CrossCurrencySwap,
    market: Market,
    reporting_currency: str,
    leg_index: int,
    spread_type: str = "basis_spread",
    bump_size: float = 1.0e-4,
) -> NDArray[np.float64]:
    bumped_swap, bumped_market = _bumped_spread_swap_and_market(
        swap,
        market,
        leg_index,
        spread_type,
        bump_size,
        bucketed=True,
    )
    pv = pricer.present_value(bumped_swap, bumped_market, reporting_currency)
    return ((pv[1:] - pv[0]) / bump_size).transpose(1, 0)


def fx_delta(
    pricer: CrossCurrencySwapPricer,
    swap: CrossCurrencySwap,
    market: Market,
    reporting_currency: str,
    base_currency: str,
    quote_currency: str,
    bump_size: float,
) -> NDArray[np.float64]:
    _require_base_scenario(market)
    base_fx = market.fx_rate(base_currency, quote_currency)[0]
    bumped_fx = np.stack([base_fx, base_fx + bump_size], axis=0)
    bumped_market = _repeat_market_for_scenarios(market, 2).with_fx_rate(
        base_currency,
        quote_currency,
        bumped_fx,
    )
    pv = pricer.present_value(swap, bumped_market, reporting_currency)
    return (pv[1] - pv[0]) / bump_size


def risk_report(
    pricer: CrossCurrencySwapPricer,
    swap: CrossCurrencySwap,
    market: Market,
    reporting_currency: str,
    curve_keys: tuple[str, ...] | None = None,
    basis_curve_keys: tuple[str, ...] | None = None,
    spread_targets: tuple[tuple[int, str], ...] | None = None,
    fx_pairs: tuple[tuple[str, str], ...] | None = None,
    curve_bump_size: float = 1.0e-4,
    basis_curve_bump_size: float = 1.0e-4,
    spread_bump_size: float = 1.0e-4,
    fx_bump_size: float = 1.0e-4,
) -> RiskReport:
    if curve_keys is None:
        curve_keys = tuple(
            dict.fromkeys(
                key.upper()
                for leg in swap.legs
                for key in (
                    leg.discount_curve_key,
                    getattr(leg, "projection_curve_key", leg.discount_curve_key),
                )
            )
        )

    if fx_pairs is None:
        fx_pairs = tuple(
            dict.fromkeys(
                (leg.currency, reporting_currency.upper())
                for leg in swap.legs
                if leg.currency != reporting_currency.upper()
            )
        )

    if spread_targets is None:
        spread_targets = tuple(
            (leg_index, "basis_spread")
            for leg_index, leg in enumerate(swap.legs)
            if isinstance(leg, FloatingLeg)
        )

    if basis_curve_keys is None:
        basis_curve_keys = tuple(
            dict.fromkeys(
                leg.basis_curve_key
                for leg in swap.legs
                if isinstance(leg, FloatingLeg) and leg.basis_curve_key is not None
            )
        )

    base_pv = pricer.present_value(swap, market, reporting_currency)[0]
    curve_deltas = {
        curve_key.upper(): bucketed_curve_delta(
            pricer,
            swap,
            market,
            reporting_currency,
            curve_key,
            bump_size=curve_bump_size,
        )
        for curve_key in curve_keys
    }
    basis_curve_deltas = {
        basis_curve_key.upper(): bucketed_basis_curve_delta(
            pricer,
            swap,
            market,
            reporting_currency,
            basis_curve_key,
            bump_size=basis_curve_bump_size,
        )
        for basis_curve_key in basis_curve_keys
    }
    spread_deltas = {
        (leg_index, spread_type): bucketed_spread_delta(
            pricer,
            swap,
            market,
            reporting_currency,
            leg_index,
            spread_type=spread_type,
            bump_size=spread_bump_size,
        )
        for leg_index, spread_type in spread_targets
    }
    fx_deltas = {
        (base.upper(), quote.upper()): fx_delta(
            pricer,
            swap,
            market,
            reporting_currency,
            base,
            quote,
            bump_size=fx_bump_size,
        )
        for base, quote in fx_pairs
    }

    return RiskReport(
        reporting_currency=reporting_currency.upper(),
        base_pv=base_pv,
        curve_zero_rate_deltas=curve_deltas,
        basis_curve_deltas=basis_curve_deltas,
        spread_deltas=spread_deltas,
        fx_deltas=fx_deltas,
    )
