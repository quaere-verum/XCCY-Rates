from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core.cashflows import CashflowBlock, concatenate_cashflows
from ..instruments.products import (
    CrossCurrencySwap,
    FXForward,
    FixedLeg,
    FloatingLeg,
    InterestRateSwap,
)
from ..market_data.market import Market
from .base import BasePricer


@dataclass(frozen=True)
class SwapValuation:
    reporting_currency: str
    total_pv: NDArray[np.float64]
    leg_local_pv: tuple[NDArray[np.float64], NDArray[np.float64]]
    leg_reporting_pv: tuple[NDArray[np.float64], NDArray[np.float64]]


@dataclass(frozen=True)
class FXForwardValuation:
    reporting_currency: str
    total_pv: NDArray[np.float64]
    base_leg_reporting_pv: NDArray[np.float64]
    quote_leg_reporting_pv: NDArray[np.float64]


def _broadcast_cube_to_market(
    values: NDArray[np.float64],
    market: Market,
    name: str,
) -> NDArray[np.float64]:
    if values.ndim != 3:
        raise ValueError(f"{name} must have shape (scenario, path, period)")

    scenario_count, path_count, period_count = values.shape
    if scenario_count not in (1, market.n_scenarios):
        raise ValueError(
            f"{name} has scenario dimension {scenario_count}, which is incompatible with market scenario dimension {market.n_scenarios}"
        )
    if path_count not in (1, market.n_paths):
        raise ValueError(
            f"{name} has path dimension {path_count}, which is incompatible with market path dimension {market.n_paths}"
        )

    return np.broadcast_to(values, (market.n_scenarios, market.n_paths, period_count))


def _broadcast_matrix_to_market(
    values: NDArray[np.float64],
    market: Market,
    name: str,
) -> NDArray[np.float64]:
    if values.ndim != 2:
        raise ValueError(f"{name} must have shape (scenario, path)")

    scenario_count, path_count = values.shape
    if scenario_count not in (1, market.n_scenarios):
        raise ValueError(
            f"{name} has scenario dimension {scenario_count}, which is incompatible with market scenario dimension {market.n_scenarios}"
        )
    if path_count not in (1, market.n_paths):
        raise ValueError(
            f"{name} has path dimension {path_count}, which is incompatible with market path dimension {market.n_paths}"
        )

    return np.broadcast_to(values, (market.n_scenarios, market.n_paths))


class CrossCurrencySwapPricer(BasePricer[CrossCurrencySwap]):
    @staticmethod
    def _broadcast_leg_array(
        values: NDArray[np.float64],
        market: Market,
        name: str,
    ) -> NDArray[np.float64]:
        return _broadcast_cube_to_market(values, market, name)

    def leg_cashflows(
        self,
        leg: FixedLeg | FloatingLeg,
        market: Market,
    ) -> CashflowBlock:
        if isinstance(leg, FixedLeg):
            return self._fixed_leg_cashflows(leg, market)
        return self._floating_leg_cashflows(leg, market)

    def leg_present_value_local(
        self,
        leg: FixedLeg | FloatingLeg,
        market: Market,
    ) -> NDArray[np.float64]:
        discount_curve = market.discount_curve(leg.discount_curve_key)
        return self.leg_cashflows(leg, market).present_value(discount_curve)

    def value(
        self,
        swap: CrossCurrencySwap,
        market: Market,
        reporting_currency: str,
    ) -> SwapValuation:
        local_pvs = tuple(self.leg_present_value_local(leg, market) for leg in swap.legs)
        reporting_pvs = tuple(
            market.convert(local_pv, leg.currency, reporting_currency)
            for leg, local_pv in zip(swap.legs, local_pvs)
        )
        return SwapValuation(
            reporting_currency=reporting_currency.upper(),
            total_pv=reporting_pvs[0] + reporting_pvs[1],
            leg_local_pv=local_pvs,
            leg_reporting_pv=reporting_pvs,
        )

    def present_value(
        self,
        swap: CrossCurrencySwap,
        market: Market,
        reporting_currency: str,
    ) -> NDArray[np.float64]:
        return self.value(swap, market, reporting_currency).total_pv

    def cashflow_blocks(
        self,
        swap: CrossCurrencySwap,
        market: Market,
    ) -> tuple[CashflowBlock, ...]:
        return tuple(self.leg_cashflows(leg, market) for leg in swap.legs)

    def coupon_pv01(
        self,
        leg: FixedLeg | FloatingLeg,
        market: Market,
        reporting_currency: str,
    ) -> NDArray[np.float64]:
        discount_curve = market.discount_curve(leg.discount_curve_key)
        notionals = self._broadcast_leg_array(leg.notional, market, "notional")
        accrual = leg.schedule.accrual_factor.reshape(1, 1, -1)
        discount_factors = discount_curve.discount_factor(leg.schedule.payment_date)
        alive_mask = (
            leg.schedule.payment_date >= market.reference_date
        ).astype(np.float64).reshape(1, 1, -1)
        pv01_local = leg.sign * np.sum(notionals * accrual * discount_factors * alive_mask, axis=-1)
        return market.convert(pv01_local, leg.currency, reporting_currency)

    def solve_par_spread(
        self,
        swap: CrossCurrencySwap,
        market: Market,
        reporting_currency: str,
        leg_index: int = 0,
    ) -> NDArray[np.float64]:
        try:
            target_leg = swap.legs[leg_index]
        except IndexError as exc:
            raise IndexError("leg_index must be 0 or 1") from exc

        base_pv = self.present_value(swap, market, reporting_currency)
        pv01 = self.coupon_pv01(target_leg, market, reporting_currency)
        if np.any(np.isclose(pv01, 0.0)):
            raise ValueError("Target leg has zero coupon PV01; cannot solve par spread")

        spread_adjustment = -base_pv / pv01
        if isinstance(target_leg, FloatingLeg):
            current_parallel_level = self._broadcast_leg_array(target_leg.spread, market, "spread")[..., 0]
        else:
            current_parallel_level = self._broadcast_leg_array(target_leg.fixed_rate, market, "fixed_rate")[..., 0]
        return current_parallel_level + spread_adjustment

    def _fixed_leg_cashflows(self, leg: FixedLeg, market: Market) -> CashflowBlock:
        notional = self._broadcast_leg_array(leg.notional, market, "notional")
        fixed_rate = self._broadcast_leg_array(leg.fixed_rate, market, "fixed_rate")
        coupon_amounts = (
            leg.sign
            * notional
            * fixed_rate
            * leg.schedule.accrual_factor.reshape(1, 1, -1)
        )
        blocks = [
            CashflowBlock(
                currency=leg.currency,
                payment_dates=leg.schedule.payment_date,
                amounts=np.broadcast_to(
                    coupon_amounts,
                    (market.n_scenarios, market.n_paths, leg.schedule.period_count),
                ),
            )
        ]

        if leg.initial_exchange:
            blocks.append(
                CashflowBlock(
                    currency=leg.currency,
                    payment_dates=np.asarray([leg.schedule.start_date], dtype="datetime64[D]"),
                    amounts=np.broadcast_to(
                        leg.sign
                        * self._broadcast_leg_array(
                            leg.notional[..., :1],
                            market,
                            "notional",
                        ),
                        (market.n_scenarios, market.n_paths, 1),
                    ),
                )
            )
        if leg.final_exchange:
            blocks.append(
                CashflowBlock(
                    currency=leg.currency,
                    payment_dates=np.asarray([leg.schedule.end_date], dtype="datetime64[D]"),
                    amounts=np.broadcast_to(
                        -leg.sign
                        * self._broadcast_leg_array(
                            leg.notional[..., -1:],
                            market,
                            "notional",
                        ),
                        (market.n_scenarios, market.n_paths, 1),
                    ),
                )
            )

        return concatenate_cashflows(*blocks)

    def _floating_leg_cashflows(self, leg: FloatingLeg, market: Market) -> CashflowBlock:
        projection_curve = market.discount_curve(leg.projection_curve_key)
        forward_rates = projection_curve.forward_rate(
            leg.schedule.accrual_start,
            leg.schedule.accrual_end,
            leg.day_count,
        )
        fixings = market.forward_fixings.get(leg.projection_curve_key.upper())
        known_mask = leg.schedule.fixing_date <= market.reference_date
        if fixings is not None and np.any(known_mask):
            fixed_rates, matched_mask = fixings.lookup(
                leg.schedule.accrual_start,
                leg.schedule.accrual_end,
            )
            if np.any(known_mask & ~matched_mask):
                raise ValueError(
                    f"Missing realized fixings for known periods on projection curve {leg.projection_curve_key}"
                )
            forward_rates = forward_rates.copy()
            forward_rates[..., known_mask] = fixed_rates[..., known_mask]
        if leg.basis_curve_key is None:
            curve_basis = np.zeros_like(forward_rates)
        else:
            curve_basis = market.basis_curve(leg.basis_curve_key).spread(
                leg.schedule.fixing_date
            )
        notional = self._broadcast_leg_array(leg.notional, market, "notional")
        spread = self._broadcast_leg_array(leg.spread, market, "spread")
        basis_spread = self._broadcast_leg_array(
            leg.basis_spread,
            market,
            "basis_spread",
        )
        coupon_amounts = (
            leg.sign
            * notional
            * (forward_rates + spread + basis_spread + curve_basis)
            * leg.schedule.accrual_factor.reshape(1, 1, -1)
        )
        blocks = [
            CashflowBlock(
                currency=leg.currency,
                payment_dates=leg.schedule.payment_date,
                amounts=coupon_amounts,
            )
        ]

        if leg.initial_exchange:
            blocks.append(
                CashflowBlock(
                    currency=leg.currency,
                    payment_dates=np.asarray([leg.schedule.start_date], dtype="datetime64[D]"),
                    amounts=np.broadcast_to(
                        leg.sign
                        * self._broadcast_leg_array(
                            leg.notional[..., :1],
                            market,
                            "notional",
                        ),
                        (market.n_scenarios, market.n_paths, 1),
                    ),
                )
            )
        if leg.final_exchange:
            blocks.append(
                CashflowBlock(
                    currency=leg.currency,
                    payment_dates=np.asarray([leg.schedule.end_date], dtype="datetime64[D]"),
                    amounts=np.broadcast_to(
                        -leg.sign
                        * self._broadcast_leg_array(
                            leg.notional[..., -1:],
                            market,
                            "notional",
                        ),
                        (market.n_scenarios, market.n_paths, 1),
                    ),
                )
            )

        return concatenate_cashflows(*blocks)


class InterestRateSwapPricer(CrossCurrencySwapPricer, BasePricer[InterestRateSwap]):
    def value(
        self,
        swap: InterestRateSwap,
        market: Market,
        reporting_currency: str | None = None,
    ) -> SwapValuation:
        reporting = swap.currency if reporting_currency is None else reporting_currency
        local_pvs = tuple(self.leg_present_value_local(leg, market) for leg in swap.legs)
        reporting_pvs = tuple(
            market.convert(local_pv, leg.currency, reporting)
            for leg, local_pv in zip(swap.legs, local_pvs)
        )
        return SwapValuation(
            reporting_currency=reporting.upper(),
            total_pv=reporting_pvs[0] + reporting_pvs[1],
            leg_local_pv=local_pvs,
            leg_reporting_pv=reporting_pvs,
        )

    def present_value(
        self,
        swap: InterestRateSwap,
        market: Market,
        reporting_currency: str | None = None,
    ) -> NDArray[np.float64]:
        return self.value(swap, market, reporting_currency).total_pv

    def cashflow_blocks(
        self,
        swap: InterestRateSwap,
        market: Market,
    ) -> tuple[CashflowBlock, ...]:
        return tuple(self.leg_cashflows(leg, market) for leg in swap.legs)

    def solve_par_rate(
        self,
        swap: InterestRateSwap,
        market: Market,
        reporting_currency: str | None = None,
    ) -> NDArray[np.float64]:
        reporting = swap.currency if reporting_currency is None else reporting_currency
        base_pv = self.present_value(swap, market, reporting)
        pv01 = self.coupon_pv01(swap.fixed_leg, market, reporting)
        if np.any(np.isclose(pv01, 0.0)):
            raise ValueError("Fixed leg has zero coupon PV01; cannot solve par rate")

        current_rate = self._broadcast_leg_array(
            swap.fixed_leg.fixed_rate,
            market,
            "fixed_rate",
        )[..., 0]
        return current_rate - base_pv / pv01


class FXForwardPricer(BasePricer[FXForward]):
    def value(
        self,
        forward: FXForward,
        market: Market,
        reporting_currency: str,
    ) -> FXForwardValuation:
        settlement_date = np.asarray([forward.settlement_date], dtype="datetime64[D]")
        base_notional = _broadcast_matrix_to_market(
            forward.base_notional,
            market,
            "base_notional",
        )
        forward_rate = _broadcast_matrix_to_market(
            forward.forward_rate,
            market,
            "forward_rate",
        )

        base_leg_local_pv = (
            base_notional
            * market.discount_curve(forward.base_discount_curve_key).discount_factor(settlement_date)[..., 0]
        )
        quote_leg_local_pv = (
            -base_notional
            * forward_rate
            * market.discount_curve(forward.quote_discount_curve_key).discount_factor(settlement_date)[..., 0]
        )
        base_leg_reporting_pv = market.convert(
            base_leg_local_pv,
            forward.base_currency,
            reporting_currency,
        )
        quote_leg_reporting_pv = market.convert(
            quote_leg_local_pv,
            forward.quote_currency,
            reporting_currency,
        )
        return FXForwardValuation(
            reporting_currency=reporting_currency.upper(),
            total_pv=base_leg_reporting_pv + quote_leg_reporting_pv,
            base_leg_reporting_pv=base_leg_reporting_pv,
            quote_leg_reporting_pv=quote_leg_reporting_pv,
        )

    def present_value(
        self,
        forward: FXForward,
        market: Market,
        reporting_currency: str,
    ) -> NDArray[np.float64]:
        return self.value(forward, market, reporting_currency).total_pv

    def cashflow_blocks(
        self,
        forward: FXForward,
        market: Market,
    ) -> tuple[CashflowBlock, ...]:
        settlement_date = np.asarray([forward.settlement_date], dtype="datetime64[D]")
        base_notional = _broadcast_matrix_to_market(
            forward.base_notional,
            market,
            "base_notional",
        )
        forward_rate = _broadcast_matrix_to_market(
            forward.forward_rate,
            market,
            "forward_rate",
        )
        if forward.settlement_type == "net":
            settlement_spot = market.fx_rate(forward.base_currency, forward.quote_currency)
            return (
                CashflowBlock(
                    currency=forward.quote_currency,
                    payment_dates=settlement_date,
                    amounts=(base_notional * (settlement_spot - forward_rate))[..., np.newaxis],
                ),
            )
        return (
            CashflowBlock(
                currency=forward.base_currency,
                payment_dates=settlement_date,
                amounts=base_notional[..., np.newaxis],
            ),
            CashflowBlock(
                currency=forward.quote_currency,
                payment_dates=settlement_date,
                amounts=(-(base_notional * forward_rate))[..., np.newaxis],
            ),
        )

    def solve_forward_rate(
        self,
        base_currency: str,
        quote_currency: str,
        settlement_date: np.datetime64,
        market: Market,
        base_discount_curve_key: str | None = None,
        quote_discount_curve_key: str | None = None,
    ) -> NDArray[np.float64]:
        settlement = np.asarray([settlement_date], dtype="datetime64[D]")
        spot = market.fx_rate(base_currency, quote_currency)
        base_curve_key = base_currency if base_discount_curve_key is None else base_discount_curve_key
        quote_curve_key = quote_currency if quote_discount_curve_key is None else quote_discount_curve_key
        base_df = market.discount_curve(base_curve_key).discount_factor(settlement)[..., 0]
        quote_df = market.discount_curve(quote_curve_key).discount_factor(settlement)[..., 0]
        return spot * base_df / quote_df
