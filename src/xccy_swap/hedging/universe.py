from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core.conventions import ACT_360, PAY, RECEIVE
from ..core.schedules import Schedule
from ..instruments.products import FXForward, FixedLeg, FloatingLeg, InterestRateSwap
from ..market_data.market import Market
from ..pricing.pricers import FXForwardPricer, InterestRateSwapPricer
from ..simulation.engine import SimulationResult
from .base import HedgeInstrumentTemplate, HedgeTrade, RiskFactor


class CurveRiskFactor(RiskFactor):
    def __init__(self, curve_key: str, currency: str, bump_size: float = 1.0e-4) -> None:
        self.curve_key = curve_key.upper()
        self.currency = currency.upper()
        super().__init__(label=f"curve:{self.curve_key}", category="curve", bump_size=bump_size)

    def bumped_market(
        self,
        simulation_result: SimulationResult,
        step_index: int,
    ) -> Market:
        return simulation_result.bumped_market(
            step_index,
            curve_factor_bumps={self.curve_key: self.bump_size},
        )

    def realized_change(
        self,
        simulation_result: SimulationResult,
        step_index: int,
    ) -> NDArray[np.float64]:
        return (
            simulation_result.curve_factors[self.curve_key][step_index + 1]
            - simulation_result.curve_factors[self.curve_key][step_index]
        )


class BasisRiskFactor(RiskFactor):
    def __init__(self, basis_curve_key: str, bump_size: float = 1.0e-4) -> None:
        self.basis_curve_key = basis_curve_key.upper()
        super().__init__(label=f"basis:{self.basis_curve_key}", category="basis", bump_size=bump_size)

    def bumped_market(
        self,
        simulation_result: SimulationResult,
        step_index: int,
    ) -> Market:
        return simulation_result.bumped_market(
            step_index,
            basis_factor_bumps={self.basis_curve_key: self.bump_size},
        )

    def realized_change(
        self,
        simulation_result: SimulationResult,
        step_index: int,
    ) -> NDArray[np.float64]:
        return (
            simulation_result.basis_factors[self.basis_curve_key][step_index + 1]
            - simulation_result.basis_factors[self.basis_curve_key][step_index]
        )


class FXRiskFactor(RiskFactor):
    def __init__(
        self,
        base_currency: str,
        quote_currency: str,
        bump_size: float = 1.0e-4,
    ) -> None:
        self.pair = (base_currency.upper(), quote_currency.upper())
        super().__init__(
            label=f"fx:{self.pair[0]}/{self.pair[1]}",
            category="fx",
            bump_size=bump_size,
        )

    def bumped_market(
        self,
        simulation_result: SimulationResult,
        step_index: int,
    ) -> Market:
        return simulation_result.bumped_market(
            step_index,
            fx_spot_bumps={self.pair: self.bump_size},
        )

    def realized_change(
        self,
        simulation_result: SimulationResult,
        step_index: int,
    ) -> NDArray[np.float64]:
        return (
            simulation_result.fx_spots[self.pair][step_index + 1]
            - simulation_result.fx_spots[self.pair][step_index]
        )


@dataclass(frozen=True)
class HedgeUniverse:
    templates: tuple[HedgeInstrumentTemplate, ...]

    def floating_legs(self) -> tuple[FloatingLeg, ...]:
        floating_legs: list[FloatingLeg] = []
        for template in self.templates:
            floating_legs.extend(template.floating_legs())
        return tuple(floating_legs)


@dataclass(frozen=True)
class InterestRateSwapTemplate(HedgeInstrumentTemplate):
    name: str
    currency: str
    schedule: Schedule
    discount_curve_key: str
    projection_curve_key: str
    day_count: str = ACT_360
    fixed_pay_receive: str = RECEIVE

    def __post_init__(self) -> None:
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "discount_curve_key", self.discount_curve_key.upper())
        object.__setattr__(self, "projection_curve_key", self.projection_curve_key.upper())

    def build_trade(
        self,
        step_market: Market,
        next_observation_date: np.datetime64,
    ) -> HedgeTrade | None:
        del next_observation_date
        remaining_periods = np.sum(self.schedule.payment_date > step_market.reference_date)
        if remaining_periods < 2:
            return None

        fixed_leg = FixedLeg(
            currency=self.currency,
            schedule=self.schedule,
            notional=1.0,
            fixed_rate=0.0,
            pay_receive=self.fixed_pay_receive,
            discount_curve_key=self.discount_curve_key,
            day_count=self.day_count,
        )
        floating_leg = FloatingLeg(
            currency=self.currency,
            schedule=self.schedule,
            notional=1.0,
            spread=0.0,
            pay_receive=PAY if self.fixed_pay_receive == RECEIVE else RECEIVE,
            projection_curve_key=self.projection_curve_key,
            discount_curve_key=self.discount_curve_key,
            day_count=self.day_count,
        )
        unit_swap = InterestRateSwap(
            fixed_leg=fixed_leg,
            floating_leg=floating_leg,
        )
        pricer = InterestRateSwapPricer()
        par_rate = pricer.solve_par_rate(unit_swap, step_market)
        trade = unit_swap.with_fixed_leg(
            unit_swap.fixed_leg.with_fixed_rate(
                np.repeat(par_rate[..., np.newaxis], self.schedule.period_count, axis=-1)
            )
        )
        return HedgeTrade(
            name=self.name,
            instrument=trade,
            pricer=pricer,
        )

    def floating_legs(self) -> tuple[FloatingLeg, ...]:
        return (
            FloatingLeg(
                currency=self.currency,
                schedule=self.schedule,
                notional=1.0,
                spread=0.0,
                pay_receive=PAY if self.fixed_pay_receive == RECEIVE else RECEIVE,
                projection_curve_key=self.projection_curve_key,
                discount_curve_key=self.discount_curve_key,
                day_count=self.day_count,
            ),
        )


@dataclass(frozen=True)
class FXForwardTemplate(HedgeInstrumentTemplate):
    name: str
    base_currency: str
    quote_currency: str
    base_discount_curve_key: str | None = None
    quote_discount_curve_key: str | None = None
    settlement_type: str = "net"
    settlement_mode: str = "next_step"
    settlement_date: np.datetime64 | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_currency", self.base_currency.upper())
        object.__setattr__(self, "quote_currency", self.quote_currency.upper())
        object.__setattr__(
            self,
            "base_discount_curve_key",
            self.base_currency if self.base_discount_curve_key is None else self.base_discount_curve_key.upper(),
        )
        object.__setattr__(
            self,
            "quote_discount_curve_key",
            self.quote_currency if self.quote_discount_curve_key is None else self.quote_discount_curve_key.upper(),
        )
        normalized_settlement_type = self.settlement_type.strip().lower()
        if normalized_settlement_type not in {"net", "physical"}:
            raise ValueError("settlement_type must be 'net' or 'physical'")
        object.__setattr__(self, "settlement_type", normalized_settlement_type)
        normalized_mode = self.settlement_mode.strip().lower()
        if normalized_mode not in {"next_step", "fixed"}:
            raise ValueError("settlement_mode must be 'next_step' or 'fixed'")
        object.__setattr__(self, "settlement_mode", normalized_mode)
        if normalized_mode == "fixed" and self.settlement_date is None:
            raise ValueError("settlement_date must be provided when settlement_mode='fixed'")

    def build_trade(
        self,
        step_market: Market,
        next_observation_date: np.datetime64,
    ) -> HedgeTrade | None:
        settlement_date = (
            next_observation_date
            if self.settlement_mode == "next_step"
            else np.asarray(self.settlement_date, dtype="datetime64[D]").reshape(())
        )
        if settlement_date <= step_market.reference_date:
            return None

        pricer = FXForwardPricer()
        forward_rate = pricer.solve_forward_rate(
            self.base_currency,
            self.quote_currency,
            settlement_date,
            step_market,
            base_discount_curve_key=self.base_discount_curve_key,
            quote_discount_curve_key=self.quote_discount_curve_key,
        )
        trade = FXForward(
            base_currency=self.base_currency,
            quote_currency=self.quote_currency,
            settlement_date=settlement_date,
            base_notional=1.0,
            forward_rate=forward_rate,
            base_discount_curve_key=self.base_discount_curve_key,
            quote_discount_curve_key=self.quote_discount_curve_key,
            settlement_type=self.settlement_type,
        )
        return HedgeTrade(
            name=self.name,
            instrument=trade,
            pricer=pricer,
        )


def default_multi_curve_risk_factors(
    simulation_result: SimulationResult,
    reporting_currency: str,
    curve_bump_size: float = 1.0e-4,
    basis_bump_size: float = 1.0e-4,
    fx_bump_size: float = 1.0e-4,
) -> tuple[RiskFactor, ...]:
    reporting = reporting_currency.upper()
    domestic_curves = []
    foreign_curves = []
    for curve_key in simulation_result.curve_models:
        currency = simulation_result.base_market.curve_currency(curve_key)
        factor = CurveRiskFactor(curve_key, currency, bump_size=curve_bump_size)
        if currency == reporting:
            domestic_curves.append(factor)
        else:
            foreign_curves.append(factor)

    basis_factors = [
        BasisRiskFactor(basis_curve_key, bump_size=basis_bump_size)
        for basis_curve_key in simulation_result.basis_models
    ]
    fx_factors = [
        FXRiskFactor(base_currency, quote_currency, bump_size=fx_bump_size)
        for base_currency, quote_currency in simulation_result.fx_models
    ]
    return tuple([*domestic_curves, *foreign_curves, *fx_factors, *basis_factors])
