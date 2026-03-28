from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.conventions import ACT_360, PAY, RECEIVE, pay_receive_sign, to_datetime64
from ..core.schedules import Schedule
from .base import Instrument


def _normalize_leg_array(value: ArrayLike, period_count: int, name: str) -> NDArray[np.float64]:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return np.full((1, 1, period_count), float(array), dtype=np.float64)
    if array.shape == (period_count,):
        return array[np.newaxis, np.newaxis, :].astype(np.float64)
    if array.ndim == 2 and array.shape[1] == period_count:
        return array[:, np.newaxis, :].astype(np.float64)
    if array.ndim == 3 and array.shape[2] == period_count:
        return array.astype(np.float64)
    raise ValueError(
        f"{name} must be scalar, have shape ({period_count},), have shape (scenario, {period_count}), "
        f"or have shape (scenario, path, {period_count})"
    )


def _normalize_trade_matrix(value: ArrayLike, name: str) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim == 0:
        return matrix.reshape(1, 1)
    if matrix.ndim == 1:
        return matrix.reshape(1, -1)
    if matrix.ndim == 2:
        return matrix.astype(np.float64)
    raise ValueError(
        f"{name} must be scalar, have shape (path,), or have shape (scenario, path)"
    )


@dataclass(frozen=True)
class FixedLeg:
    currency: str
    schedule: Schedule
    notional: NDArray[np.float64] | float
    fixed_rate: NDArray[np.float64] | float
    pay_receive: str = RECEIVE
    discount_curve_key: str | None = None
    day_count: str = ACT_360
    initial_exchange: bool = False
    final_exchange: bool = False

    def __post_init__(self) -> None:
        currency = self.currency.upper()
        pay_receive = self.pay_receive.lower()
        if pay_receive not in (PAY, RECEIVE):
            raise ValueError("pay_receive must be 'pay' or 'receive'")

        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "pay_receive", pay_receive)
        object.__setattr__(self, "discount_curve_key", currency if self.discount_curve_key is None else self.discount_curve_key)
        object.__setattr__(
            self,
            "notional",
            _normalize_leg_array(self.notional, self.schedule.period_count, "notional"),
        )
        object.__setattr__(
            self,
            "fixed_rate",
            _normalize_leg_array(self.fixed_rate, self.schedule.period_count, "fixed_rate"),
        )

    @property
    def sign(self) -> float:
        return pay_receive_sign(self.pay_receive)

    @property
    def initial_notional(self) -> float:
        return float(self.notional[0, 0, 0])

    @property
    def final_notional(self) -> float:
        return float(self.notional[0, 0, -1])

    def with_fixed_rate(self, fixed_rate: ArrayLike) -> "FixedLeg":
        return replace(self, fixed_rate=fixed_rate)


@dataclass(frozen=True)
class FloatingLeg:
    currency: str
    schedule: Schedule
    notional: NDArray[np.float64] | float
    spread: NDArray[np.float64] | float = 0.0
    basis_spread: NDArray[np.float64] | float = 0.0
    pay_receive: str = RECEIVE
    projection_curve_key: str | None = None
    discount_curve_key: str | None = None
    basis_curve_key: str | None = None
    day_count: str = ACT_360
    initial_exchange: bool = False
    final_exchange: bool = False

    def __post_init__(self) -> None:
        currency = self.currency.upper()
        pay_receive = self.pay_receive.lower()
        if pay_receive not in (PAY, RECEIVE):
            raise ValueError("pay_receive must be 'pay' or 'receive'")

        object.__setattr__(self, "currency", currency)
        object.__setattr__(self, "pay_receive", pay_receive)
        object.__setattr__(self, "projection_curve_key", currency if self.projection_curve_key is None else self.projection_curve_key)
        object.__setattr__(self, "discount_curve_key", currency if self.discount_curve_key is None else self.discount_curve_key)
        object.__setattr__(
            self,
            "basis_curve_key",
            None if self.basis_curve_key is None else self.basis_curve_key.upper(),
        )
        object.__setattr__(
            self,
            "notional",
            _normalize_leg_array(self.notional, self.schedule.period_count, "notional"),
        )
        object.__setattr__(
            self,
            "spread",
            _normalize_leg_array(self.spread, self.schedule.period_count, "spread"),
        )
        object.__setattr__(
            self,
            "basis_spread",
            _normalize_leg_array(self.basis_spread, self.schedule.period_count, "basis_spread"),
        )

    @property
    def sign(self) -> float:
        return pay_receive_sign(self.pay_receive)

    @property
    def initial_notional(self) -> float:
        return float(self.notional[0, 0, 0])

    @property
    def final_notional(self) -> float:
        return float(self.notional[0, 0, -1])

    @property
    def all_in_spread(self) -> NDArray[np.float64]:
        return self.spread + self.basis_spread

    def with_spread(self, spread: ArrayLike) -> "FloatingLeg":
        return replace(self, spread=spread)

    def with_basis_spread(self, basis_spread: ArrayLike) -> "FloatingLeg":
        return replace(self, basis_spread=basis_spread)


@dataclass(frozen=True)
class CrossCurrencySwap(Instrument):
    leg_1: FixedLeg | FloatingLeg
    leg_2: FixedLeg | FloatingLeg

    def __post_init__(self) -> None:
        if self.leg_1.currency == self.leg_2.currency:
            raise ValueError("CrossCurrencySwap legs must be in different currencies")

    @property
    def legs(self) -> tuple[FixedLeg | FloatingLeg, FixedLeg | FloatingLeg]:
        return (self.leg_1, self.leg_2)

    @property
    def currencies(self) -> tuple[str, str]:
        return (self.leg_1.currency, self.leg_2.currency)

    def floating_legs(self) -> tuple[FloatingLeg, ...]:
        return tuple(leg for leg in self.legs if isinstance(leg, FloatingLeg))

    def with_updated_leg(
        self,
        leg_index: int,
        leg: FixedLeg | FloatingLeg,
    ) -> "CrossCurrencySwap":
        if leg_index == 0:
            return replace(self, leg_1=leg)
        if leg_index == 1:
            return replace(self, leg_2=leg)
        raise IndexError("leg_index must be 0 or 1")


@dataclass(frozen=True)
class InterestRateSwap(Instrument):
    fixed_leg: FixedLeg
    floating_leg: FloatingLeg

    def __post_init__(self) -> None:
        if self.fixed_leg.currency != self.floating_leg.currency:
            raise ValueError("InterestRateSwap legs must be in the same currency")
        if self.fixed_leg.pay_receive == self.floating_leg.pay_receive:
            raise ValueError("InterestRateSwap legs must have opposite pay/receive directions")

    @property
    def currency(self) -> str:
        return self.fixed_leg.currency

    @property
    def legs(self) -> tuple[FixedLeg, FloatingLeg]:
        return (self.fixed_leg, self.floating_leg)

    @property
    def currencies(self) -> tuple[str]:
        return (self.currency,)

    def floating_legs(self) -> tuple[FloatingLeg, ...]:
        return (self.floating_leg,)

    def with_fixed_leg(self, fixed_leg: FixedLeg) -> "InterestRateSwap":
        return replace(self, fixed_leg=fixed_leg)

    def with_floating_leg(self, floating_leg: FloatingLeg) -> "InterestRateSwap":
        return replace(self, floating_leg=floating_leg)


@dataclass(frozen=True)
class FXForward(Instrument):
    base_currency: str
    quote_currency: str
    settlement_date: np.datetime64
    base_notional: NDArray[np.float64] | float
    forward_rate: NDArray[np.float64] | float
    base_discount_curve_key: str | None = None
    quote_discount_curve_key: str | None = None
    settlement_type: str = "net"

    def __post_init__(self) -> None:
        base_currency = self.base_currency.upper()
        quote_currency = self.quote_currency.upper()
        if base_currency == quote_currency:
            raise ValueError("FXForward currencies must be different")

        object.__setattr__(self, "base_currency", base_currency)
        object.__setattr__(self, "quote_currency", quote_currency)
        object.__setattr__(self, "settlement_date", to_datetime64(self.settlement_date).reshape(()))
        object.__setattr__(self, "base_notional", _normalize_trade_matrix(self.base_notional, "base_notional"))
        object.__setattr__(self, "forward_rate", _normalize_trade_matrix(self.forward_rate, "forward_rate"))
        object.__setattr__(
            self,
            "base_discount_curve_key",
            base_currency if self.base_discount_curve_key is None else self.base_discount_curve_key.upper(),
        )
        object.__setattr__(
            self,
            "quote_discount_curve_key",
            quote_currency if self.quote_discount_curve_key is None else self.quote_discount_curve_key.upper(),
        )
        settlement_type = self.settlement_type.strip().lower()
        if settlement_type not in {"net", "physical"}:
            raise ValueError("settlement_type must be 'net' or 'physical'")
        object.__setattr__(self, "settlement_type", settlement_type)

    def with_base_notional(self, base_notional: ArrayLike) -> "FXForward":
        return replace(self, base_notional=base_notional)

    def with_forward_rate(self, forward_rate: ArrayLike) -> "FXForward":
        return replace(self, forward_rate=forward_rate)

    @property
    def currencies(self) -> tuple[str, str]:
        return (self.base_currency, self.quote_currency)
