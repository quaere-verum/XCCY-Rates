from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .curves import BasisCurve, DiscountCurve
from .fixings import ForwardRateFixings


def _normalize_fx_matrix(value: ArrayLike) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim == 0:
        return matrix.reshape(1, 1)
    if matrix.ndim == 1:
        return matrix.reshape(1, -1)
    if matrix.ndim == 2:
        return matrix
    raise ValueError("FX rates must have shape (), (path,), or (scenario, path)")


@dataclass(frozen=True)
class Market:
    discount_curves: Mapping[str, DiscountCurve]
    fx_rates: Mapping[tuple[str, str], NDArray[np.float64]]
    basis_curves: Mapping[str, BasisCurve] = field(default_factory=dict)
    forward_fixings: Mapping[str, ForwardRateFixings] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_curves = {key.upper(): curve for key, curve in self.discount_curves.items()}
        normalized_fx = {
            (base.upper(), quote.upper()): _normalize_fx_matrix(value)
            for (base, quote), value in self.fx_rates.items()
        }
        normalized_basis_curves = {
            key.upper(): curve for key, curve in self.basis_curves.items()
        }
        normalized_forward_fixings = {
            key.upper(): fixings for key, fixings in self.forward_fixings.items()
        }

        if not normalized_curves:
            raise ValueError("Market requires at least one discount curve")

        reference_date = next(iter(normalized_curves.values())).reference_date
        curve_shape = next(iter(normalized_curves.values())).discount_factors.shape[:2]
        for curve in normalized_curves.values():
            if curve.reference_date != reference_date:
                raise ValueError("All discount curves must share the same reference_date")
            if curve.discount_factors.shape[:2] != curve_shape:
                raise ValueError("All discount curves must share the same scenario/path shape")

        for matrix in normalized_fx.values():
            if matrix.shape != curve_shape:
                raise ValueError("All FX matrices must share the same scenario/path shape as the curves")

        for curve in normalized_basis_curves.values():
            if curve.reference_date != reference_date:
                raise ValueError(
                    "All basis curves must share the same reference_date as the discount curves"
                )
            if curve.spreads.shape[:2] != curve_shape:
                raise ValueError(
                    "All basis curves must share the same scenario/path shape as the discount curves"
                )

        for fixings in normalized_forward_fixings.values():
            if fixings.rates.shape[:2] != curve_shape:
                raise ValueError(
                    "All forward-rate fixings must share the same scenario/path shape as the curves"
                )

        object.__setattr__(self, "discount_curves", normalized_curves)
        object.__setattr__(self, "fx_rates", normalized_fx)
        object.__setattr__(self, "basis_curves", normalized_basis_curves)
        object.__setattr__(self, "forward_fixings", normalized_forward_fixings)

    @property
    def reference_date(self) -> np.datetime64:
        return next(iter(self.discount_curves.values())).reference_date

    @property
    def n_scenarios(self) -> int:
        return next(iter(self.discount_curves.values())).n_scenarios

    @property
    def n_paths(self) -> int:
        return next(iter(self.discount_curves.values())).n_paths

    def discount_curve(self, curve_key: str) -> DiscountCurve:
        try:
            return self.discount_curves[curve_key.upper()]
        except KeyError as exc:
            raise KeyError(f"No discount curve configured for {curve_key}") from exc

    def curve_currency(self, curve_key: str) -> str:
        curve = self.discount_curve(curve_key)
        if curve.currency is not None:
            return curve.currency
        normalized_key = curve_key.upper()
        if "_" in normalized_key:
            return normalized_key.split("_", maxsplit=1)[0]
        return normalized_key

    def curve_keys_for_currency(self, currency: str) -> tuple[str, ...]:
        normalized_currency = currency.upper()
        return tuple(
            key
            for key in self.discount_curves
            if self.curve_currency(key) == normalized_currency
        )

    def basis_curve(self, curve_key: str) -> BasisCurve:
        try:
            return self.basis_curves[curve_key.upper()]
        except KeyError as exc:
            raise KeyError(f"No basis curve configured for {curve_key}") from exc

    def fx_rate(self, base_currency: str, quote_currency: str) -> NDArray[np.float64]:
        base = base_currency.upper()
        quote = quote_currency.upper()
        if base == quote:
            return np.ones((self.n_scenarios, self.n_paths), dtype=np.float64)
        if (base, quote) in self.fx_rates:
            return self.fx_rates[(base, quote)]
        if (quote, base) in self.fx_rates:
            return 1.0 / self.fx_rates[(quote, base)]
        raise KeyError(f"No FX rate configured for {base}/{quote}")

    def convert(
        self,
        amount: NDArray[np.float64],
        from_currency: str,
        to_currency: str,
    ) -> NDArray[np.float64]:
        fx = self.fx_rate(from_currency, to_currency)
        trailing_dims = amount.ndim - fx.ndim
        return amount * fx.reshape(fx.shape + (1,) * trailing_dims)

    def with_discount_curve(self, curve_key: str, curve: DiscountCurve) -> "Market":
        updated = dict(self.discount_curves)
        updated[curve_key.upper()] = curve
        return replace(self, discount_curves=updated)

    def with_basis_curve(self, curve_key: str, curve: BasisCurve) -> "Market":
        updated = dict(self.basis_curves)
        updated[curve_key.upper()] = curve
        return replace(self, basis_curves=updated)

    def with_forward_fixings(
        self,
        curve_key: str,
        fixings: ForwardRateFixings,
    ) -> "Market":
        updated = dict(self.forward_fixings)
        updated[curve_key.upper()] = fixings
        return replace(self, forward_fixings=updated)

    def with_fx_rate(
        self,
        base_currency: str,
        quote_currency: str,
        fx_rate: ArrayLike,
    ) -> "Market":
        updated = dict(self.fx_rates)
        updated[(base_currency.upper(), quote_currency.upper())] = _normalize_fx_matrix(fx_rate)
        return replace(self, fx_rates=updated)

    def broadcast_to_scenarios(self, scenario_count: int) -> "Market":
        if self.n_scenarios == scenario_count:
            return self
        if self.n_scenarios != 1:
            raise ValueError("broadcast_to_scenarios only supports markets with a single base scenario")

        curves = {
            key: curve.with_discount_factors(
                np.repeat(curve.discount_factors, scenario_count, axis=0)
            )
            for key, curve in self.discount_curves.items()
        }
        basis_curves = {
            key: curve.with_spreads(
                np.repeat(curve.spreads, scenario_count, axis=0)
            )
            for key, curve in self.basis_curves.items()
        }
        forward_fixings = {
            key: fixings.broadcast_to_scenarios(scenario_count)
            for key, fixings in self.forward_fixings.items()
        }
        fx_rates = {
            key: np.repeat(matrix, scenario_count, axis=0)
            for key, matrix in self.fx_rates.items()
        }
        return Market(
            discount_curves=curves,
            fx_rates=fx_rates,
            basis_curves=basis_curves,
            forward_fixings=forward_fixings,
        )
