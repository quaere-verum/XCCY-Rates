from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.conventions import ACT_360, ACT_365F, MODIFIED_FOLLOWING, to_datetime64
from ..core.schedules import generate_schedule
from .curves import BasisCurve, DiscountCurve
from .market import Market


def _normalize_quote_matrix(value: ArrayLike, value_name: str) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim == 0:
        return matrix.reshape(1, 1)
    if matrix.ndim == 1:
        return matrix.reshape(1, -1)
    if matrix.ndim == 2:
        return matrix
    raise ValueError(f"{value_name} must be scalar, have shape (path,), or have shape (scenario, path)")


def _broadcast_matrix(
    values: NDArray[np.float64],
    target_shape: tuple[int, int],
    value_name: str,
) -> NDArray[np.float64]:
    scenario_count, path_count = values.shape
    target_scenarios, target_paths = target_shape
    if scenario_count not in (1, target_scenarios):
        raise ValueError(
            f"{value_name} has scenario dimension {scenario_count}, which is incompatible with target scenario dimension {target_scenarios}"
        )
    if path_count not in (1, target_paths):
        raise ValueError(
            f"{value_name} has path dimension {path_count}, which is incompatible with target path dimension {target_paths}"
        )
    return np.broadcast_to(values, target_shape)


def _broadcast_quote_matrices(
    matrices: tuple[NDArray[np.float64], ...],
    value_name: str,
) -> tuple[tuple[NDArray[np.float64], ...], tuple[int, int]]:
    target_shape = (
        max(matrix.shape[0] for matrix in matrices),
        max(matrix.shape[1] for matrix in matrices),
    )
    return (
        tuple(_broadcast_matrix(matrix, target_shape, value_name) for matrix in matrices),
        target_shape,
    )


@dataclass(frozen=True)
class SwapRateQuote:
    end_date: np.datetime64
    rate: NDArray[np.float64] | float
    payment_frequency: str | int = "6M"
    fixed_day_count: str = ACT_360
    business_day_convention: str = MODIFIED_FOLLOWING
    payment_lag_business_days: int = 0
    preserve_eom: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "end_date", to_datetime64(self.end_date).reshape(()))
        object.__setattr__(self, "rate", _normalize_quote_matrix(self.rate, "rate"))


@dataclass(frozen=True)
class BasisSpreadQuote:
    end_date: np.datetime64
    spread: NDArray[np.float64] | float

    def __post_init__(self) -> None:
        object.__setattr__(self, "end_date", to_datetime64(self.end_date).reshape(()))
        object.__setattr__(self, "spread", _normalize_quote_matrix(self.spread, "spread"))


@dataclass(frozen=True)
class CurrencyCurveBootstrapSpec:
    currency: str
    discount_curve_key: str
    discount_quotes: tuple[SwapRateQuote, ...]
    projection_curve_key: str | None = None
    projection_quotes: tuple[SwapRateQuote, ...] = ()
    basis_curve_key: str | None = None
    basis_quotes: tuple[BasisSpreadQuote, ...] = ()
    curve_day_count: str = ACT_365F

    def __post_init__(self) -> None:
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "discount_curve_key", self.discount_curve_key.upper())
        object.__setattr__(
            self,
            "projection_curve_key",
            None if self.projection_curve_key is None else self.projection_curve_key.upper(),
        )
        object.__setattr__(
            self,
            "basis_curve_key",
            None if self.basis_curve_key is None else self.basis_curve_key.upper(),
        )
        if not self.discount_quotes:
            raise ValueError("discount_quotes must not be empty")
        if self.projection_curve_key is None and self.projection_quotes:
            raise ValueError("projection_curve_key must be provided when projection_quotes are supplied")
        if self.basis_curve_key is None and self.basis_quotes:
            raise ValueError("basis_curve_key must be provided when basis_quotes are supplied")


def _sorted_swap_quotes(quotes: tuple[SwapRateQuote, ...]) -> tuple[SwapRateQuote, ...]:
    return tuple(sorted(quotes, key=lambda quote: quote.end_date.astype("datetime64[D]").astype(np.int64)))


def _sorted_basis_quotes(quotes: tuple[BasisSpreadQuote, ...]) -> tuple[BasisSpreadQuote, ...]:
    return tuple(sorted(quotes, key=lambda quote: quote.end_date.astype("datetime64[D]").astype(np.int64)))


def build_discount_curve_from_swap_quotes(
    reference_date: np.datetime64,
    currency: str,
    quotes: tuple[SwapRateQuote, ...],
    *,
    day_count: str = ACT_365F,
) -> DiscountCurve:
    normalized_reference = to_datetime64(reference_date).reshape(())
    sorted_quotes = _sorted_swap_quotes(quotes)
    quote_rates, target_shape = _broadcast_quote_matrices(
        tuple(quote.rate for quote in sorted_quotes),
        "discount quote rate",
    )
    scenario_count, path_count = target_shape
    known_discount_factors: dict[np.datetime64, NDArray[np.float64]] = {}
    node_dates: list[np.datetime64] = []
    node_discount_factors: list[NDArray[np.float64]] = []

    for quote, quote_rate in zip(sorted_quotes, quote_rates):
        schedule = generate_schedule(
            start_date=normalized_reference,
            end_date=quote.end_date,
            frequency=quote.payment_frequency,
            day_count=quote.fixed_day_count,
            business_day_convention=quote.business_day_convention,
            payment_lag_business_days=quote.payment_lag_business_days,
            preserve_eom=quote.preserve_eom,
        )
        if schedule.start_date != normalized_reference:
            raise ValueError("Discount-curve bootstrap only supports spot-starting swap quotes")

        previous_annuity = np.zeros((scenario_count, path_count), dtype=np.float64)
        for payment_date, accrual_factor in zip(schedule.payment_date[:-1], schedule.accrual_factor[:-1], strict=True):
            if payment_date not in known_discount_factors:
                raise ValueError(
                    f"Missing prior discount node for payment date {payment_date}; discount quotes must be coupon-aligned and sorted by maturity"
                )
            previous_annuity += accrual_factor * known_discount_factors[payment_date]

        last_accrual = schedule.accrual_factor[-1]
        last_discount_factor = (1.0 - quote_rate * previous_annuity) / (1.0 + quote_rate * last_accrual)
        if np.any(last_discount_factor <= 0.0):
            raise ValueError("Bootstrapped discount factors must remain strictly positive")

        node_date = schedule.payment_date[-1]
        known_discount_factors[node_date] = last_discount_factor
        node_dates.append(node_date)
        node_discount_factors.append(last_discount_factor)

    return DiscountCurve(
        reference_date=normalized_reference,
        node_dates=np.asarray(node_dates, dtype="datetime64[D]"),
        discount_factors=np.stack(node_discount_factors, axis=-1),
        currency=currency,
        day_count=day_count,
    )


def build_projection_curve_from_swap_quotes(
    reference_date: np.datetime64,
    currency: str,
    discount_curve: DiscountCurve,
    quotes: tuple[SwapRateQuote, ...],
    *,
    day_count: str = ACT_365F,
) -> DiscountCurve:
    normalized_reference = to_datetime64(reference_date).reshape(())
    if discount_curve.reference_date != normalized_reference:
        raise ValueError("Discount curve and projection bootstrap reference date must match")

    sorted_quotes = _sorted_swap_quotes(quotes)
    quote_rates, target_shape = _broadcast_quote_matrices(
        tuple(quote.rate for quote in sorted_quotes),
        "projection quote rate",
    )
    if target_shape != (discount_curve.n_scenarios, discount_curve.n_paths):
        quote_rates = tuple(
            _broadcast_matrix(rate, (discount_curve.n_scenarios, discount_curve.n_paths), "projection quote rate")
            for rate in quote_rates
        )

    known_projection_factors: dict[np.datetime64, NDArray[np.float64]] = {}
    node_dates: list[np.datetime64] = []
    node_discount_factors: list[NDArray[np.float64]] = []
    unit_matrix = np.ones((discount_curve.n_scenarios, discount_curve.n_paths), dtype=np.float64)

    for quote, quote_rate in zip(sorted_quotes, quote_rates):
        schedule = generate_schedule(
            start_date=normalized_reference,
            end_date=quote.end_date,
            frequency=quote.payment_frequency,
            day_count=quote.fixed_day_count,
            business_day_convention=quote.business_day_convention,
            payment_lag_business_days=quote.payment_lag_business_days,
            preserve_eom=quote.preserve_eom,
        )
        if schedule.start_date != normalized_reference:
            raise ValueError("Projection-curve bootstrap only supports spot-starting swap quotes")

        discount_factors = discount_curve.discount_factor(schedule.payment_date)
        fixed_leg_annuity = np.sum(
            discount_factors * schedule.accrual_factor.reshape((1, 1, -1)),
            axis=-1,
        )

        previous_float_pv = np.zeros((discount_curve.n_scenarios, discount_curve.n_paths), dtype=np.float64)
        for period_index in range(schedule.period_count - 1):
            start_date = schedule.accrual_start[period_index]
            end_date = schedule.accrual_end[period_index]
            if end_date not in known_projection_factors:
                raise ValueError(
                    f"Missing prior projection node for accrual end {end_date}; projection quotes must be coupon-aligned and sorted by maturity"
                )
            start_df = unit_matrix if start_date == normalized_reference else known_projection_factors[start_date]
            end_df = known_projection_factors[end_date]
            previous_float_pv += discount_factors[..., period_index] * (start_df / end_df - 1.0)

        last_start_date = schedule.accrual_start[-1]
        last_start_df = unit_matrix if last_start_date == normalized_reference else known_projection_factors[last_start_date]
        last_discount_df = discount_factors[..., -1]
        denominator = quote_rate * fixed_leg_annuity - previous_float_pv + last_discount_df
        last_projection_df = last_discount_df * last_start_df / denominator
        if np.any(last_projection_df <= 0.0):
            raise ValueError("Bootstrapped projection discount factors must remain strictly positive")

        node_date = schedule.accrual_end[-1]
        known_projection_factors[node_date] = last_projection_df
        node_dates.append(node_date)
        node_discount_factors.append(last_projection_df)

    return DiscountCurve(
        reference_date=normalized_reference,
        node_dates=np.asarray(node_dates, dtype="datetime64[D]"),
        discount_factors=np.stack(node_discount_factors, axis=-1),
        currency=currency,
        day_count=day_count,
    )


def build_basis_curve_from_quotes(
    reference_date: np.datetime64,
    basis_curve_key: str,
    quotes: tuple[BasisSpreadQuote, ...],
    *,
    day_count: str = ACT_365F,
) -> BasisCurve:
    sorted_quotes = _sorted_basis_quotes(quotes)
    quote_spreads, _ = _broadcast_quote_matrices(
        tuple(quote.spread for quote in sorted_quotes),
        "basis quote spread",
    )
    return BasisCurve(
        reference_date=reference_date,
        node_dates=np.asarray([quote.end_date for quote in sorted_quotes], dtype="datetime64[D]"),
        spreads=np.stack(quote_spreads, axis=-1),
        key=basis_curve_key,
        day_count=day_count,
    )


def build_multi_curve_market(
    reference_date: np.datetime64,
    curve_specs: tuple[CurrencyCurveBootstrapSpec, ...],
    fx_rates: Mapping[tuple[str, str], ArrayLike],
) -> Market:
    if not curve_specs:
        raise ValueError("curve_specs must not be empty")

    discount_curves: dict[str, DiscountCurve] = {}
    basis_curves: dict[str, BasisCurve] = {}
    for spec in curve_specs:
        discount_curve = build_discount_curve_from_swap_quotes(
            reference_date=reference_date,
            currency=spec.currency,
            quotes=spec.discount_quotes,
            day_count=spec.curve_day_count,
        )
        discount_curves[spec.discount_curve_key] = discount_curve
        if spec.projection_curve_key is not None and spec.projection_quotes:
            discount_curves[spec.projection_curve_key] = build_projection_curve_from_swap_quotes(
                reference_date=reference_date,
                currency=spec.currency,
                discount_curve=discount_curve,
                quotes=spec.projection_quotes,
                day_count=spec.curve_day_count,
            )
        if spec.basis_curve_key is not None and spec.basis_quotes:
            basis_curves[spec.basis_curve_key] = build_basis_curve_from_quotes(
                reference_date=reference_date,
                basis_curve_key=spec.basis_curve_key,
                quotes=spec.basis_quotes,
                day_count=spec.curve_day_count,
            )

    curve_shape = next(iter(discount_curves.values())).discount_factors.shape[:2]
    normalized_fx_rates = {
        (base.upper(), quote.upper()): _broadcast_matrix(
            _normalize_quote_matrix(value, f"FX rate {base}/{quote}"),
            curve_shape,
            f"FX rate {base}/{quote}",
        )
        for (base, quote), value in fx_rates.items()
    }
    return Market(
        discount_curves=discount_curves,
        fx_rates=normalized_fx_rates,
        basis_curves=basis_curves,
    )
