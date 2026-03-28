from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..core.conventions import ACT_365F, to_datetime64, year_fraction
from ..market_data.curves import BasisCurve, DiscountCurve
from .base import BasisModel, CurveModel, FXModel


def _ou_exact_step(
    previous: NDArray[np.float64],
    dt: float,
    mean_reversion: float,
    volatility: float,
    normals: NDArray[np.float64],
) -> NDArray[np.float64]:
    if mean_reversion <= 1.0e-12:
        return previous + volatility * np.sqrt(dt) * normals

    decay = np.exp(-mean_reversion * dt)
    variance = volatility**2 * (1.0 - decay**2) / (2.0 * mean_reversion)
    return decay * previous + np.sqrt(variance) * normals


@dataclass(frozen=True)
class HullWhiteModel(CurveModel):
    curve_key: str
    mean_reversion: float
    volatility: float

    def simulate_factor_paths(
        self,
        observation_dates: NDArray[np.datetime64],
        n_paths: int,
        rng: np.random.Generator | None = None,
        normals: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        dates = to_datetime64(observation_dates).reshape(-1)
        dts = np.asarray(year_fraction(dates[:-1], dates[1:], ACT_365F), dtype=np.float64)
        factors = np.zeros((dates.shape[0], n_paths), dtype=np.float64)
        if normals is None:
            if rng is None:
                raise ValueError("Either rng or normals must be provided")
            normals = rng.standard_normal((dates.shape[0] - 1, n_paths))
        elif normals.shape != (dates.shape[0] - 1, n_paths):
            raise ValueError("normals must have shape (step, path)")
        for step_index, dt in enumerate(dts, start=1):
            factors[step_index] = _ou_exact_step(
                factors[step_index - 1],
                float(dt),
                self.mean_reversion,
                self.volatility,
                normals[step_index - 1],
            )
        return factors

    def loading(self, tau: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.mean_reversion <= 1.0e-12:
            return tau
        return (1.0 - np.exp(-self.mean_reversion * tau)) / self.mean_reversion

    def short_rate(
        self,
        base_curve: DiscountCurve,
        reference_date: np.datetime64,
        factor: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        future_nodes = base_curve.node_dates[base_curve.node_dates > reference_date]
        if future_nodes.size == 0:
            return factor

        next_date = future_nodes[0]
        base_df_reference = float(base_curve.discount_factor(reference_date).reshape(-1)[0])
        base_df_next = float(base_curve.discount_factor(next_date).reshape(-1)[0])
        tau = float(year_fraction(reference_date, next_date, base_curve.day_count))
        base_rate = -np.log(base_df_next / base_df_reference) / max(tau, 1.0e-12)
        return base_rate + factor

    def curve_from_factor(
        self,
        base_curve: DiscountCurve,
        reference_date: np.datetime64,
        factor: NDArray[np.float64],
    ) -> DiscountCurve:
        node_dates = base_curve.node_dates[base_curve.node_dates > reference_date]
        if node_dates.size == 0:
            raise ValueError("Simulation date must be before at least one curve node")

        base_df_reference = float(base_curve.discount_factor(reference_date).reshape(-1)[0])
        base_df_nodes = base_curve.discount_factor(node_dates)[0, 0]
        remaining_base_df = base_df_nodes / base_df_reference
        tau = np.asarray(
            year_fraction(reference_date, node_dates, base_curve.day_count),
            dtype=np.float64,
        )
        simulated_discount_factors = remaining_base_df[np.newaxis, :] * np.exp(
            -factor[:, np.newaxis] * self.loading(tau)[np.newaxis, :]
        )
        return DiscountCurve(
            reference_date=reference_date,
            node_dates=node_dates,
            discount_factors=simulated_discount_factors,
            currency=base_curve.currency,
            day_count=base_curve.day_count,
        )


@dataclass(frozen=True)
class MeanRevertingBasisModel(BasisModel):
    basis_curve_key: str
    mean_reversion: float
    volatility: float
    term_decay: float = 0.0

    def simulate_factor_paths(
        self,
        observation_dates: NDArray[np.datetime64],
        n_paths: int,
        rng: np.random.Generator | None = None,
        normals: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        dates = to_datetime64(observation_dates).reshape(-1)
        dts = np.asarray(year_fraction(dates[:-1], dates[1:], ACT_365F), dtype=np.float64)
        factors = np.zeros((dates.shape[0], n_paths), dtype=np.float64)
        if normals is None:
            if rng is None:
                raise ValueError("Either rng or normals must be provided")
            normals = rng.standard_normal((dates.shape[0] - 1, n_paths))
        elif normals.shape != (dates.shape[0] - 1, n_paths):
            raise ValueError("normals must have shape (step, path)")
        for step_index, dt in enumerate(dts, start=1):
            factors[step_index] = _ou_exact_step(
                factors[step_index - 1],
                float(dt),
                self.mean_reversion,
                self.volatility,
                normals[step_index - 1],
            )
        return factors

    def loading(self, tau: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.exp(-self.term_decay * tau)

    def curve_from_factor(
        self,
        base_curve: BasisCurve,
        reference_date: np.datetime64,
        factor: NDArray[np.float64],
    ) -> BasisCurve:
        node_dates = base_curve.node_dates[base_curve.node_dates > reference_date]
        if node_dates.size == 0:
            raise ValueError("Simulation date must be before at least one basis curve node")

        base_spreads = base_curve.spread(node_dates)[0, 0]
        tau = np.asarray(
            year_fraction(reference_date, node_dates, base_curve.day_count),
            dtype=np.float64,
        )
        simulated_spreads = base_spreads[np.newaxis, :] + factor[:, np.newaxis] * self.loading(tau)[
            np.newaxis, :
        ]
        return BasisCurve(
            reference_date=reference_date,
            node_dates=node_dates,
            spreads=simulated_spreads,
            key=base_curve.key,
            day_count=base_curve.day_count,
        )


@dataclass(frozen=True)
class LognormalFXModel(FXModel):
    pair: tuple[str, str]
    base_curve_key: str
    quote_curve_key: str
    volatility: float

    def simulate_spot_paths(
        self,
        observation_dates: NDArray[np.datetime64],
        base_market,
        curve_models: dict[str, CurveModel],
        curve_factors: dict[str, NDArray[np.float64]],
        n_paths: int,
        rng: np.random.Generator | None = None,
        normals: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        dates = to_datetime64(observation_dates).reshape(-1)
        dts = np.asarray(year_fraction(dates[:-1], dates[1:], ACT_365F), dtype=np.float64)
        spots = np.zeros((dates.shape[0], n_paths), dtype=np.float64)
        initial_spot = float(base_market.fx_rate(*self.pair).reshape(-1)[0])
        spots[0] = initial_spot
        if normals is None:
            if rng is None:
                raise ValueError("Either rng or normals must be provided")
            normals = rng.standard_normal((dates.shape[0] - 1, n_paths))
        elif normals.shape != (dates.shape[0] - 1, n_paths):
            raise ValueError("normals must have shape (step, path)")

        base_initial_curve = base_market.discount_curve(self.base_curve_key)
        quote_initial_curve = base_market.discount_curve(self.quote_curve_key)
        base_curve_model = curve_models[self.base_curve_key]
        quote_curve_model = curve_models[self.quote_curve_key]

        for step_index, dt in enumerate(dts, start=1):
            previous_date = dates[step_index - 1]
            base_rate = base_curve_model.short_rate(
                base_initial_curve,
                previous_date,
                curve_factors[self.base_curve_key][step_index - 1],
            )
            quote_rate = quote_curve_model.short_rate(
                quote_initial_curve,
                previous_date,
                curve_factors[self.quote_curve_key][step_index - 1],
            )
            drift = (quote_rate - base_rate - 0.5 * self.volatility**2) * float(dt)
            diffusion = self.volatility * np.sqrt(float(dt)) * normals[step_index - 1]
            spots[step_index] = spots[step_index - 1] * np.exp(drift + diffusion)
        return spots

    def forward_curve(
        self,
        spot: NDArray[np.float64],
        base_curve: DiscountCurve,
        quote_curve: DiscountCurve,
        node_dates: NDArray[np.datetime64],
    ) -> NDArray[np.float64]:
        base_df = base_curve.discount_factor(node_dates)[0]
        quote_df = quote_curve.discount_factor(node_dates)[0]
        return spot[:, np.newaxis] * base_df / quote_df
