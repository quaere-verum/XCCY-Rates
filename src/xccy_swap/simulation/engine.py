from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from ..core.conventions import to_datetime64
from ..instruments.products import CrossCurrencySwap, FloatingLeg
from ..market_data.fixings import ForwardRateFixings
from ..market_data.market import Market
from .base import BasisModel, CurveModel, FXModel
from .models import HullWhiteModel, LognormalFXModel, MeanRevertingBasisModel


@dataclass(frozen=True)
class SimulationResult:
    observation_dates: NDArray[np.datetime64]
    markets: tuple[Market, ...]
    base_market: Market
    curve_models: Mapping[str, CurveModel]
    basis_models: Mapping[str, BasisModel]
    fx_models: Mapping[tuple[str, str], FXModel]
    curve_factors: dict[str, NDArray[np.float64]]
    basis_factors: dict[str, NDArray[np.float64]]
    fx_spots: dict[tuple[str, str], NDArray[np.float64]]
    fx_forward_node_dates: dict[tuple[str, str], NDArray[np.datetime64]]
    fx_forward_curves: dict[tuple[str, str], NDArray[np.float64]]

    def market_at(self, step_index: int) -> Market:
        return self.markets[step_index]

    def markets_for_floating_legs(
        self,
        floating_legs: tuple[FloatingLeg, ...],
    ) -> tuple[Market, ...]:
        if not floating_legs:
            return self.markets

        last_observation_date = self.observation_dates[-1]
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

        realized_fixings: dict[str, dict[str, NDArray[np.datetime64] | NDArray[np.float64] | NDArray[np.int64]]] = {}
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
            start_dates = unique_periods[:, 0].astype("datetime64[D]")
            end_dates = unique_periods[:, 1].astype("datetime64[D]")
            fixing_dates = unique_periods[:, 2].astype("datetime64[D]")
            fixing_steps = np.searchsorted(self.observation_dates, fixing_dates, side="left")
            within_horizon = fixing_dates <= last_observation_date
            if np.any(within_horizon):
                exact_grid = (
                    (fixing_steps[within_horizon] < self.observation_dates.shape[0])
                    & (self.observation_dates[fixing_steps[within_horizon]] == fixing_dates[within_horizon])
                )
                if not np.all(exact_grid):
                    raise ValueError(
                        "Observation grid must contain every floating-leg fixing date up to the hedge horizon"
                    )

            fixing_rates = np.full(
                (self.markets[0].n_paths, start_dates.shape[0]),
                np.nan,
                dtype=np.float64,
            )
            for step_index in np.unique(fixing_steps[within_horizon]):
                step_mask = within_horizon & (fixing_steps == step_index)
                curve = self.markets[int(step_index)].discount_curve(curve_key)
                fixing_rates[:, step_mask] = curve.forward_rate(
                    start_dates[step_mask],
                    end_dates[step_mask],
                    metadata["day_count"],
                )[0]

            realized_fixings[curve_key] = {
                "start_dates": start_dates,
                "end_dates": end_dates,
                "fixing_steps": fixing_steps,
                "within_horizon": within_horizon,
                "rates": fixing_rates,
            }

        valuation_markets = []
        for step_index, market in enumerate(self.markets):
            valuation_market = market
            for curve_key, metadata in realized_fixings.items():
                known_mask = metadata["within_horizon"] & (metadata["fixing_steps"] <= step_index)
                if not np.any(known_mask):
                    continue
                valuation_market = valuation_market.with_forward_fixings(
                    curve_key,
                    ForwardRateFixings(
                        start_dates=metadata["start_dates"][known_mask],
                        end_dates=metadata["end_dates"][known_mask],
                        rates=metadata["rates"][:, known_mask],
                    ),
                )
            valuation_markets.append(valuation_market)

        return tuple(valuation_markets)

    def markets_for_swap(self, swap: CrossCurrencySwap) -> tuple[Market, ...]:
        return self.markets_for_floating_legs(
            tuple(leg for leg in swap.legs if isinstance(leg, FloatingLeg))
        )

    def bumped_market(
        self,
        step_index: int,
        curve_factor_bumps: Mapping[str, float] | None = None,
        basis_factor_bumps: Mapping[str, float] | None = None,
        fx_spot_bumps: Mapping[tuple[str, str], float] | None = None,
    ) -> Market:
        step_date = self.observation_dates[step_index]
        normalized_curve_bumps = (
            {key.upper(): value for key, value in curve_factor_bumps.items()}
            if curve_factor_bumps is not None
            else {}
        )
        normalized_basis_bumps = (
            {key.upper(): value for key, value in basis_factor_bumps.items()}
            if basis_factor_bumps is not None
            else {}
        )
        normalized_fx_bumps = (
            {(base.upper(), quote.upper()): value for (base, quote), value in fx_spot_bumps.items()}
            if fx_spot_bumps is not None
            else {}
        )

        curves = {}
        for curve_key, model in self.curve_models.items():
            factor = self.curve_factors[curve_key][step_index].copy()
            if curve_key in normalized_curve_bumps:
                factor += normalized_curve_bumps[curve_key]
            curves[curve_key.upper()] = model.curve_from_factor(
                self.base_market.discount_curve(curve_key),
                step_date,
                factor,
            )

        basis_curves = {}
        for basis_curve_key, model in self.basis_models.items():
            factor = self.basis_factors[basis_curve_key][step_index].copy()
            if basis_curve_key in normalized_basis_bumps:
                factor += normalized_basis_bumps[basis_curve_key]
            basis_curves[basis_curve_key.upper()] = model.curve_from_factor(
                self.base_market.basis_curve(basis_curve_key),
                step_date,
                factor,
            )

        fx_rates = {}
        for pair, values in self.fx_spots.items():
            spot = values[step_index].copy()
            if pair in normalized_fx_bumps:
                spot += normalized_fx_bumps[pair]
            fx_rates[pair] = spot

        return Market(discount_curves=curves, fx_rates=fx_rates, basis_curves=basis_curves)


@dataclass(frozen=True)
class SimpleXCCYSimulator:
    base_market: Market
    observation_dates: NDArray[np.datetime64]
    curve_models: Mapping[str, CurveModel]
    fx_models: Mapping[tuple[str, str], FXModel]
    basis_models: Mapping[str, BasisModel]
    factor_correlation: NDArray[np.float64] | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        dates = to_datetime64(self.observation_dates).reshape(-1)
        if dates.shape[0] < 2:
            raise ValueError("Simulation requires at least two observation dates")
        if np.any(dates[1:] <= dates[:-1]):
            raise ValueError("observation_dates must be strictly increasing")
        if self.base_market.reference_date != dates[0]:
            raise ValueError("base_market reference_date must match the first observation date")
        if self.base_market.n_scenarios != 1 or self.base_market.n_paths != 1:
            raise ValueError("SimpleXCCYSimulator expects a base market with shape (1 scenario, 1 path)")

        required_curve_keys = {key.upper() for key in self.base_market.discount_curves}
        if required_curve_keys != {key.upper() for key in self.curve_models}:
            raise ValueError("curve_models must be provided for every discount curve in the base market")
        if any(curve.node_dates[-1] <= dates[-1] for curve in self.base_market.discount_curves.values()):
            raise ValueError(
                "Each discount curve must have at least one node strictly after the last observation date"
            )

        required_basis_keys = {key.upper() for key in self.base_market.basis_curves}
        if required_basis_keys != {key.upper() for key in self.basis_models}:
            raise ValueError("basis_models must be provided for every basis curve in the base market")
        if any(curve.node_dates[-1] <= dates[-1] for curve in self.base_market.basis_curves.values()):
            raise ValueError(
                "Each basis curve must have at least one node strictly after the last observation date"
            )

        required_fx_pairs = {pair for pair in self.base_market.fx_rates}
        provided_fx_pairs = {(base.upper(), quote.upper()) for base, quote in self.fx_models}
        if required_fx_pairs != provided_fx_pairs:
            raise ValueError("fx_models must be provided for every FX pair in the base market")
        for model in self.fx_models.values():
            if model.base_curve_key.upper() not in required_curve_keys:
                raise ValueError(f"Unknown base curve key on FX model: {model.base_curve_key}")
            if model.quote_curve_key.upper() not in required_curve_keys:
                raise ValueError(f"Unknown quote curve key on FX model: {model.quote_curve_key}")

        object.__setattr__(self, "observation_dates", dates)
        object.__setattr__(
            self,
            "curve_models",
            {key.upper(): value for key, value in self.curve_models.items()},
        )
        object.__setattr__(
            self,
            "basis_models",
            {key.upper(): value for key, value in self.basis_models.items()},
        )
        object.__setattr__(
            self,
            "fx_models",
            {(base.upper(), quote.upper()): value for (base, quote), value in self.fx_models.items()},
        )
        if self.factor_correlation is not None:
            factor_count = len(self.curve_models) + len(self.basis_models) + len(self.fx_models)
            correlation = np.asarray(self.factor_correlation, dtype=np.float64)
            if correlation.shape != (factor_count, factor_count):
                raise ValueError("factor_correlation must have shape (factor_count, factor_count)")
            if not np.allclose(correlation, correlation.T, rtol=0.0, atol=1.0e-12):
                raise ValueError("factor_correlation must be symmetric")
            if not np.allclose(np.diag(correlation), 1.0, rtol=0.0, atol=1.0e-12):
                raise ValueError("factor_correlation diagonal must be 1.0")
            np.linalg.cholesky(correlation + 1.0e-12 * np.eye(factor_count))
            object.__setattr__(self, "factor_correlation", correlation)

    def simulate(self, n_paths: int) -> SimulationResult:
        if n_paths <= 0:
            raise ValueError("n_paths must be strictly positive")
        rng = np.random.default_rng(self.seed)
        factor_order = (
            [("curve", curve_key) for curve_key in self.curve_models]
            + [("basis", basis_curve_key) for basis_curve_key in self.basis_models]
            + [("fx", pair) for pair in self.fx_models]
        )
        normal_draws = self._factor_normals(
            step_count=self.observation_dates.shape[0] - 1,
            n_paths=n_paths,
            factor_count=len(factor_order),
            rng=rng,
        )
        factor_normals = {
            factor_id: normal_draws[..., factor_index]
            for factor_index, factor_id in enumerate(factor_order)
        }

        curve_factors = {
            curve_key: model.simulate_factor_paths(
                self.observation_dates,
                n_paths,
                rng=rng,
                normals=factor_normals[("curve", curve_key)],
            )
            for curve_key, model in self.curve_models.items()
        }
        basis_factors = {
            basis_curve_key: model.simulate_factor_paths(
                self.observation_dates,
                n_paths,
                rng=rng,
                normals=factor_normals[("basis", basis_curve_key)],
            )
            for basis_curve_key, model in self.basis_models.items()
        }
        fx_spots = {
            pair: model.simulate_spot_paths(
                self.observation_dates,
                self.base_market,
                dict(self.curve_models),
                curve_factors,
                n_paths,
                rng=rng,
                normals=factor_normals[("fx", pair)],
            )
            for pair, model in self.fx_models.items()
        }

        markets = tuple(self._market_at(step_index, curve_factors, basis_factors, fx_spots) for step_index in range(self.observation_dates.shape[0]))
        fx_forward_node_dates, fx_forward_curves = self._build_forward_fx_curves(markets, fx_spots)

        return SimulationResult(
            observation_dates=self.observation_dates,
            markets=markets,
            base_market=self.base_market,
            curve_models=dict(self.curve_models),
            basis_models=dict(self.basis_models),
            fx_models=dict(self.fx_models),
            curve_factors=curve_factors,
            basis_factors=basis_factors,
            fx_spots=fx_spots,
            fx_forward_node_dates=fx_forward_node_dates,
            fx_forward_curves=fx_forward_curves,
        )

    def _market_at(
        self,
        step_index: int,
        curve_factors: dict[str, NDArray[np.float64]],
        basis_factors: dict[str, NDArray[np.float64]],
        fx_spots: dict[tuple[str, str], NDArray[np.float64]],
    ) -> Market:
        step_date = self.observation_dates[step_index]
        curves = {
            curve_key: model.curve_from_factor(
                self.base_market.discount_curve(curve_key),
                step_date,
                curve_factors[curve_key][step_index],
            )
            for curve_key, model in self.curve_models.items()
        }
        basis_curves = {
            basis_curve_key: model.curve_from_factor(
                self.base_market.basis_curve(basis_curve_key),
                step_date,
                basis_factors[basis_curve_key][step_index],
            )
            for basis_curve_key, model in self.basis_models.items()
        }
        fx_rates = {
            pair: values[step_index]
            for pair, values in fx_spots.items()
        }
        return Market(discount_curves=curves, fx_rates=fx_rates, basis_curves=basis_curves)

    def _build_forward_fx_curves(
        self,
        markets: tuple[Market, ...],
        fx_spots: dict[tuple[str, str], NDArray[np.float64]],
    ) -> tuple[dict[tuple[str, str], NDArray[np.datetime64]], dict[tuple[str, str], NDArray[np.float64]]]:
        node_dates_by_pair: dict[tuple[str, str], NDArray[np.datetime64]] = {}
        forward_curves_by_pair: dict[tuple[str, str], NDArray[np.float64]] = {}

        for pair, model in self.fx_models.items():
            base_curve = self.base_market.discount_curve(model.base_curve_key)
            quote_curve = self.base_market.discount_curve(model.quote_curve_key)
            node_dates = np.unique(np.concatenate([base_curve.node_dates, quote_curve.node_dates]))
            node_dates_by_pair[pair] = node_dates

            forward_curves = []
            for step_index, market in enumerate(markets):
                base_curve_step = market.discount_curve(model.base_curve_key)
                quote_curve_step = market.discount_curve(model.quote_curve_key)
                forward_curves.append(
                    model.forward_curve(
                        fx_spots[pair][step_index],
                        base_curve_step,
                        quote_curve_step,
                        node_dates,
                    )
                )
            forward_curves_by_pair[pair] = np.stack(forward_curves, axis=0)

        return node_dates_by_pair, forward_curves_by_pair

    def _factor_normals(
        self,
        step_count: int,
        n_paths: int,
        factor_count: int,
        rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        independent = rng.standard_normal((step_count, n_paths, factor_count))
        if self.factor_correlation is None:
            return independent

        cholesky = np.linalg.cholesky(self.factor_correlation)
        return independent @ cholesky.T
