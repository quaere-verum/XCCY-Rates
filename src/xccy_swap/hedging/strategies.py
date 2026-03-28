from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..instruments.base import Instrument
from ..market_data.market import Market
from ..pricing.base import BasePricer
from ..simulation.engine import SimulationResult
from .base import HedgeTrade, HedgingStrategy, RiskFactor
from .universe import HedgeUniverse


@dataclass(frozen=True)
class HedgeStepResult:
    trades: tuple[HedgeTrade, ...]
    quantities: dict[str, NDArray[np.float64]]
    target_exposures: dict[str, NDArray[np.float64]]
    hedge_exposures: dict[str, dict[str, NDArray[np.float64]]]


def _attach_forward_fixings(market: Market, reference_market: Market) -> Market:
    updated_market = market
    for curve_key, fixings in reference_market.forward_fixings.items():
        updated_market = updated_market.with_forward_fixings(curve_key, fixings)
    return updated_market


def _instrument_exposures(
    instrument: Instrument,
    pricer: BasePricer,
    simulation_result: SimulationResult,
    valuation_market: Market,
    step_index: int,
    reporting_currency: str,
    risk_factors: tuple[RiskFactor, ...],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    base_value = pricer.present_value(instrument, valuation_market, reporting_currency)[0]
    exposures = np.zeros((len(risk_factors), valuation_market.n_paths), dtype=np.float64)
    for factor_index, factor in enumerate(risk_factors):
        bumped_market = _attach_forward_fixings(
            factor.bumped_market(simulation_result, step_index),
            valuation_market,
        )
        bumped_value = pricer.present_value(instrument, bumped_market, reporting_currency)[0]
        exposures[factor_index] = (bumped_value - base_value) / factor.bump_size
    return base_value, exposures


@dataclass(frozen=True)
class BestFitHedgeStrategy(HedgingStrategy):
    hedge_universe: HedgeUniverse
    risk_factors: tuple[RiskFactor, ...]
    factor_weights: dict[str, float] | None = None
    instrument_penalties: dict[str, float] | None = None
    ridge: float = 1.0e-8

    def hedge_step(
        self,
        target_instrument: Instrument,
        target_pricer: BasePricer,
        simulation_result: SimulationResult,
        valuation_market: Market,
        step_index: int,
        reporting_currency: str,
    ) -> HedgeStepResult:
        target_base_value, target_exposures = _instrument_exposures(
            target_instrument,
            target_pricer,
            simulation_result,
            valuation_market,
            step_index,
            reporting_currency,
            self.risk_factors,
        )
        del target_base_value

        active_trades: list[HedgeTrade] = []
        active_exposures: list[NDArray[np.float64]] = []
        hedge_exposure_map: dict[str, dict[str, NDArray[np.float64]]] = {}
        next_observation_date = simulation_result.observation_dates[step_index + 1]

        for template in self.hedge_universe.templates:
            trade = template.build_trade(valuation_market, next_observation_date)
            if trade is None:
                continue
            _, exposures = _instrument_exposures(
                trade.instrument,
                trade.pricer,
                simulation_result,
                valuation_market,
                step_index,
                reporting_currency,
                self.risk_factors,
            )
            active_trades.append(trade)
            active_exposures.append(exposures)
            hedge_exposure_map[trade.name] = {
                factor.label: exposures[factor_index]
                for factor_index, factor in enumerate(self.risk_factors)
            }

        target_exposure_map = {
            factor.label: target_exposures[factor_index]
            for factor_index, factor in enumerate(self.risk_factors)
        }
        if not active_trades:
            return HedgeStepResult(
                trades=tuple(),
                quantities={},
                target_exposures=target_exposure_map,
                hedge_exposures={},
            )

        exposure_cube = np.stack(active_exposures, axis=-1)
        exposure_by_path = np.transpose(exposure_cube, (1, 0, 2))
        target_by_path = -target_exposures.T
        weights = np.asarray(
            [
                1.0 if self.factor_weights is None else self.factor_weights.get(factor.label, 1.0)
                for factor in self.risk_factors
            ],
            dtype=np.float64,
        )
        weighted_exposure = exposure_by_path * weights.reshape(1, -1, 1)
        weighted_target = target_by_path * weights.reshape(1, -1)
        instrument_count = len(active_trades)
        penalties = np.asarray(
            [
                1.0 if self.instrument_penalties is None else self.instrument_penalties.get(trade.name, 1.0)
                for trade in active_trades
            ],
            dtype=np.float64,
        )
        lhs = np.einsum("pfi,pfj->pij", weighted_exposure, weighted_exposure)
        lhs = lhs + self.ridge * np.diag(penalties**2).reshape(1, instrument_count, instrument_count)
        rhs = np.einsum("pfi,pf->pi", weighted_exposure, weighted_target)
        quantities = np.linalg.solve(lhs, rhs[..., np.newaxis])[..., 0].T

        return HedgeStepResult(
            trades=tuple(active_trades),
            quantities={
                trade.name: quantities[trade_index]
                for trade_index, trade in enumerate(active_trades)
            },
            target_exposures=target_exposure_map,
            hedge_exposures=hedge_exposure_map,
        )
