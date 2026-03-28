from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ..instruments.base import Instrument
from ..pricing.base import BasePricer

if TYPE_CHECKING:
    from ..instruments.products import FloatingLeg
    from ..market_data.market import Market
    from ..simulation.engine import SimulationResult


@dataclass(frozen=True)
class HedgeTrade:
    name: str
    instrument: Instrument
    pricer: BasePricer

    def floating_legs(self) -> tuple["FloatingLeg", ...]:
        return self.instrument.floating_legs()


class RiskFactor(ABC):
    def __init__(self, label: str, category: str, bump_size: float) -> None:
        self.label = label
        self.category = category
        self.bump_size = float(bump_size)

    @abstractmethod
    def bumped_market(
        self,
        simulation_result: "SimulationResult",
        step_index: int,
    ) -> "Market":
        raise NotImplementedError

    @abstractmethod
    def realized_change(
        self,
        simulation_result: "SimulationResult",
        step_index: int,
    ) -> NDArray[np.float64]:
        raise NotImplementedError


class HedgeInstrumentTemplate(ABC):
    name: str

    @abstractmethod
    def build_trade(
        self,
        step_market: "Market",
        next_observation_date: np.datetime64,
    ) -> HedgeTrade | None:
        raise NotImplementedError

    def floating_legs(self) -> tuple["FloatingLeg", ...]:
        return ()


class HedgingStrategy(ABC):
    @abstractmethod
    def hedge_step(
        self,
        target_instrument: Instrument,
        target_pricer: BasePricer,
        simulation_result: "SimulationResult",
        valuation_market: "Market",
        step_index: int,
        reporting_currency: str,
    ):
        raise NotImplementedError
