from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import numpy as np
from numpy.typing import NDArray

from ..core.cashflows import CashflowBlock
from ..instruments.base import Instrument
from ..market_data.market import Market

InstrumentT = TypeVar("InstrumentT", bound=Instrument)


class BasePricer(ABC, Generic[InstrumentT]):
    @abstractmethod
    def present_value(
        self,
        instrument: InstrumentT,
        market: Market,
        reporting_currency: str | None = None,
    ) -> NDArray[np.float64]:
        raise NotImplementedError

    @abstractmethod
    def cashflow_blocks(
        self,
        instrument: InstrumentT,
        market: Market,
    ) -> tuple[CashflowBlock, ...]:
        raise NotImplementedError
