from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

from ..market_data.curves import BasisCurve, DiscountCurve
from ..market_data.market import Market


class CurveModel(ABC):
    curve_key: str

    @abstractmethod
    def simulate_factor_paths(
        self,
        observation_dates: NDArray[np.datetime64],
        n_paths: int,
        rng: np.random.Generator | None = None,
        normals: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        raise NotImplementedError

    @abstractmethod
    def curve_from_factor(
        self,
        base_curve: DiscountCurve,
        reference_date: np.datetime64,
        factor: NDArray[np.float64],
    ) -> DiscountCurve:
        raise NotImplementedError


class BasisModel(ABC):
    basis_curve_key: str

    @abstractmethod
    def simulate_factor_paths(
        self,
        observation_dates: NDArray[np.datetime64],
        n_paths: int,
        rng: np.random.Generator | None = None,
        normals: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        raise NotImplementedError

    @abstractmethod
    def curve_from_factor(
        self,
        base_curve: BasisCurve,
        reference_date: np.datetime64,
        factor: NDArray[np.float64],
    ) -> BasisCurve:
        raise NotImplementedError


class FXModel(ABC):
    pair: tuple[str, str]

    @abstractmethod
    def simulate_spot_paths(
        self,
        observation_dates: NDArray[np.datetime64],
        base_market: Market,
        curve_models: dict[str, CurveModel],
        curve_factors: dict[str, NDArray[np.float64]],
        n_paths: int,
        rng: np.random.Generator | None = None,
        normals: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        raise NotImplementedError
