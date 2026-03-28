from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..conventions import to_datetime64


def _normalize_fixing_cube(rates: ArrayLike, fixing_count: int) -> NDArray[np.float64]:
    cube = np.asarray(rates, dtype=np.float64)
    if cube.ndim == 1:
        cube = cube[np.newaxis, np.newaxis, :]
    elif cube.ndim == 2:
        cube = cube[np.newaxis, :, :]
    elif cube.ndim != 3:
        raise ValueError(
            "Fixing rates must have shape (fixing,), (path, fixing), or (scenario, path, fixing)"
        )

    if cube.shape[-1] != fixing_count:
        raise ValueError("Last axis of rates must match the number of fixing periods")
    return cube


@dataclass(frozen=True)
class ForwardRateFixings:
    start_dates: NDArray[np.datetime64]
    end_dates: NDArray[np.datetime64]
    rates: NDArray[np.float64]

    def __post_init__(self) -> None:
        start_dates = to_datetime64(self.start_dates).reshape(-1)
        end_dates = to_datetime64(self.end_dates).reshape(-1)
        if start_dates.shape != end_dates.shape:
            raise ValueError("start_dates and end_dates must have the same shape")
        if np.any(end_dates <= start_dates):
            raise ValueError("Forward-rate fixing end dates must be after start dates")

        rates = _normalize_fixing_cube(self.rates, start_dates.shape[0])

        object.__setattr__(self, "start_dates", start_dates)
        object.__setattr__(self, "end_dates", end_dates)
        object.__setattr__(self, "rates", rates)

    @property
    def n_scenarios(self) -> int:
        return int(self.rates.shape[0])

    @property
    def n_paths(self) -> int:
        return int(self.rates.shape[1])

    @property
    def fixing_count(self) -> int:
        return int(self.rates.shape[2])

    def with_rates(self, rates: ArrayLike) -> "ForwardRateFixings":
        return replace(self, rates=np.asarray(rates, dtype=np.float64))

    def broadcast_to_scenarios(self, scenario_count: int) -> "ForwardRateFixings":
        if self.n_scenarios == scenario_count:
            return self
        if self.n_scenarios != 1:
            raise ValueError(
                "broadcast_to_scenarios only supports fixings with a single base scenario"
            )
        return self.with_rates(np.repeat(self.rates, scenario_count, axis=0))

    def lookup(
        self,
        start_dates: ArrayLike,
        end_dates: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        query_start = to_datetime64(start_dates)
        query_end = to_datetime64(end_dates)
        if query_start.shape != query_end.shape:
            raise ValueError("lookup start_dates and end_dates must have the same shape")

        flat_start = query_start.reshape(-1)
        flat_end = query_end.reshape(-1)
        query_count = flat_start.shape[0]

        matched = np.zeros(query_count, dtype=np.bool_)
        rates = np.full((self.n_scenarios, self.n_paths, query_count), np.nan, dtype=np.float64)

        if self.fixing_count == 0:
            return rates.reshape((self.n_scenarios, self.n_paths) + query_start.shape), matched.reshape(
                query_start.shape
            )

        matches = (
            (self.start_dates[:, np.newaxis] == flat_start[np.newaxis, :])
            & (self.end_dates[:, np.newaxis] == flat_end[np.newaxis, :])
        )
        match_count = np.sum(matches, axis=0)
        if np.any(match_count > 1):
            raise ValueError("Each queried fixing period must map to at most one stored rate")

        matched = match_count == 1
        if np.any(matched):
            indices = np.argmax(matches[:, matched], axis=0)
            rates[..., matched] = np.take(self.rates, indices, axis=-1)

        return rates.reshape((self.n_scenarios, self.n_paths) + query_start.shape), matched.reshape(
            query_start.shape
        )
