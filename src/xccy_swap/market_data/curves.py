from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..core.conventions import ACT_360, ACT_365F, to_datetime64, year_fraction


def _normalize_curve_cube(
    values: ArrayLike,
    node_count: int,
    value_name: str = "curve values",
) -> NDArray[np.float64]:
    cube = np.asarray(values, dtype=np.float64)
    if cube.ndim == 1:
        cube = cube[np.newaxis, np.newaxis, :]
    elif cube.ndim == 2:
        cube = cube[np.newaxis, :, :]
    elif cube.ndim != 3:
        raise ValueError(
            f"{value_name} must have shape (node,), (path, node), or (scenario, path, node)"
        )

    if cube.shape[-1] != node_count:
        raise ValueError(f"Last axis of {value_name} must match node_dates length")
    return cube


@dataclass(frozen=True)
class DiscountCurve:
    reference_date: np.datetime64
    node_dates: NDArray[np.datetime64]
    discount_factors: NDArray[np.float64]
    currency: str | None = None
    day_count: str = ACT_365F
    interpolation: str = "log_linear_df"

    def __post_init__(self) -> None:
        reference_date = to_datetime64(self.reference_date).reshape(())
        node_dates = to_datetime64(self.node_dates).reshape(-1)
        if node_dates.size == 0:
            raise ValueError("node_dates must not be empty")
        if np.any(node_dates <= reference_date):
            raise ValueError("All curve nodes must be strictly after the reference date")
        if np.any(node_dates[1:] <= node_dates[:-1]):
            raise ValueError("node_dates must be strictly increasing")
        if self.interpolation != "log_linear_df":
            raise ValueError("Only log_linear_df interpolation is supported")

        discount_factors = _normalize_curve_cube(
            self.discount_factors,
            node_dates.shape[0],
            "discount_factors",
        )
        if np.any(discount_factors <= 0.0):
            raise ValueError("Discount factors must be strictly positive")

        object.__setattr__(self, "reference_date", reference_date)
        object.__setattr__(self, "node_dates", node_dates)
        object.__setattr__(self, "discount_factors", discount_factors)
        object.__setattr__(self, "currency", None if self.currency is None else self.currency.upper())

    @property
    def n_scenarios(self) -> int:
        return int(self.discount_factors.shape[0])

    @property
    def n_paths(self) -> int:
        return int(self.discount_factors.shape[1])

    @property
    def n_nodes(self) -> int:
        return int(self.discount_factors.shape[2])

    @property
    def node_times(self) -> NDArray[np.float64]:
        return np.asarray(
            year_fraction(self.reference_date, self.node_dates, self.day_count),
            dtype=np.float64,
        )

    def with_discount_factors(self, discount_factors: ArrayLike) -> "DiscountCurve":
        return replace(self, discount_factors=np.asarray(discount_factors, dtype=np.float64))

    def discount_factor(self, target_dates: ArrayLike) -> NDArray[np.float64]:
        target = to_datetime64(target_dates)
        target_shape = target.shape
        flat_target = target.reshape(-1)

        result = np.ones((self.n_scenarios, self.n_paths, flat_target.shape[0]), dtype=np.float64)
        positive_mask = flat_target > self.reference_date
        if not np.any(positive_mask):
            return result.reshape((self.n_scenarios, self.n_paths) + target_shape)

        flat_times = np.zeros(flat_target.shape[0], dtype=np.float64)
        flat_times[positive_mask] = np.asarray(
            year_fraction(self.reference_date, flat_target[positive_mask], self.day_count),
            dtype=np.float64,
        )

        positive_times = flat_times[positive_mask]
        node_times = self.node_times
        right_indices = np.searchsorted(node_times, positive_times, side="left")
        interpolated = np.empty(
            (self.n_scenarios, self.n_paths, positive_times.shape[0]),
            dtype=np.float64,
        )

        before_mask = right_indices == 0
        middle_mask = (right_indices > 0) & (right_indices < self.n_nodes)
        after_mask = right_indices == self.n_nodes

        if np.any(before_mask):
            right_time = node_times[0]
            right_log_df = np.log(self.discount_factors[..., 0])[..., np.newaxis]
            weight = positive_times[before_mask] / right_time
            interpolated[..., before_mask] = np.exp(right_log_df * weight[np.newaxis, np.newaxis, :])

        if np.any(middle_mask):
            left_indices = right_indices[middle_mask] - 1
            right_middle_indices = right_indices[middle_mask]
            left_time = node_times[left_indices]
            right_time = node_times[right_middle_indices]
            left_log_df = np.log(np.take(self.discount_factors, left_indices, axis=-1))
            right_log_df = np.log(np.take(self.discount_factors, right_middle_indices, axis=-1))
            weight = (positive_times[middle_mask] - left_time) / (right_time - left_time)
            interpolated[..., middle_mask] = left_log_df + weight[np.newaxis, np.newaxis, :] * (
                right_log_df - left_log_df
            )
            interpolated[..., middle_mask] = np.exp(interpolated[..., middle_mask])

        if np.any(after_mask):
            if self.n_nodes == 1:
                flat_zero_rate = -np.log(self.discount_factors[..., 0]) / node_times[0]
                interpolated[..., after_mask] = np.exp(
                    -flat_zero_rate[..., np.newaxis] * positive_times[after_mask][np.newaxis, np.newaxis, :]
                )
            else:
                left_time = node_times[-2]
                right_time = node_times[-1]
                left_log_df = np.log(self.discount_factors[..., -2])[..., np.newaxis]
                right_log_df = np.log(self.discount_factors[..., -1])[..., np.newaxis]
                weight = (positive_times[after_mask] - left_time) / (right_time - left_time)
                interpolated[..., after_mask] = np.exp(
                    left_log_df + weight[np.newaxis, np.newaxis, :] * (right_log_df - left_log_df)
                )

        result[..., positive_mask] = interpolated
        return result.reshape((self.n_scenarios, self.n_paths) + target_shape)

    def zero_rate(self, target_dates: ArrayLike) -> NDArray[np.float64]:
        target = to_datetime64(target_dates)
        target_shape = target.shape
        flat_target = target.reshape(-1)
        positive_mask = flat_target > self.reference_date

        rates = np.zeros((self.n_scenarios, self.n_paths, flat_target.shape[0]), dtype=np.float64)
        if np.any(positive_mask):
            times = np.asarray(
                year_fraction(self.reference_date, flat_target[positive_mask], self.day_count),
                dtype=np.float64,
            )
            dfs = self.discount_factor(flat_target[positive_mask])
            rates[..., positive_mask] = -np.log(dfs) / times[np.newaxis, np.newaxis, :]
        return rates.reshape((self.n_scenarios, self.n_paths) + target_shape)

    def forward_rate(
        self,
        start_dates: ArrayLike,
        end_dates: ArrayLike,
        day_count: str = ACT_360,
    ) -> NDArray[np.float64]:
        start = to_datetime64(start_dates)
        end = to_datetime64(end_dates)
        if np.any(end <= start):
            raise ValueError("end_dates must be after start_dates")

        accrual = np.asarray(year_fraction(start, end, day_count), dtype=np.float64)
        start_df = self.discount_factor(start)
        end_df = self.discount_factor(end)
        return (start_df / end_df - 1.0) / accrual.reshape((1, 1) + accrual.shape)


@dataclass(frozen=True)
class BasisCurve:
    reference_date: np.datetime64
    node_dates: NDArray[np.datetime64]
    spreads: NDArray[np.float64]
    key: str | None = None
    day_count: str = ACT_365F
    interpolation: str = "linear"

    def __post_init__(self) -> None:
        reference_date = to_datetime64(self.reference_date).reshape(())
        node_dates = to_datetime64(self.node_dates).reshape(-1)
        if node_dates.size == 0:
            raise ValueError("node_dates must not be empty")
        if np.any(node_dates <= reference_date):
            raise ValueError("All basis curve nodes must be strictly after the reference date")
        if np.any(node_dates[1:] <= node_dates[:-1]):
            raise ValueError("node_dates must be strictly increasing")
        if self.interpolation != "linear":
            raise ValueError("Only linear interpolation is supported for BasisCurve")

        spreads = _normalize_curve_cube(self.spreads, node_dates.shape[0], "spreads")

        object.__setattr__(self, "reference_date", reference_date)
        object.__setattr__(self, "node_dates", node_dates)
        object.__setattr__(self, "spreads", spreads)
        object.__setattr__(self, "key", None if self.key is None else self.key.upper())

    @property
    def n_scenarios(self) -> int:
        return int(self.spreads.shape[0])

    @property
    def n_paths(self) -> int:
        return int(self.spreads.shape[1])

    @property
    def n_nodes(self) -> int:
        return int(self.spreads.shape[2])

    @property
    def node_times(self) -> NDArray[np.float64]:
        return np.asarray(
            year_fraction(self.reference_date, self.node_dates, self.day_count),
            dtype=np.float64,
        )

    def with_spreads(self, spreads: ArrayLike) -> "BasisCurve":
        return replace(self, spreads=np.asarray(spreads, dtype=np.float64))

    def spread(self, target_dates: ArrayLike) -> NDArray[np.float64]:
        target = to_datetime64(target_dates)
        target_shape = target.shape
        flat_target = target.reshape(-1)

        target_times = np.zeros(flat_target.shape[0], dtype=np.float64)
        positive_mask = flat_target > self.reference_date
        if np.any(positive_mask):
            target_times[positive_mask] = np.asarray(
                year_fraction(self.reference_date, flat_target[positive_mask], self.day_count),
                dtype=np.float64,
            )

        node_times = self.node_times
        right_indices = np.searchsorted(node_times, target_times, side="left")
        interpolated = np.empty(
            (self.n_scenarios, self.n_paths, flat_target.shape[0]),
            dtype=np.float64,
        )

        before_mask = right_indices == 0
        middle_mask = (right_indices > 0) & (right_indices < self.n_nodes)
        after_mask = right_indices == self.n_nodes

        if np.any(before_mask):
            interpolated[..., before_mask] = self.spreads[..., 0][..., np.newaxis]

        if np.any(middle_mask):
            left_indices = right_indices[middle_mask] - 1
            right_middle_indices = right_indices[middle_mask]
            left_time = node_times[left_indices]
            right_time = node_times[right_middle_indices]
            left_spread = np.take(self.spreads, left_indices, axis=-1)
            right_spread = np.take(self.spreads, right_middle_indices, axis=-1)
            weight = (target_times[middle_mask] - left_time) / (right_time - left_time)
            interpolated[..., middle_mask] = left_spread + weight[np.newaxis, np.newaxis, :] * (
                right_spread - left_spread
            )

        if np.any(after_mask):
            interpolated[..., after_mask] = self.spreads[..., -1][..., np.newaxis]

        return interpolated.reshape((self.n_scenarios, self.n_paths) + target_shape)
