from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .conventions import (
    ACT_360,
    MODIFIED_FOLLOWING,
    add_business_days,
    add_months,
    adjust_business_days,
    is_end_of_month,
    normalize_payment_frequency,
    to_datetime64,
    year_fraction,
)


@dataclass(frozen=True)
class Schedule:
    accrual_start: NDArray[np.datetime64]
    accrual_end: NDArray[np.datetime64]
    payment_date: NDArray[np.datetime64]
    fixing_date: NDArray[np.datetime64]
    accrual_factor: NDArray[np.float64]

    def __post_init__(self) -> None:
        accrual_start = to_datetime64(self.accrual_start).reshape(-1)
        accrual_end = to_datetime64(self.accrual_end).reshape(-1)
        payment_date = to_datetime64(self.payment_date).reshape(-1)
        fixing_date = to_datetime64(self.fixing_date).reshape(-1)
        accrual_factor = np.asarray(self.accrual_factor, dtype=np.float64).reshape(-1)

        period_count = accrual_start.shape[0]
        if not all(array.shape[0] == period_count for array in (accrual_end, payment_date, fixing_date, accrual_factor)):
            raise ValueError("All schedule arrays must have the same length")
        if period_count == 0:
            raise ValueError("Schedule must contain at least one period")
        if np.any(accrual_end < accrual_start):
            raise ValueError("accrual_end must be on or after accrual_start")

        object.__setattr__(self, "accrual_start", accrual_start)
        object.__setattr__(self, "accrual_end", accrual_end)
        object.__setattr__(self, "payment_date", payment_date)
        object.__setattr__(self, "fixing_date", fixing_date)
        object.__setattr__(self, "accrual_factor", accrual_factor)

    @property
    def period_count(self) -> int:
        return int(self.accrual_start.shape[0])

    @property
    def start_date(self) -> np.datetime64:
        return self.accrual_start[0]

    @property
    def end_date(self) -> np.datetime64:
        return self.accrual_end[-1]


def generate_schedule(
    start_date: np.datetime64,
    end_date: np.datetime64,
    frequency: str | int,
    day_count: str = ACT_360,
    business_day_convention: str = MODIFIED_FOLLOWING,
    payment_lag_business_days: int = 0,
    preserve_eom: bool | None = None,
) -> Schedule:
    start = to_datetime64(start_date).reshape(())
    end = to_datetime64(end_date).reshape(())
    if end <= start:
        raise ValueError("end_date must be after start_date")

    months = normalize_payment_frequency(frequency)
    if preserve_eom is None:
        preserve_eom = bool(is_end_of_month(start))

    boundaries = [end]
    current = end
    while current > start:
        previous = add_months(current, -months, preserve_eom=preserve_eom).reshape(())
        if previous < start:
            previous = start
        boundaries.append(previous)
        current = previous
    boundaries = np.asarray(boundaries[::-1], dtype="datetime64[D]")

    adjusted_boundaries = adjust_business_days(boundaries, business_day_convention)
    accrual_start = adjusted_boundaries[:-1]
    accrual_end = adjusted_boundaries[1:]
    payment_date = add_business_days(accrual_end, payment_lag_business_days)
    fixing_date = accrual_start.copy()
    accrual_factor = year_fraction(accrual_start, accrual_end, day_count)

    return Schedule(
        accrual_start=accrual_start,
        accrual_end=accrual_end,
        payment_date=payment_date,
        fixing_date=fixing_date,
        accrual_factor=accrual_factor,
    )
