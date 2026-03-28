from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

ACT_360 = "ACT/360"
ACT_365F = "ACT/365F"
THIRTY_360 = "30/360"

UNADJUSTED = "unadjusted"
FOLLOWING = "following"
MODIFIED_FOLLOWING = "modified_following"
PRECEDING = "preceding"

MONTHLY = 1
QUARTERLY = 3
SEMI_ANNUAL = 6
ANNUAL = 12

PAY = "pay"
RECEIVE = "receive"


def normalize_day_count(day_count: str) -> str:
    normalized = day_count.strip().upper().replace(" ", "")
    aliases = {
        "ACT/360": ACT_360,
        "ACT360": ACT_360,
        "ACT/365F": ACT_365F,
        "ACT365F": ACT_365F,
        "ACT/365": ACT_365F,
        "30/360": THIRTY_360,
        "30360": THIRTY_360,
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported day-count convention: {day_count}") from exc


def normalize_business_day_convention(convention: str) -> str:
    normalized = convention.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "unadjusted": UNADJUSTED,
        "following": FOLLOWING,
        "modified_following": MODIFIED_FOLLOWING,
        "mod_following": MODIFIED_FOLLOWING,
        "preceding": PRECEDING,
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported business-day convention: {convention}") from exc


def normalize_payment_frequency(frequency: str | int) -> int:
    if isinstance(frequency, int):
        if frequency in (MONTHLY, QUARTERLY, SEMI_ANNUAL, ANNUAL):
            return frequency
        raise ValueError(f"Unsupported payment frequency: {frequency}")

    normalized = frequency.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "1m": MONTHLY,
        "monthly": MONTHLY,
        "3m": QUARTERLY,
        "quarterly": QUARTERLY,
        "6m": SEMI_ANNUAL,
        "semi_annual": SEMI_ANNUAL,
        "semiannual": SEMI_ANNUAL,
        "12m": ANNUAL,
        "annual": ANNUAL,
        "yearly": ANNUAL,
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported payment frequency: {frequency}") from exc


def pay_receive_sign(pay_receive: str) -> float:
    normalized = pay_receive.strip().lower()
    if normalized == RECEIVE:
        return 1.0
    if normalized == PAY:
        return -1.0
    raise ValueError(f"Unsupported pay/receive direction: {pay_receive}")


def to_datetime64(value: ArrayLike) -> NDArray[np.datetime64]:
    return np.asarray(value, dtype="datetime64[D]")


def to_float64(value: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(value, dtype=np.float64)


def year_fraction(
    start_date: ArrayLike,
    end_date: ArrayLike,
    day_count: str = ACT_360,
) -> NDArray[np.float64]:
    start = to_datetime64(start_date)
    end = to_datetime64(end_date)
    if np.any(end < start):
        raise ValueError("end_date must be on or after start_date")

    normalized = normalize_day_count(day_count)
    if normalized == ACT_360:
        return ((end - start).astype("timedelta64[D]").astype(np.int64) / 360.0).astype(
            np.float64
        )
    if normalized == ACT_365F:
        return ((end - start).astype("timedelta64[D]").astype(np.int64) / 365.0).astype(
            np.float64
        )

    start_month = start.astype("datetime64[M]")
    end_month = end.astype("datetime64[M]")

    start_year = start.astype("datetime64[Y]").astype(np.int64) + 1970
    end_year = end.astype("datetime64[Y]").astype(np.int64) + 1970
    start_month_number = start_month.astype(np.int64) % 12 + 1
    end_month_number = end_month.astype(np.int64) % 12 + 1

    start_day = (
        (start - start_month.astype("datetime64[D]"))
        .astype("timedelta64[D]")
        .astype(np.int64)
        + 1
    )
    end_day = (
        (end - end_month.astype("datetime64[D]"))
        .astype("timedelta64[D]")
        .astype(np.int64)
        + 1
    )

    start_day = np.minimum(start_day, 30)
    end_day = np.where((end_day == 31) & (start_day == 30), 30, end_day)

    return (
        360 * (end_year - start_year)
        + 30 * (end_month_number - start_month_number)
        + (end_day - start_day)
    ) / 360.0


def days_in_month(date_values: ArrayLike) -> NDArray[np.int64]:
    dates = to_datetime64(date_values)
    month_start = dates.astype("datetime64[M]").astype("datetime64[D]")
    next_month_start = (dates.astype("datetime64[M]") + np.timedelta64(1, "M")).astype(
        "datetime64[D]"
    )
    return (next_month_start - month_start).astype("timedelta64[D]").astype(np.int64)


def is_end_of_month(date_values: ArrayLike) -> NDArray[np.bool_]:
    dates = to_datetime64(date_values)
    month_start = dates.astype("datetime64[M]").astype("datetime64[D]")
    day_of_month = (
        (dates - month_start).astype("timedelta64[D]").astype(np.int64) + 1
    )
    return day_of_month == days_in_month(dates)


def add_months(
    date_values: ArrayLike,
    months: int,
    preserve_eom: bool = False,
) -> NDArray[np.datetime64]:
    dates = to_datetime64(date_values)
    current_month = dates.astype("datetime64[M]")
    current_month_start = current_month.astype("datetime64[D]")
    current_day = (
        (dates - current_month_start).astype("timedelta64[D]").astype(np.int64) + 1
    )

    target_month = current_month + np.int64(months)
    target_month_start = target_month.astype("datetime64[D]")
    target_days_in_month = days_in_month(target_month_start)

    if preserve_eom:
        target_day = np.where(
            is_end_of_month(dates),
            target_days_in_month,
            np.minimum(current_day, target_days_in_month),
        )
    else:
        target_day = np.minimum(current_day, target_days_in_month)

    return target_month_start + (target_day - 1).astype("timedelta64[D]")


def adjust_business_days(
    date_values: ArrayLike,
    convention: str = MODIFIED_FOLLOWING,
) -> NDArray[np.datetime64]:
    dates = to_datetime64(date_values)
    normalized = normalize_business_day_convention(convention)

    if normalized == UNADJUSTED:
        return dates
    if normalized == FOLLOWING:
        return np.busday_offset(dates, 0, roll="forward")
    if normalized == PRECEDING:
        return np.busday_offset(dates, 0, roll="backward")

    following = np.busday_offset(dates, 0, roll="forward")
    moved_month = following.astype("datetime64[M]") != dates.astype("datetime64[M]")
    preceding = np.busday_offset(dates, 0, roll="backward")
    return np.where(moved_month, preceding, following)


def add_business_days(date_values: ArrayLike, business_days: int) -> NDArray[np.datetime64]:
    dates = to_datetime64(date_values)
    return np.busday_offset(dates, business_days, roll="forward")
