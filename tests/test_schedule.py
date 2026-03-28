from __future__ import annotations

import numpy as np

from xccy_swap import MODIFIED_FOLLOWING, generate_schedule


def test_generate_schedule_uses_numpy_datetime64_arrays() -> None:
    schedule = generate_schedule(
        start_date=np.datetime64("2024-08-31"),
        end_date=np.datetime64("2025-08-31"),
        frequency="3M",
        business_day_convention=MODIFIED_FOLLOWING,
    )

    np.testing.assert_array_equal(
        schedule.accrual_start,
        np.asarray(["2024-08-30", "2024-11-29", "2025-02-28", "2025-05-30"], dtype="datetime64[D]"),
    )
    np.testing.assert_array_equal(
        schedule.accrual_end,
        np.asarray(["2024-11-29", "2025-02-28", "2025-05-30", "2025-08-29"], dtype="datetime64[D]"),
    )
    assert schedule.accrual_start.dtype == np.dtype("datetime64[D]")
    assert schedule.period_count == 4


def test_schedule_accrual_factors_are_vectorised() -> None:
    schedule = generate_schedule(
        start_date=np.datetime64("2026-01-15"),
        end_date=np.datetime64("2027-01-15"),
        frequency="6M",
    )

    np.testing.assert_allclose(
        schedule.accrual_factor,
        np.asarray([181.0 / 360.0, 184.0 / 360.0]),
        rtol=0.0,
        atol=1.0e-12,
    )
