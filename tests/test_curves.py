from __future__ import annotations

import numpy as np

from xccy_swap import ACT_365F, BasisCurve, DiscountCurve, year_fraction


def flat_curve(reference_date: np.datetime64, zero_rates_by_path: np.ndarray) -> DiscountCurve:
    node_dates = np.asarray(["2026-07-01", "2027-01-01", "2028-01-01"], dtype="datetime64[D]")
    times = year_fraction(reference_date, node_dates, ACT_365F)
    discount_factors = np.exp(-zero_rates_by_path[:, np.newaxis] * times[np.newaxis, :])
    return DiscountCurve(
        reference_date=reference_date,
        node_dates=node_dates,
        discount_factors=discount_factors,
    )


def basis_curve(reference_date: np.datetime64, spreads_by_path: np.ndarray) -> BasisCurve:
    node_dates = np.asarray(["2026-07-01", "2027-01-01"], dtype="datetime64[D]")
    return BasisCurve(
        reference_date=reference_date,
        node_dates=node_dates,
        spreads=spreads_by_path,
    )


def test_discount_curve_supports_vectorised_path_interpolation() -> None:
    reference_date = np.datetime64("2026-01-01")
    zero_rates = np.asarray([0.04, 0.06], dtype=np.float64)
    curve = flat_curve(reference_date, zero_rates)

    target_date = np.datetime64("2026-10-01")
    expected = np.exp(
        -zero_rates
        * year_fraction(reference_date, target_date, ACT_365F)
    )
    actual = curve.discount_factor(target_date)[0]

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-12)


def test_forward_rate_uses_discount_factor_ratio_for_each_path() -> None:
    reference_date = np.datetime64("2026-01-01")
    zero_rates = np.asarray([0.03, 0.05], dtype=np.float64)
    curve = flat_curve(reference_date, zero_rates)

    start_date = np.asarray(["2026-07-01"], dtype="datetime64[D]")
    end_date = np.asarray(["2027-01-01"], dtype="datetime64[D]")
    accrual = year_fraction(start_date, end_date, "ACT/360")
    expected = (
        curve.discount_factor(start_date)[0, :, 0]
        / curve.discount_factor(end_date)[0, :, 0]
        - 1.0
    ) / accrual[0]

    np.testing.assert_allclose(
        curve.forward_rate(start_date, end_date, "ACT/360")[0, :, 0],
        expected,
        rtol=0.0,
        atol=1.0e-12,
    )


def test_basis_curve_supports_vectorised_linear_interpolation() -> None:
    reference_date = np.datetime64("2026-01-01")
    curve = basis_curve(
        reference_date,
        np.asarray(
            [
                [0.0010, 0.0030],
                [0.0020, 0.0060],
            ],
            dtype=np.float64,
        ),
    )

    target_date = np.datetime64("2026-10-01")
    left_date = np.datetime64("2026-07-01")
    right_date = np.datetime64("2027-01-01")
    left_time = year_fraction(reference_date, left_date, ACT_365F)
    right_time = year_fraction(reference_date, right_date, ACT_365F)
    target_time = year_fraction(reference_date, target_date, ACT_365F)
    weight = (target_time - left_time) / (right_time - left_time)
    expected = np.asarray([0.0010, 0.0020]) + weight * np.asarray([0.0020, 0.0040])

    np.testing.assert_allclose(
        curve.spread(target_date)[0],
        expected,
        rtol=0.0,
        atol=1.0e-12,
    )
