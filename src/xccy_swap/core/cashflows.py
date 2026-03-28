from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .conventions import to_datetime64
from ..market_data.curves import DiscountCurve


def _normalize_amount_cube(amounts: ArrayLike, cashflow_count: int) -> NDArray[np.float64]:
    cube = np.asarray(amounts, dtype=np.float64)
    if cube.ndim == 1:
        cube = cube[np.newaxis, np.newaxis, :]
    elif cube.ndim == 2:
        cube = cube[np.newaxis, :, :]
    elif cube.ndim != 3:
        raise ValueError("Cashflow amounts must have shape (payment,), (path, payment), or (scenario, path, payment)")

    if cube.shape[-1] != cashflow_count:
        raise ValueError("Last axis of amounts must match payment_dates length")
    return cube


@dataclass(frozen=True)
class CashflowBlock:
    currency: str
    payment_dates: NDArray[np.datetime64]
    amounts: NDArray[np.float64]

    def __post_init__(self) -> None:
        payment_dates = to_datetime64(self.payment_dates).reshape(-1)
        amounts = _normalize_amount_cube(self.amounts, payment_dates.shape[0])
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "payment_dates", payment_dates)
        object.__setattr__(self, "amounts", amounts)

    def present_value(self, discount_curve: DiscountCurve) -> NDArray[np.float64]:
        discount_factors = discount_curve.discount_factor(self.payment_dates)
        alive_mask = (
            self.payment_dates >= discount_curve.reference_date
        ).astype(np.float64).reshape((1, 1, -1))
        return np.sum(self.amounts * discount_factors * alive_mask, axis=-1)


def concatenate_cashflows(*blocks: CashflowBlock) -> CashflowBlock:
    if not blocks:
        raise ValueError("At least one CashflowBlock is required")

    currency = blocks[0].currency
    if any(block.currency != currency for block in blocks):
        raise ValueError("All cashflow blocks must share the same currency")

    scenario_path_shapes = {block.amounts.shape[:2] for block in blocks}
    if len(scenario_path_shapes) != 1:
        raise ValueError("All cashflow blocks must share the same scenario/path shape")

    payment_dates = np.concatenate([block.payment_dates for block in blocks])
    amounts = np.concatenate([block.amounts for block in blocks], axis=-1)
    sort_index = np.argsort(payment_dates)
    return CashflowBlock(
        currency=currency,
        payment_dates=payment_dates[sort_index],
        amounts=amounts[..., sort_index],
    )
