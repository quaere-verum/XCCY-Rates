from __future__ import annotations

from abc import ABC
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .products import FloatingLeg


class Instrument(ABC):
    @property
    def currencies(self) -> tuple[str, ...]:
        raise NotImplementedError

    def floating_legs(self) -> tuple["FloatingLeg", ...]:
        return ()
