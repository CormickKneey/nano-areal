from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class AgentBase(ABC):
    @abstractmethod
    async def run(self, data: Any, **extra_kwargs) -> float | dict[str, float]: ...
