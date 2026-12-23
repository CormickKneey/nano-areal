"""Episode-runner interface shared by skydive agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class AgentBase(ABC):
    """An episode runner: `run()` plays one episode against an OpenAI-style endpoint.

    extra_kwargs: base_url (str, the /v1 endpoint), api_key (str), http_client
    (httpx.AsyncClient, optional).
    Returns float (reward of the last call) or dict[str, float]
    ({response_id: reward}, one per LLM call).
    """

    @abstractmethod
    async def run(self, data: Any, **extra_kwargs) -> float | dict[str, float]: ...
