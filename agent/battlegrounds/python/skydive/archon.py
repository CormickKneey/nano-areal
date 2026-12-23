"""Client side of the archon runtime: request tags and the online-RL API.

archon serves OpenAI `/v1/chat/completions` and, with `archon serve --train`,
records every policy request so the agent can reward it afterwards:

* `x-archon-adapter: base|policy` — `base` generates with the base weights
  (LoRA off) for that request; never recorded.
* `x-archon-record: 0|1` — `0` = never train on this request.
* `x-archon-episode: <id>` — optional multi-turn episode tag. Untagged requests
  are recorded individually under their response id (`chatcmpl-...`).

Requests sampled at a temperature other than the server's
`--train-temperature` are not recorded, and `repetition_penalty` /
`presence_penalty` / `frequency_penalty` are rejected (HTTP 400) because they
would distort the behavior logprobs.

RL API (same server and auth): `POST /v1/rl/groups`, `POST /v1/rl/discard`,
`GET /v1/rl/status`; see :class:`ArchonClient`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import httpx

ADAPTER_HEADER = "x-archon-adapter"
RECORD_HEADER = "x-archon-record"
EPISODE_HEADER = "x-archon-episode"

ADAPTER_BASE = "base"
ADAPTER_POLICY = "policy"
RECORD_OFF = "0"

DEFAULT_ARCHON_URL = "http://127.0.0.1:8000"


def archon_headers(
    *,
    base_model: bool = False,
    record: bool = True,
    episode: str | None = None,
) -> dict[str, str]:
    """Request tags for one chat completion (empty = recorded policy request)."""
    headers: dict[str, str] = {}
    if base_model:
        headers[ADAPTER_HEADER] = ADAPTER_BASE
    if not record:
        headers[RECORD_HEADER] = RECORD_OFF
    if episode:
        headers[EPISODE_HEADER] = episode
    return headers


def sampling_extra_body(repetition_penalty: float = 1.0) -> dict[str, Any] | None:
    """`extra_body` for a chat completion: archon rejects `repetition_penalty != 1`."""
    if float(repetition_penalty) == 1.0:
        return None
    return {"repetition_penalty": float(repetition_penalty)}


class ArchonError(RuntimeError):
    """An archon API call answered with a non-2xx status."""

    def __init__(self, method: str, url: str, status_code: int, body: str):
        self.method = method
        self.url = url
        self.status_code = status_code
        self.body = body
        super().__init__(f"archon {method} {url} -> HTTP {status_code}: {body[:2000]}")


def _episode_payload(item: Mapping[str, Any]) -> dict[str, Any]:
    episode_id = str(item["id"])
    reward = float(item["reward"])
    if not math.isfinite(reward):
        raise ValueError(f"episode {episode_id}: reward must be finite, got {reward}")
    payload: dict[str, Any] = {"id": episode_id, "reward": reward}
    group = item.get("group")
    if group is not None:
        payload["group"] = str(group)
    advantage = item.get("advantage")
    if advantage is not None:
        advantage = float(advantage)
        if not math.isfinite(advantage):
            raise ValueError(f"episode {episode_id}: advantage must be finite")
        payload["advantage"] = advantage
    return payload


class ArchonClient:
    """Async client for archon's health, model and `/v1/rl/*` endpoints.

    `base_url` is the server root (`http://127.0.0.1:8000`; a trailing `/v1`
    is tolerated). `timeout` applies to every call except `submit_group`,
    which blocks while the trainer's queue is full (backpressure) and so uses
    `submit_timeout` (default: no timeout).
    """

    def __init__(
        self,
        base_url: str = DEFAULT_ARCHON_URL,
        api_key: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout: float | None = 30.0,
        submit_timeout: float | None = None,
    ):
        root = str(base_url).strip().rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
        if not root:
            raise ValueError("archon base_url must not be empty")
        self.root_url = root
        self.api_key = api_key or None
        self.timeout = timeout
        self.submit_timeout = submit_timeout
        self._owns_client = http_client is None
        self._http = http_client or httpx.AsyncClient(trust_env=False, timeout=timeout)

    @property
    def openai_base_url(self) -> str:
        """The OpenAI-compatible endpoint (`{root}/v1`)."""
        return f"{self.root_url}/v1"

    @property
    def http_client(self) -> httpx.AsyncClient:
        return self._http

    def _headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        timeout: float | None | object = ...,
    ) -> httpx.Response:
        url = f"{self.root_url}{path}"
        effective_timeout = self.timeout if timeout is ... else timeout
        response = await self._http.request(
            method,
            url,
            json=json,
            headers=self._headers(),
            timeout=effective_timeout,  # type: ignore[arg-type]
        )
        if response.status_code >= 400:
            raise ArchonError(method, url, response.status_code, response.text)
        return response

    async def health(self) -> bool:
        """`GET /health` (raises :class:`ArchonError` unless 2xx)."""
        await self._request("GET", "/health")
        return True

    async def models(self) -> list[dict[str, Any]]:
        """`GET /v1/models` -> the served model entries."""
        response = await self._request("GET", "/v1/models")
        data = response.json().get("data")
        return list(data) if isinstance(data, list) else []

    async def submit_group(
        self,
        episodes: Iterable[Mapping[str, Any]],
        task: str | None = None,
    ) -> dict[str, Any]:
        """`POST /v1/rl/groups`: close `episodes` and queue them as one group.

        Each episode is `{"id", "reward", "group"?, "advantage"?}`. Answers
        `{"trajectories": int, "missing": [ids], "version": int}`; `missing`
        lists ids archon did not record (base weights, opted out, another
        temperature, unknown or evicted). Blocks while the queue is full.
        """
        body: dict[str, Any] = {"episodes": [_episode_payload(e) for e in episodes]}
        if task is not None:
            body["task"] = task
        response = await self._request(
            "POST", "/v1/rl/groups", json=body, timeout=self.submit_timeout
        )
        return response.json()

    async def discard(self, ids: Iterable[str]) -> int:
        """`POST /v1/rl/discard`: drop recorded-but-unwanted episodes."""
        id_list = [str(i) for i in ids]
        if not id_list:
            return 0
        response = await self._request(
            "POST", "/v1/rl/discard", json={"ids": id_list}
        )
        return int(response.json().get("discarded", 0))

    async def status(self) -> dict[str, Any]:
        """`GET /v1/rl/status`: version, steps, last_step, queue + recorder stats."""
        response = await self._request("GET", "/v1/rl/status")
        return response.json()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    async def __aenter__(self) -> ArchonClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()
