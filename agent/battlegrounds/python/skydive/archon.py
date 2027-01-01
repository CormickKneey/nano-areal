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
    headers: dict[str, str] = {}
    if base_model:
        headers[ADAPTER_HEADER] = ADAPTER_BASE
    if not record:
        headers[RECORD_HEADER] = RECORD_OFF
    if episode:
        headers[EPISODE_HEADER] = episode
    return headers


def sampling_extra_body(repetition_penalty: float = 1.0) -> dict[str, Any] | None:
    if float(repetition_penalty) == 1.0:
        return None
    return {"repetition_penalty": float(repetition_penalty)}


class ArchonError(RuntimeError):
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
    info = item.get("info")
    if isinstance(info, Mapping) and info:
        clean_info: dict[str, float] = {}
        for k, v in info.items():
            fv = float(v)
            if math.isfinite(fv):
                clean_info[str(k)] = fv
        if clean_info:
            payload["info"] = clean_info
    for bool_key in ("state_changed", "action_valid"):
        if item.get(bool_key) is not None:
            payload[bool_key] = bool(item[bool_key])
    for str_key in ("episode_outcome", "decision_kind"):
        if item.get(str_key) is not None:
            payload[str_key] = str(item[str_key])
    return payload


class ArchonClient:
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
        await self._request("GET", "/health")
        return True

    async def models(self) -> list[dict[str, Any]]:
        response = await self._request("GET", "/v1/models")
        data = response.json().get("data")
        return list(data) if isinstance(data, list) else []

    async def submit_group(
        self,
        episodes: Iterable[Mapping[str, Any]],
        task: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"episodes": [_episode_payload(e) for e in episodes]}
        if task is not None:
            body["task"] = task
        response = await self._request(
            "POST", "/v1/rl/groups", json=body, timeout=self.submit_timeout
        )
        return response.json()

    async def discard(self, ids: Iterable[str]) -> int:
        id_list = [str(i) for i in ids]
        if not id_list:
            return 0
        response = await self._request("POST", "/v1/rl/discard", json={"ids": id_list})
        return int(response.json().get("discarded", 0))

    async def status(self) -> dict[str, Any]:
        response = await self._request("GET", "/v1/rl/status")
        return response.json()

    async def jepa_status(self) -> dict[str, Any]:
        response = await self._request("GET", "/v1/jepa/status")
        return response.json()

    async def jepa_encode(
        self,
        *,
        hud_features: list[float],
        image_base64: str | None = None,
        vision_features: list[float] | None = None,
        return_vision_features: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "hud_features": hud_features,
            "return_vision_features": bool(return_vision_features),
        }
        if image_base64 is not None:
            body["image_base64"] = image_base64
        if vision_features is not None:
            body["vision_features"] = vision_features
        response = await self._request("POST", "/v1/jepa/encode", json=body)
        return response.json()

    async def jepa_value(
        self,
        *,
        latent: list[float] | None = None,
        hud_features: list[float] | None = None,
        image_base64: str | None = None,
        vision_features: list[float] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if latent is not None:
            body["latent"] = latent
        if hud_features is not None:
            body["hud_features"] = hud_features
        if image_base64 is not None:
            body["image_base64"] = image_base64
        if vision_features is not None:
            body["vision_features"] = vision_features
        response = await self._request("POST", "/v1/jepa/value", json=body)
        return response.json()

    async def jepa_score(
        self,
        *,
        candidates: list[dict[str, Any]],
        latent: list[float] | None = None,
        hud_features: list[float] | None = None,
        image_base64: str | None = None,
        vision_features: list[float] | None = None,
        goal_embed: list[float] | None = None,
        causal_weight: float | None = None,
        value_weight: float | None = None,
        policy_weight: float | None = None,
        entropy_threshold: float | None = None,
        causal_prob_floor: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"candidates": candidates}
        if latent is not None:
            body["latent"] = latent
        if hud_features is not None:
            body["hud_features"] = hud_features
        if image_base64 is not None:
            body["image_base64"] = image_base64
        if vision_features is not None:
            body["vision_features"] = vision_features
        if goal_embed is not None:
            body["goal_embed"] = goal_embed
        if causal_weight is not None:
            body["causal_weight"] = float(causal_weight)
        if value_weight is not None:
            body["value_weight"] = float(value_weight)
        if policy_weight is not None:
            body["policy_weight"] = float(policy_weight)
        if entropy_threshold is not None:
            body["entropy_threshold"] = float(entropy_threshold)
        if causal_prob_floor is not None:
            body["causal_prob_floor"] = float(causal_prob_floor)
        response = await self._request("POST", "/v1/jepa/score", json=body)
        return response.json()

    async def jepa_train_step(
        self, transitions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        response = await self._request(
            "POST", "/v1/jepa/train_step", json={"transitions": transitions}
        )
        return response.json()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._http.aclose()

    async def __aenter__(self) -> ArchonClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()
