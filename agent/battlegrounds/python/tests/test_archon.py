from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from skydive.archon import (
    ADAPTER_BASE,
    ADAPTER_HEADER,
    DEFAULT_ARCHON_URL,
    EPISODE_HEADER,
    RECORD_HEADER,
    RECORD_OFF,
    ArchonClient,
    ArchonError,
    archon_headers,
    sampling_extra_body,
)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, {}),
        ({"base_model": True}, {ADAPTER_HEADER: ADAPTER_BASE}),
        ({"record": False}, {RECORD_HEADER: RECORD_OFF}),
        ({"episode": "ep-1"}, {EPISODE_HEADER: "ep-1"}),
        ({"episode": ""}, {}),
        (
            {"base_model": True, "record": False, "episode": "e"},
            {
                "x-archon-adapter": "base",
                "x-archon-record": "0",
                "x-archon-episode": "e",
            },
        ),
    ],
)
def test_archon_headers_emit_only_requested_overrides(kwargs, expected):
    assert archon_headers(**kwargs) == expected


@pytest.mark.parametrize(
    ("penalty", "expected"),
    [
        (1.0, None),
        (1, None),
        (1.05, {"repetition_penalty": 1.05}),
        (0.9, {"repetition_penalty": 0.9}),
    ],
)
def test_sampling_extra_body_only_when_penalty_differs_from_identity(penalty, expected):
    assert sampling_extra_body(penalty) == expected


@pytest.mark.parametrize(
    ("base_url", "root"),
    [
        ("http://archon.test:8000/v1/", "http://archon.test:8000"),
        ("http://archon.test:8000/v1", "http://archon.test:8000"),
        ("  http://archon.test:8000/ ", "http://archon.test:8000"),
        (DEFAULT_ARCHON_URL, "http://127.0.0.1:8000"),
    ],
)
def test_client_normalizes_root_and_openai_base_url(base_url, root):
    async def scenario():
        client = ArchonClient(base_url)
        try:
            return client.root_url, client.openai_base_url
        finally:
            await client.aclose()

    assert asyncio.run(scenario()) == (root, f"{root}/v1")


@pytest.mark.parametrize("base_url", ["", "   ", "/v1", "/"])
def test_client_rejects_empty_base_url(base_url):
    with pytest.raises(ValueError, match="must not be empty"):
        ArchonClient(base_url)


def _routing_transport(seen: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path == "/health":
            return httpx.Response(200)
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3-vl"}]})
        if path == "/v1/rl/groups":
            body = json.loads(request.content)
            if body["episodes"] and body["episodes"][0]["id"] == "dup":
                return httpx.Response(400, json={"error": "episode dup twice"})
            return httpx.Response(
                200, json={"trajectories": 1, "missing": ["b"], "version": 3}
            )
        if path == "/v1/rl/discard":
            return httpx.Response(200, json={"discarded": 2})
        if path == "/v1/rl/status":
            return httpx.Response(503, text="training is over")
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_client_endpoints_request_shape_and_bearer_auth():
    seen: list[httpx.Request] = []

    async def scenario():
        http = httpx.AsyncClient(transport=_routing_transport(seen))
        client = ArchonClient(
            "http://archon.test:8000/v1/", api_key="sekret", http_client=http
        )
        try:
            assert client.http_client is http
            assert await client.health() is True
            assert await client.models() == [{"id": "qwen3-vl"}]
            result = await client.submit_group(
                [
                    {"id": "a", "reward": 0.5, "group": "bg:early"},
                    {"id": "b", "reward": -1, "group": None, "advantage": 2},
                ],
                task="battlegrounds",
            )
            assert result == {"trajectories": 1, "missing": ["b"], "version": 3}
            assert await client.discard(["a", "b"]) == 2
            assert await client.discard([]) == 0
        finally:
            await client.aclose()
            assert not http.is_closed
            await http.aclose()

    asyncio.run(scenario())
    assert [(r.method, r.url.path) for r in seen] == [
        ("GET", "/health"),
        ("GET", "/v1/models"),
        ("POST", "/v1/rl/groups"),
        ("POST", "/v1/rl/discard"),
    ]
    assert all(r.url.host == "archon.test" for r in seen)
    assert all(r.headers["authorization"] == "Bearer sekret" for r in seen)
    assert json.loads(seen[2].content) == {
        "episodes": [
            {"id": "a", "reward": 0.5, "group": "bg:early"},
            {"id": "b", "reward": -1.0, "advantage": 2.0},
        ],
        "task": "battlegrounds",
    }
    assert json.loads(seen[3].content) == {"ids": ["a", "b"]}


def test_client_submit_group_without_task_omits_task_key():
    seen: list[httpx.Request] = []

    async def scenario():
        async with httpx.AsyncClient(transport=_routing_transport(seen)) as http:
            client = ArchonClient("http://a:1", http_client=http)
            await client.submit_group([{"id": 7, "reward": "0.25"}])

    asyncio.run(scenario())
    assert json.loads(seen[0].content) == {"episodes": [{"id": "7", "reward": 0.25}]}


@pytest.mark.parametrize(
    "episode",
    [
        {"id": "nan", "reward": float("nan")},
        {"id": "inf", "reward": float("inf")},
        {"id": "adv", "reward": 0.0, "advantage": float("-inf")},
    ],
)
def test_client_submit_group_rejects_non_finite_values_before_sending(episode):
    seen: list[httpx.Request] = []

    async def scenario():
        async with httpx.AsyncClient(transport=_routing_transport(seen)) as http:
            client = ArchonClient("http://a:1", http_client=http)
            with pytest.raises(ValueError, match="finite"):
                await client.submit_group([episode])

    asyncio.run(scenario())
    assert seen == []


def test_client_http_errors_raise_archon_error_with_status_and_body():
    seen: list[httpx.Request] = []

    async def scenario():
        async with httpx.AsyncClient(transport=_routing_transport(seen)) as http:
            client = ArchonClient("http://archon.test:8000", http_client=http)
            with pytest.raises(ArchonError) as dup:
                await client.submit_group([{"id": "dup", "reward": 0.0}])
            with pytest.raises(ArchonError) as over:
                await client.status()
            return dup.value, over.value

    dup, over = asyncio.run(scenario())
    assert dup.status_code == 400
    assert dup.method == "POST"
    assert dup.url == "http://archon.test:8000/v1/rl/groups"
    assert "episode dup twice" in dup.body
    assert "HTTP 400" in str(dup)
    assert over.status_code == 503
    assert over.body == "training is over"
    assert isinstance(over, RuntimeError)


def test_archon_error_message_truncates_body():
    err = ArchonError("GET", "http://x/y", 500, "z" * 5000)
    assert err.body == "z" * 5000
    assert str(err) == "archon GET http://x/y -> HTTP 500: " + "z" * 2000


def test_client_without_api_key_sends_no_authorization():
    def handler(request: httpx.Request) -> httpx.Response:
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"version": 0, "steps": 0})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            async with ArchonClient("http://a:1", api_key="", http_client=http) as c:
                return await c.status()

    assert asyncio.run(scenario()) == {"version": 0, "steps": 0}


def test_client_models_tolerates_missing_data_list():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"object": "list"})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await ArchonClient("http://a:1", http_client=http).models()

    assert asyncio.run(scenario()) == []


def test_client_owned_http_client_is_closed_by_aclose():
    async def scenario():
        client = ArchonClient("http://a:1")
        http = client.http_client
        await client.aclose()
        return http.is_closed

    assert asyncio.run(scenario()) is True


def test_submit_group_forwards_episode_metadata():
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200, json={"trajectories": 1, "missing": [], "version": 0}
        )

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = ArchonClient("http://a:1", http_client=http)
            return await client.submit_group(
                [
                    {
                        "id": "r2",
                        "reward": 0.05,
                        "group": "bg:early",
                        "state_changed": False,
                        "action_valid": True,
                        "episode_outcome": "top4:p4",
                        "decision_kind": "gameplay",
                        "info": {"custom": 1.5},
                    }
                ],
                task="battlegrounds",
            )

    asyncio.run(scenario())
    ep = captured[0]["episodes"][0]
    assert ep["state_changed"] is False
    assert ep["action_valid"] is True
    assert ep["episode_outcome"] == "top4:p4"
    assert ep["decision_kind"] == "gameplay"
    assert ep["info"] == {"custom": 1.5}
