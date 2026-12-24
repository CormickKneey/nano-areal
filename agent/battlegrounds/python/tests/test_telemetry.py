from __future__ import annotations

import asyncio
import json
import os
from urllib.parse import parse_qs

import httpx
import pytest
from conftest import SUPABASE_URL, SupabaseFake, make_client

from skydive.telemetry import (
    TABLE_COLUMNS,
    VALID_AGENT_PHASES,
    VALID_TRAINING_ALGORITHMS,
    SupabaseTelemetryClient,
    normalize_agent_phase,
    normalize_telemetry_algorithm,
    read_live_stream_url,
    validate_live_stream_url,
)


def run(coro):
    return asyncio.run(coro)


STATUS_KW = dict(
    policy_version="v0",
    training_step=0,
    uptime_seconds=1.0,
    executor_mode="dry-run",
)

TRAIN_KW = dict(
    policy_version="v1",
    parent_version="v0",
    matches_included=2,
    turns_included=6,
    policy_loss=0.1,
    kl_divergence=0.002,
    avg_reward=0.25,
    avg_advantage=0.0,
    avg_placement=3.5,
    duration_seconds=1.0,
    peak_memory_gb=1.1,
)

TURN_KW = dict(
    turn=1,
    phase="recruiting",
    board_snapshot={"gold": 3},
    legal_actions=[{"id": 0}],
    think_text="t",
    chosen_action_id=0,
    chosen_action_label="END_TURN",
)


@pytest.mark.parametrize("phase", sorted(VALID_AGENT_PHASES))
def test_every_valid_phase_satisfies_sqlite_check_constraint(tmp_path, phase):
    client = make_client(tmp_path, SupabaseFake())
    row = run(client.upsert_agent_status(phase=phase, is_live=True, **STATUS_KW))
    assert row["phase"] == phase
    assert client.read_table("bg_agent_status")[0]["phase"] == phase


@pytest.mark.parametrize("algorithm", sorted(VALID_TRAINING_ALGORITHMS))
def test_every_valid_algorithm_satisfies_sqlite_check_constraint(tmp_path, algorithm):
    client = make_client(tmp_path, SupabaseFake())
    run(client.insert_training_step(step=1, algorithm=algorithm, **TRAIN_KW))
    assert client.read_table("bg_training_steps")[0]["algorithm"] == algorithm


@pytest.mark.parametrize(
    ("raw", "is_live", "expected"),
    [
        ("offline", False, "offline"),
        ("matching", True, "matching"),
        ("recruiting", True, "recruiting"),
        ("combat", True, "combat"),
        ("training", True, "training"),
        ("  Combat ", True, "combat"),
        ("stopped", False, "offline"),
        ("stopped", True, "offline"),
        ("stop", True, "offline"),
        ("shutdown", True, "offline"),
        ("idle", True, "offline"),
        ("starting_inference", True, "matching"),
        ("starting", False, "matching"),
        ("lobby", True, "matching"),
        ("game_over", True, "matching"),
        ("hero_select", True, "matching"),
        ("unexpected_phase", False, "offline"),
        ("unexpected_phase", True, "matching"),
        ("", False, "offline"),
    ],
)
def test_normalize_agent_phase_maps_into_check_constraint(raw, is_live, expected):
    assert normalize_agent_phase(raw, is_live=is_live) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("grpo", "grpo"),
        ("dr_grpo", "dr_grpo"),
        ("drgrpo", "dr_grpo"),
        ("DR-GRPO", "dr_grpo"),
        (" cispo ", "cispo"),
        ("gspo", "gspo"),
    ],
)
def test_normalize_telemetry_algorithm_aliases(raw, expected):
    assert normalize_telemetry_algorithm(raw) == expected


@pytest.mark.parametrize("raw", ["ppo", "", "grpo2"])
def test_normalize_telemetry_algorithm_rejects_unknown(raw):
    with pytest.raises(ValueError, match="Unsupported telemetry algorithm"):
        normalize_telemetry_algorithm(raw)


@pytest.mark.parametrize(
    "url",
    [
        "https://abc-123.trycloudflare.com/stream.mjpg",
        "https://live.cormick.tech/stream.mjpg",
        "https://cormick.tech/bg",
        "https://LIVE.Cormick.tech/bg",
        "https://stream.example.org/bg/stream.mjpg",
        "https://stream.example.org/bg/frame.jpg",
        "https://8.8.8.8/stream.mjpg",
    ],
)
def test_validate_live_stream_url_accepts_https_tunnels_and_stream_paths(url):
    assert validate_live_stream_url(url) == url
    assert validate_live_stream_url(f"  {url}\n") == url


@pytest.mark.parametrize(
    "url",
    [
        None,
        42,
        "",
        "   ",
        "http://abc-123.trycloudflare.com/stream.mjpg",
        "https://127.0.0.1:8788/stream.mjpg",
        "https://192.168.64.2:8765/frame.jpg",
        "https://10.0.0.1/stream.mjpg",
        "https://evil.example.org/login",
        "https://trycloudflare.com/x",
        "https://localhost/stream.mjpg",
        "https://a..b.org/stream.mjpg",
        "https://under_score.org/stream.mjpg",
        "javascript:alert(1)",
        "https://user:pass@abc.trycloudflare.com/stream.mjpg",
        "https://abc.trycloudflare.com/a b",
        "https://abc.trycloudflare.com/\x07",
        "https://[::1/stream.mjpg",
    ],
)
def test_validate_live_stream_url_rejects_unsafe_urls(url):
    assert validate_live_stream_url(url) is None


def test_read_live_stream_url_prefers_valid_file_over_static(tmp_path):
    static = "https://live.cormick.tech/stream.mjpg"
    url_file = tmp_path / "live-stream-url.txt"
    assert read_live_stream_url(None, None) is None
    assert read_live_stream_url("  ", static) == static
    assert read_live_stream_url(url_file, None) is None
    assert read_live_stream_url(url_file, static) == static
    assert read_live_stream_url(url_file, "http://bad.example.org") is None

    url_file.write_text("https://first.trycloudflare.com/stream.mjpg\n")
    assert read_live_stream_url(url_file, static) == (
        "https://first.trycloudflare.com/stream.mjpg"
    )
    url_file.write_text("https://evil.example.org/login\n")
    assert read_live_stream_url(url_file, static) == static
    assert read_live_stream_url(str(url_file), None) is None
    url_file.unlink()
    assert read_live_stream_url(url_file, None) is None


def test_read_live_stream_url_rereads_only_when_file_signature_changes(tmp_path):
    url_file = tmp_path / "url.txt"
    first = "https://aaaa-tunnel.trycloudflare.com/stream.mjpg"
    second = "https://bbbb-tunnel.trycloudflare.com/stream.mjpg"
    url_file.write_text(first)
    assert read_live_stream_url(url_file) == first
    st = os.stat(url_file)
    url_file.write_text(second)
    os.utime(url_file, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert read_live_stream_url(url_file) == first
    os.utime(url_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert read_live_stream_url(url_file) == second
    url_file.write_text("https://cccc.trycloudflare.com/frame.jpg")
    assert read_live_stream_url(url_file) == "https://cccc.trycloudflare.com/frame.jpg"


def test_client_without_supabase_env_is_local_only(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)

    async def go():
        client = SupabaseTelemetryClient(tmp_path / "nested" / "offline.sqlite3")
        row = await client.upsert_agent_status(
            phase="lobby", is_live=False, **STATUS_KW
        )
        fetched = await client.fetch_latest_mmr()
        await client.aclose()
        return client, row, fetched

    client, row, fetched = run(go())
    assert client.remote_enabled is False
    assert client.remote_errors == []
    assert fetched is None
    assert row["phase"] == "matching"
    rows = client.read_table("bg_agent_status")
    assert len(rows) == 1 and rows[0]["phase"] in VALID_AGENT_PHASES


def test_client_reads_supabase_credentials_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", SUPABASE_URL + "/")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "env-key")
    fake = SupabaseFake()
    client = SupabaseTelemetryClient(tmp_path / "t.sqlite3", http_client=fake.http)
    assert client.remote_enabled is True
    assert client.supabase_url == SUPABASE_URL
    run(client.upsert_agent_status(phase="combat", is_live=True, **STATUS_KW))
    assert fake.requests[0]["headers"]["apikey"] == "env-key"
    run(client.aclose())
    assert fake.http.is_closed is False
    run(fake.http.aclose())
    partial = SupabaseTelemetryClient(tmp_path / "p.sqlite3", service_role_key="")
    assert partial.remote_enabled is False
    run(partial.aclose())


def test_read_table_columns_match_supabase_schema(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)

    async def go():
        await client.upsert_agent_status(phase="combat", is_live=True, **STATUS_KW)
        await client.upsert_match(match_id="m", started_at="2026-01-01T00:00:00")
        await client.insert_turn(match_id="m", step_idx=0, **TURN_KW)
        await client.insert_training_step(step=1, algorithm="grpo", **TRAIN_KW)
        await client.upsert_playbook_rule(
            {"id": "r", "rule_text": "x", "status": "active"}
        )

    run(go())
    for table, columns in TABLE_COLUMNS.items():
        rows = client.read_table(table)
        assert len(rows) == 1
        assert tuple(rows[0]) == columns
    with pytest.raises(ValueError, match="Unknown table"):
        client.read_table("users; DROP TABLE bg_turns")


@pytest.mark.parametrize(
    ("method_name", "kwargs", "table", "http_method", "prefer"),
    [
        (
            "upsert_agent_status",
            dict(phase="combat", is_live=True, **STATUS_KW),
            "bg_agent_status",
            "POST",
            "resolution=merge-duplicates,return=minimal",
        ),
        (
            "upsert_match",
            dict(match_id="m1", started_at="s"),
            "bg_matches",
            "POST",
            "resolution=ignore-duplicates,return=minimal",
        ),
        (
            "upsert_match",
            dict(match_id="m1", started_at="s", placement=3),
            "bg_matches",
            "POST",
            "resolution=merge-duplicates,return=minimal",
        ),
        (
            "insert_turn",
            dict(match_id="m1", step_idx=0, **TURN_KW),
            "bg_turns",
            "POST",
            "return=minimal",
        ),
        (
            "insert_training_step",
            dict(step=1, algorithm="grpo", **TRAIN_KW),
            "bg_training_steps",
            "POST",
            "resolution=merge-duplicates,return=minimal",
        ),
        (
            "upsert_playbook_rule",
            dict(rule_row={"id": "r1", "rule_text": "t", "status": "active"}),
            "bg_playbook_rules",
            "POST",
            "resolution=merge-duplicates,return=minimal",
        ),
    ],
)
def test_remote_writes_use_postgrest_endpoint_auth_and_prefer(
    tmp_path, method_name, kwargs, table, http_method, prefer
):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)
    payload = run(getattr(client, method_name)(**kwargs))
    assert len(fake.requests) == 1
    req = fake.requests[0]
    assert req["path"] == f"/rest/v1/{table}"
    assert req["method"] == http_method
    assert req["headers"]["apikey"] == "test-key"
    assert req["headers"]["authorization"] == "Bearer test-key"
    assert req["headers"]["content-type"] == "application/json"
    assert req["headers"]["prefer"] == prefer
    assert req["body"] == payload
    assert client.remote_errors == []


def test_agent_status_phase_is_constrained_locally_and_remotely(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)
    cases = [
        ("stopped", True, "offline"),
        ("lobby", True, "matching"),
        ("unexpected_phase", False, "offline"),
        ("recruiting", True, "recruiting"),
    ]
    for raw, is_live, expected in cases:
        row = run(client.upsert_agent_status(phase=raw, is_live=is_live, **STATUS_KW))
        assert row["phase"] == expected
    assert [b["phase"] for b in fake.bodies("bg_agent_status")] == [c[2] for c in cases]
    rows = client.read_table("bg_agent_status")
    assert len(rows) == 1 and rows[0]["phase"] == "recruiting"


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            dict(
                stream_youtube_id="",
                mmr=None,
                avg_placement_20=3.4567,
                top4_rate_20=0.666666,
                uptime_seconds=123.6,
                current_board=None,
            ),
            dict(
                stream_youtube_id=None,
                mmr=0,
                avg_placement_20=3.46,
                top4_rate_20=0.6667,
                uptime_seconds=124,
                current_board={},
            ),
        ),
        (
            dict(
                stream_youtube_id="   ",
                mmr=6420,
                uptime_seconds=-5.4,
                current_board={"turn": 4},
            ),
            dict(
                stream_youtube_id=None,
                mmr=6420,
                uptime_seconds=0,
                current_board={"turn": 4},
            ),
        ),
        (
            dict(stream_youtube_id=" dQw4w9WgXcQ ", mmr=-3, uptime_seconds=42.2),
            dict(stream_youtube_id="dQw4w9WgXcQ", mmr=0, uptime_seconds=42),
        ),
    ],
)
def test_agent_status_coerces_postgres_types(tmp_path, overrides, expected):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)
    kwargs = {**STATUS_KW, **overrides}
    row = run(client.upsert_agent_status(phase="combat", is_live=True, **kwargs))
    for key, value in expected.items():
        assert row[key] == value
    for key in ("uptime_seconds", "mmr", "training_step", "total_matches"):
        assert type(row[key]) is int
    assert row["id"] == "primary" and row["is_live"] is True
    assert fake.bodies("bg_agent_status") == [row]
    local = client.read_table("bg_agent_status")[0]
    assert type(local["uptime_seconds"]) is int and type(local["mmr"]) is int
    assert json.loads(local["current_board"]) == expected.get("current_board", {})


def test_agent_status_derives_recent_match_stats(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)

    async def go():
        empty = await client.upsert_agent_status(
            phase="matching", is_live=True, **STATUS_KW
        )
        for i, placement in enumerate([4, 1, 5, 8]):
            await client.upsert_match(
                match_id=f"m{i}",
                started_at=f"2026-01-0{i + 1}T00:00:00",
                ended_at=f"2026-01-0{i + 1}T00:30:00",
                placement=placement,
            )
        await client.upsert_match(match_id="live", started_at="2026-01-09T00:00:00")
        filled = await client.upsert_agent_status(
            phase="matching", is_live=True, **STATUS_KW
        )
        explicit = await client.upsert_agent_status(
            phase="matching",
            is_live=True,
            total_matches=99,
            avg_placement_20=1.0,
            top4_rate_20=1.0,
            **STATUS_KW,
        )
        return empty, filled, explicit

    empty, filled, explicit = run(go())
    assert (
        empty["total_matches"],
        empty["avg_placement_20"],
        empty["top4_rate_20"],
    ) == (0, None, None)
    assert filled["total_matches"] == 4
    assert filled["avg_placement_20"] == 4.5
    assert filled["top4_rate_20"] == 0.5
    assert client.recent_match_stats(2) == {
        "total_matches": 4,
        "avg_placement_20": 6.5,
        "top4_rate_20": 0.0,
    }
    assert (
        explicit["total_matches"],
        explicit["avg_placement_20"],
        explicit["top4_rate_20"],
    ) == (99, 1.0, 1.0)


def test_agent_status_mmr_none_keeps_last_known_mmr(tmp_path):
    def responder(request):
        if request.method == "GET" and request.url.path.endswith("/bg_agent_status"):
            return httpx.Response(200, json=[{"mmr": 715}])
        return httpx.Response(201)

    fake = SupabaseFake(responder)
    client = make_client(tmp_path, fake)

    async def go():
        assert client.latest_mmr() is None
        assert await client.fetch_latest_mmr() == 715
        s0 = await client.upsert_agent_status(
            phase="matching", is_live=True, mmr=None, **STATUS_KW
        )
        s1 = await client.upsert_agent_status(
            phase="matching", is_live=True, mmr=572, **STATUS_KW
        )
        s2 = await client.upsert_agent_status(
            phase="recruiting", is_live=True, mmr=None, **STATUS_KW
        )
        return s0, s1, s2, await client.fetch_latest_mmr()

    s0, s1, s2, fetched = run(go())
    assert (s0["mmr"], s1["mmr"], s2["mmr"]) == (0, 572, 572)
    assert client.latest_mmr() == 572 and fetched == 572
    assert client.read_table("bg_agent_status")[0]["mmr"] == 572
    assert [r["method"] for r in fake.requests].count("GET") == 1


def test_latest_mmr_falls_back_to_most_recent_match(tmp_path):
    client = make_client(tmp_path, SupabaseFake())

    async def go():
        await client.upsert_match(
            match_id="old",
            started_at="2026-01-01T00:00:00",
            ended_at="2026-01-01T00:30:00",
            placement=4,
            mmr_before=500,
            mmr_after=520,
        )
        await client.upsert_match(
            match_id="new", started_at="2026-01-02T00:00:00", mmr_before=530
        )
        await client.upsert_agent_status(
            phase="matching", is_live=True, mmr=0, **STATUS_KW
        )

    run(go())
    assert client.latest_mmr() == 530


@pytest.mark.parametrize(
    ("responses", "expected", "queried"),
    [
        ({"bg_agent_status": [{"mmr": 715}]}, 715, 1),
        (
            {
                "bg_agent_status": [{"mmr": 0}],
                "mmr_after": [{"mmr_after": 640}],
            },
            640,
            2,
        ),
        (
            {
                "bg_agent_status": [],
                "mmr_after": 500,
                "mmr_before": [{"mmr_before": 600}],
            },
            600,
            3,
        ),
        (
            {
                "bg_agent_status": [{"mmr": True}],
                "mmr_after": [{"mmr_after": None}],
                "mmr_before": "not-json-list",
            },
            None,
            3,
        ),
    ],
)
def test_fetch_latest_mmr_queries_remote_in_priority_order(
    tmp_path, responses, expected, queried
):
    def responder(request):
        query = request.url.query.decode()
        key = (
            "bg_agent_status"
            if request.url.path.endswith("/bg_agent_status")
            else ("mmr_after" if "select=mmr_after" in query else "mmr_before")
        )
        value = responses.get(key, [])
        if isinstance(value, int) and not isinstance(value, bool):
            return httpx.Response(value)
        if isinstance(value, str):
            return httpx.Response(200, text=value)
        return httpx.Response(200, json=value)

    fake = SupabaseFake(responder)
    client = make_client(tmp_path, fake)
    assert run(client.fetch_latest_mmr()) == expected
    assert len(fake.requests) == queried
    first = fake.requests[0]
    assert first["method"] == "GET"
    assert parse_qs(first["query"]) == {
        "id": ["eq.primary"],
        "select": ["mmr"],
        "limit": ["1"],
    }
    assert first["headers"]["authorization"] == "Bearer test-key"


@pytest.mark.parametrize(
    ("hero_name", "total_reward", "expected_hero", "expected_reward"),
    [
        (None, 0.123456, "Unknown Hero", 0.1235),
        ("   ", -0.987654, "Unknown Hero", -0.9877),
        ("  The Lich King  ", 0.5, "The Lich King", 0.5),
    ],
)
def test_upsert_match_normalizes_hero_and_reward(
    tmp_path, hero_name, total_reward, expected_hero, expected_reward
):
    client = make_client(tmp_path, SupabaseFake())
    row = run(
        client.upsert_match(
            match_id="m",
            started_at="2026-12-18T00:00:00+00:00",
            hero_name=hero_name,
            total_reward=total_reward,
        )
    )
    assert row["hero_name"] == expected_hero
    assert row["total_reward"] == expected_reward
    assert tuple(row) == TABLE_COLUMNS["bg_matches"]


def test_upsert_match_final_row_merges_with_existing(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)

    async def go():
        await client.upsert_match(
            match_id="m",
            started_at="2026-01-01T00:00:00",
            hero_name="Patchwerk",
            hero_card_id="HERO_1",
            mmr_before=500,
        )
        final = await client.upsert_match(
            match_id="m",
            started_at="2026-01-01T09:99:99",
            ended_at="2026-01-01T00:30:00",
            placement=2,
            mmr_after=560,
            turns_played=12,
            total_reward=0.6,
            archetype_tag="beasts",
            is_milestone=True,
        )
        late = await client.upsert_match(
            match_id="m",
            started_at="2026-01-01T00:00:00",
            ended_at="2026-01-01T00:31:00",
            turns_played=0,
            total_reward=-1.0,
            policy_version="v2",
        )
        return final, late

    final, late = run(go())
    assert final["mmr_delta"] is None
    row = client.read_table("bg_matches")[0]
    assert row["started_at"] == "2026-01-01T00:00:00"
    assert row["ended_at"] == "2026-01-01T00:31:00"
    assert row["hero_name"] == "Patchwerk" and row["hero_card_id"] == "HERO_1"
    assert (row["placement"], row["mmr_before"], row["mmr_after"]) == (2, 500, 560)
    assert row["turns_played"] == 12
    assert row["total_reward"] == 0.6
    assert row["policy_version"] == "v2"
    assert row["archetype_tag"] == "beasts" and row["is_milestone"] == 1
    assert late["total_reward"] == -1.0
    assert [r["headers"]["prefer"].split(",")[0] for r in fake.requests] == [
        "resolution=ignore-duplicates",
        "resolution=merge-duplicates",
        "resolution=merge-duplicates",
    ]


@pytest.mark.parametrize(
    ("before", "after", "delta", "expected_delta"),
    [(500, 560, None, 60), (500, 560, 7, 7), (None, 560, None, None)],
)
def test_upsert_match_mmr_delta_from_before_and_after(
    tmp_path, before, after, delta, expected_delta
):
    client = make_client(tmp_path, SupabaseFake())
    row = run(
        client.upsert_match(
            match_id="m",
            started_at="s",
            placement=1,
            mmr_before=before,
            mmr_after=after,
            mmr_delta=delta,
        )
    )
    assert row["mmr_delta"] == expected_delta


def test_upsert_match_start_patches_unfinalized_existing_row(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)

    async def go():
        await client.upsert_match(match_id="m", started_at="s0", hero_name=None)
        await client.upsert_match(
            match_id="m",
            started_at="s1",
            hero_name="Rakanishu",
            hero_card_id="H2",
            mmr_before=610,
            policy_version="v3",
        )
        await client.upsert_match(match_id="m", started_at="s2", hero_name=None)

    run(go())
    row = client.read_table("bg_matches")[0]
    assert (row["started_at"], row["hero_name"], row["hero_card_id"]) == (
        "s0",
        "Rakanishu",
        "H2",
    )
    assert row["mmr_before"] == 610
    patches = [r for r in fake.requests if r["method"] == "PATCH"]
    assert len(patches) == 2
    assert parse_qs(patches[0]["query"]) == {
        "id": ["eq.m"],
        "placement": ["is.null"],
        "ended_at": ["is.null"],
    }
    assert patches[0]["headers"]["prefer"] == "return=minimal"
    assert patches[0]["body"] == {
        "hero_name": "Rakanishu",
        "policy_version": "v3",
        "hero_card_id": "H2",
        "mmr_before": 610,
    }


def test_upsert_match_start_never_clobbers_finalized_match(tmp_path):
    remote_matches = {}

    def responder(request):
        if request.url.path.endswith("/bg_matches"):
            body = json.loads(request.content.decode())
            prefer = request.headers.get("prefer", "")
            if request.method == "POST":
                mid = body["id"]
                if "ignore-duplicates" in prefer:
                    remote_matches.setdefault(mid, dict(body))
                else:
                    remote_matches[mid] = {**remote_matches.get(mid, {}), **body}
            elif request.method == "PATCH":
                qs = parse_qs(request.url.query.decode())
                row = remote_matches.get(qs["id"][0][3:])
                blocked = row is not None and (
                    (qs.get("placement") == ["is.null"] and row.get("placement"))
                    or (qs.get("ended_at") == ["is.null"] and row.get("ended_at"))
                )
                if row is not None and not blocked:
                    row.update(body)
        return httpx.Response(200)

    fake = SupabaseFake(responder)
    telemetry = make_client(tmp_path, fake, "live.sqlite3")
    cold = make_client(tmp_path, fake, "cold.sqlite3")
    match_id = "bg-27509e17939d"

    async def go():
        await telemetry.upsert_match(
            match_id=match_id,
            started_at="2026-12-23T13:48:15+00:00",
            hero_name="库尔特鲁斯·陨烬",
            hero_card_id="BG20_HERO_280",
        )
        await telemetry.upsert_match(
            match_id=match_id,
            started_at="2026-12-23T13:48:15+00:00",
            ended_at="2026-12-23T14:02:58+00:00",
            hero_name="库尔特鲁斯·陨烬",
            placement=2,
            turns_played=41,
        )
        n_before = len(fake.requests)
        stale = await telemetry.upsert_match(
            match_id=match_id,
            started_at="2026-12-23T14:02:58+00:00",
            hero_name="Other",
        )
        n_after_stale = len(fake.requests)
        await cold.upsert_match(
            match_id=match_id,
            started_at="2026-12-23T14:02:58+00:00",
            hero_name="Other",
        )
        mmr = await telemetry.update_match_mmr(match_id=match_id, mmr_after=987)
        return n_before, stale, n_after_stale, mmr

    n_before, stale, n_after_stale, mmr = run(go())
    assert n_after_stale == n_before
    assert stale["placement"] == 2 and stale["hero_name"] == "库尔特鲁斯·陨烬"
    assert stale["is_milestone"] is False
    cold_req = fake.requests[n_before]
    assert cold_req["headers"]["prefer"].startswith("resolution=ignore-duplicates")
    assert mmr == {
        "id": match_id,
        "mmr_before": None,
        "mmr_after": 987,
        "mmr_delta": None,
    }
    local = telemetry.read_table("bg_matches")[0]
    assert (local["placement"], local["turns_played"], local["mmr_after"]) == (
        2,
        41,
        987,
    )
    assert local["ended_at"] is not None
    remote = remote_matches[match_id]
    assert (remote["placement"], remote["turns_played"], remote["mmr_after"]) == (
        2,
        41,
        987,
    )
    assert remote["hero_name"] == "库尔特鲁斯·陨烬"


def test_update_match_mmr_backfills_and_patches(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)

    async def go():
        await client.upsert_match(
            match_id="bg-mmr-1",
            started_at="2026-12-23T12:00:00+00:00",
            ended_at="2026-12-23T12:20:00+00:00",
            hero_name="Patchwerk",
            placement=2,
            mmr_before=572,
            turns_played=11,
        )
        updated = await client.update_match_mmr(match_id="bg-mmr-1", mmr_after=640)
        explicit = await client.update_match_mmr(match_id="bg-mmr-1", mmr_delta=5)
        unknown = await client.update_match_mmr(match_id="missing")
        return updated, explicit, unknown

    updated, explicit, unknown = run(go())
    assert updated == {
        "id": "bg-mmr-1",
        "mmr_before": 572,
        "mmr_after": 640,
        "mmr_delta": 68,
    }
    assert explicit["mmr_delta"] == 5
    assert unknown == {
        "id": "missing",
        "mmr_before": None,
        "mmr_after": None,
        "mmr_delta": None,
    }
    row = client.read_table("bg_matches")[0]
    assert (row["mmr_before"], row["mmr_after"], row["mmr_delta"]) == (572, 640, 5)
    patches = [r for r in fake.requests if r["method"] == "PATCH"]
    assert len(patches) == 2
    assert patches[0]["query"] == "id=eq.bg-mmr-1"
    assert patches[0]["body"] == {"mmr_before": 572, "mmr_after": 640, "mmr_delta": 68}


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            dict(
                board_snapshot=None,
                legal_actions=None,
                think_text=None,
                action_probs=None,
                step_reward=-0.23456,
                latency_ms=145.6,
            ),
            dict(
                board_snapshot={},
                legal_actions=[],
                think_text="",
                action_probs=[],
                step_reward=-0.2346,
                latency_ms=146,
            ),
        ),
        (
            dict(
                action_probs=[{"id": 0, "label": "BUY Alleycat", "prob": 0.85}],
                latency_ms=-12.4,
            ),
            dict(
                action_probs=[{"id": 0, "label": "BUY Alleycat", "prob": 0.85}],
                latency_ms=0,
            ),
        ),
        (
            dict(action_probs={"0": 0.72}, latency_ms=None),
            dict(action_probs={"0": 0.72}, latency_ms=None),
        ),
    ],
)
def test_insert_turn_coerces_types_and_defaults(tmp_path, overrides, expected):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)
    kwargs = {**TURN_KW, **overrides}
    row = run(client.insert_turn(match_id="m", step_idx=0, **kwargs))
    for key, value in expected.items():
        assert row[key] == value
    if row["latency_ms"] is not None:
        assert type(row["latency_ms"]) is int
    assert fake.bodies("bg_turns") == [row]
    local = client.read_table("bg_turns")[0]
    assert json.loads(local["board_snapshot"]) == row["board_snapshot"]
    assert json.loads(local["action_probs"]) == row["action_probs"]


def test_update_turn_reward_patches_one_step(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)

    async def go():
        await client.insert_turn(match_id="m", step_idx=0, **TURN_KW)
        await client.insert_turn(match_id="m", step_idx=1, **TURN_KW)
        return await client.update_turn_reward(
            match_id="m", turn=1, step_idx=1, combat_hp_delta=-4, step_reward=0.123456
        )

    patch = run(go())
    assert patch == {"match_id": "m", "combat_hp_delta": -4, "step_reward": 0.1235}
    rows = {r["step_idx"]: r for r in client.read_table("bg_turns")}
    assert (rows[1]["combat_hp_delta"], rows[1]["step_reward"]) == (-4, 0.1235)
    assert (rows[0]["combat_hp_delta"], rows[0]["step_reward"]) == (0, 0.0)
    req = fake.requests[-1]
    assert req["method"] == "PATCH"
    assert parse_qs(req["query"]) == {
        "match_id": ["eq.m"],
        "turn": ["eq.1"],
        "step_idx": ["eq.1"],
    }


def test_insert_training_step_normalizes_and_rounds(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)
    row = run(
        client.insert_training_step(
            step=1,
            policy_version="v1",
            parent_version="v0",
            algorithm="drgrpo",
            matches_included=4,
            turns_included=20,
            policy_loss=0.1234567,
            kl_divergence=0.0012346,
            avg_reward=0.345678,
            avg_advantage=-0.098765,
            avg_placement=3.66666,
            duration_seconds=12.3456,
            peak_memory_gb=9.8765,
        )
    )
    assert row["algorithm"] == "dr_grpo"
    assert row["policy_loss"] == 0.123457
    assert row["kl_divergence"] == 0.001235
    assert row["avg_reward"] == 0.3457
    assert row["avg_advantage"] == -0.0988
    assert row["avg_placement"] == 3.67
    assert row["duration_seconds"] == 12.35
    assert row["peak_memory_gb"] == 9.88
    assert tuple(row) == TABLE_COLUMNS["bg_training_steps"]
    none_placement = run(
        client.insert_training_step(
            step=2, algorithm="gspo", **{**TRAIN_KW, "avg_placement": None}
        )
    )
    assert none_placement["avg_placement"] is None
    assert {r["algorithm"] for r in client.read_table("bg_training_steps")} == {
        "dr_grpo",
        "gspo",
    }


def test_insert_training_step_rejects_unknown_algorithm_without_writing(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)
    with pytest.raises(ValueError, match="Unsupported telemetry algorithm"):
        run(client.insert_training_step(step=99, algorithm="ppo", **TRAIN_KW))
    assert fake.requests == []
    assert client.read_table("bg_training_steps") == []


def test_upsert_playbook_rule_projects_columns_and_fills_timestamps(tmp_path):
    fake = SupabaseFake()
    client = make_client(tmp_path, fake)
    row = run(
        client.upsert_playbook_rule(
            {
                "id": "r1",
                "rule_text": "Freeze triples",
                "status": "active",
                "confidence": None,
                "extra": "dropped",
                "created_at": "c",
            }
        )
    )
    assert tuple(row) == TABLE_COLUMNS["bg_playbook_rules"]
    assert row["created_at"] == "c" and row["updated_at"]
    local = client.read_table("bg_playbook_rules")[0]
    assert (local["confidence"], local["matches_observed"], local["win_delta"]) == (
        0.0,
        0,
        0.0,
    )
    assert "extra" not in fake.bodies("bg_playbook_rules")[0]


def test_remote_http_error_is_recorded_truncated_and_logged(tmp_path, caplog):
    long_pg_error = (
        '{"code":"22P02","details":null,"hint":null,'
        '"message":"invalid input syntax for type bigint: \\"12.34\\" '
        + ("x" * 400)
        + '"}'
    )
    fake = SupabaseFake(lambda request: httpx.Response(400, text=long_pg_error))
    client = make_client(tmp_path, fake)
    with caplog.at_level("WARNING"):
        row = run(
            client.upsert_agent_status(phase="matching", is_live=True, **STATUS_KW)
        )
    assert row["phase"] == "matching"
    assert len(client.remote_errors) == 1
    err_msg = client.remote_errors[0]
    assert err_msg.startswith("Supabase POST bg_agent_status failed with HTTP 400: ")
    assert long_pg_error[:300] in err_msg
    assert long_pg_error[:301] not in err_msg
    assert any("22P02" in rec.message for rec in caplog.records)
    assert len(client.read_table("bg_agent_status")) == 1


def test_remote_transport_error_is_recorded(tmp_path):
    def responder(request):
        raise httpx.ConnectError("refused", request=request)

    client = make_client(tmp_path, SupabaseFake(responder))
    run(client.insert_turn(match_id="m", step_idx=0, **TURN_KW))
    assert client.remote_errors == [
        "Supabase POST bg_turns failed: ConnectError: refused"
    ]
    assert len(client.read_table("bg_turns")) == 1
