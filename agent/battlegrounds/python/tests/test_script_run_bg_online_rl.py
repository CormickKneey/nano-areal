from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import signal

import pytest
from conftest import (
    REALISTIC_POWER_LOG,
    REALISTIC_POWER_LOG_PHASE2,
    FakeArchon,
    JsonHTTPServer,
    image_urls_of,
)

from scripts.run_bg_online_rl import (
    CrossMatchEmaBaseline,
    MatchStep,
    build_arg_parser,
    build_group_episodes,
    build_match_steps,
    build_power_log_tailer,
    main,
    normalize_algorithm,
    parse_bilibili_room_id,
    run_online_rl,
    should_tail_from_end,
    subsample_trajectories,
    training_step_row_fields,
)
from skydive.dataset import read_jsonl_records
from skydive.reward import build_turn_group_ids
from skydive.telemetry import SupabaseTelemetryClient


@pytest.fixture(autouse=True)
def local_only_telemetry(monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("ARCHON_API_KEY", raising=False)


def runner_args(archon_url, output, *extra):
    return build_arg_parser().parse_args(
        ["--archon-url", archon_url, "--output", str(output), *extra]
    )


def read_rows(output, table):
    return SupabaseTelemetryClient(output / "battlegrounds.sqlite3").read_table(table)


def steps_of(rewards, turns=None):
    turns = turns or [i // 4 + 1 for i in range(len(rewards))]
    return [MatchStep(f"r{i}", r, t) for i, (r, t) in enumerate(zip(rewards, turns))]


@pytest.mark.parametrize(
    "name, expected",
    [
        ("grpo", "grpo"),
        ("dr_grpo", "drgrpo"),
        ("drgrpo", "drgrpo"),
        (" DR_GRPO ", "drgrpo"),
        ("cispo", "cispo"),
        ("GSPO", "gspo"),
    ],
)
def test_normalize_algorithm_maps_aliases(name, expected):
    assert normalize_algorithm(name) == expected


@pytest.mark.parametrize("name", ["ppo", "", "dr-grpo"])
def test_normalize_algorithm_rejects_unknown(name):
    with pytest.raises(ValueError, match="Unsupported algorithm"):
        normalize_algorithm(name)


@pytest.mark.parametrize("cap", [0, -1, 40, 100])
def test_subsample_keeps_everything_when_cap_disabled_or_not_exceeded(cap):
    steps = steps_of([i / 40 for i in range(40)])
    assert subsample_trajectories(steps, cap) == steps


def test_subsample_keeps_endpoints_and_spreads_evenly_in_order():
    steps = steps_of([i / 40 for i in range(40)])
    picked = subsample_trajectories(steps, 16)
    ids = [int(s.response_id[1:]) for s in picked]
    assert len(picked) == 16
    assert ids[0] == 0 and ids[-1] == 39
    assert ids == sorted(set(ids))


def test_subsample_single_slot_keeps_final_decision():
    steps = steps_of([0.1, 0.2, 0.3])
    assert subsample_trajectories(steps, 1) == [steps[-1]]


def test_subsample_preserves_reward_contrast():
    rewards = [0.0] * 10
    rewards[2] = 1.0
    picked = subsample_trajectories(steps_of(rewards), 4)
    assert len(picked) == 4
    assert {s.reward for s in picked} == {0.0, 1.0}


def test_subsample_without_contrast_stays_even():
    picked = subsample_trajectories(steps_of([0.5] * 10), 4)
    assert [s.response_id for s in picked] == ["r0", "r3", "r6", "r9"]


@pytest.mark.parametrize(
    "ids, turns, rewards, expected",
    [
        (
            ["a", "b"],
            [3, 7],
            {"a": 0.5, "b": -1.0},
            [MatchStep("a", 0.5, 3), MatchStep("b", -1.0, 7)],
        ),
        (
            ["a", "b"],
            [3],
            {"a": 0.5},
            [MatchStep("a", 0.5, 1), MatchStep("b", 0.0, 1)],
        ),
        (
            ["a", "b", "c"],
            [1, 2, 3],
            {"a": math.nan, "b": math.inf, "c": 2},
            [MatchStep("a", 0.0, 1), MatchStep("b", 0.0, 2), MatchStep("c", 2.0, 3)],
        ),
        ([], [], {}, []),
    ],
)
def test_build_match_steps_aligns_turns_and_sanitizes_rewards(
    ids, turns, rewards, expected
):
    assert build_match_steps(ids, turns, rewards) == expected


def test_build_group_episodes_tags_each_decision_with_its_turn_bucket():
    steps = steps_of([0.1, 0.2, 0.3, 0.4], [1, 5, 9, 14])
    episodes = build_group_episodes(steps)
    assert episodes == [
        {
            "id": s.response_id,
            "reward": s.reward,
            "group": g,
            "state_changed": True,
            "action_valid": True,
            "decision_kind": "gameplay",
        }
        for s, g in zip(steps, build_turn_group_ids([1, 5, 9, 14]))
    ]
    assert build_group_episodes([]) == []


@pytest.mark.parametrize(
    "mode, from_beginning, expected",
    [
        ("vm", False, True),
        ("local", False, True),
        ("vm", True, False),
        ("local", True, False),
        ("dry-run", False, False),
        ("dry-run", True, False),
    ],
)
def test_should_tail_from_end_only_for_live_modes(mode, from_beginning, expected):
    assert should_tail_from_end(mode, from_beginning=from_beginning) is expected


def finished_match_log(tmp_path):
    log_dir = tmp_path / "hs_logs" / "Hearthstone_2026_12_19_08_00_00"
    log_dir.mkdir(parents=True)
    power_log = log_dir / "Power.log"
    power_log.write_text(
        REALISTIC_POWER_LOG + REALISTIC_POWER_LOG_PHASE2, encoding="utf-8"
    )
    return power_log


@pytest.mark.parametrize("mode", ["vm", "local"])
def test_live_tailer_skips_existing_log_by_default(tmp_path, mode):
    tailer = build_power_log_tailer(mode, finished_match_log(tmp_path))
    assert tailer.from_end is True
    assert tailer.poll_once() == []
    assert tailer.state.phase == "lobby"


def test_live_tailer_replays_existing_log_from_beginning(tmp_path):
    tailer = build_power_log_tailer(
        "vm", finished_match_log(tmp_path), from_beginning=True
    )
    assert tailer.from_end is False
    assert any(ev.kind == "game_over" for ev in tailer.poll_once())


def test_dry_run_tailer_reads_whole_log_or_is_absent(tmp_path):
    tailer = build_power_log_tailer("dry-run", finished_match_log(tmp_path))
    assert tailer.from_end is False
    assert build_power_log_tailer("dry-run", None) is None


@pytest.mark.parametrize(
    "last_step, expected",
    [
        (
            {
                "reward_mean": 0.25,
                "step_s": 1.5,
                "train": {"loss": {"loss": -0.01, "kl": 0.002}},
            },
            {
                "policy_loss": -0.01,
                "kl_divergence": 0.002,
                "avg_reward": 0.25,
                "avg_advantage": 0.0,
                "duration_seconds": 1.5,
                "peak_memory_gb": 0.0,
            },
        ),
        (
            {"train": {"loss": {"loss": 0.3, "kl": 0.1, "reward_mean": -0.5}}},
            {
                "policy_loss": 0.3,
                "kl_divergence": 0.1,
                "avg_reward": -0.5,
                "avg_advantage": 0.0,
                "duration_seconds": 0.0,
                "peak_memory_gb": 0.0,
            },
        ),
        (
            {"train": "bad", "step_s": "nan", "reward_mean": None},
            {
                "policy_loss": 0.0,
                "kl_divergence": 0.0,
                "avg_reward": 0.0,
                "avg_advantage": 0.0,
                "duration_seconds": 0.0,
                "peak_memory_gb": 0.0,
            },
        ),
        (
            {"train": {"loss": {"loss": math.inf, "kl": "x"}}, "step_s": -math.inf},
            {
                "policy_loss": 0.0,
                "kl_divergence": 0.0,
                "avg_reward": 0.0,
                "avg_advantage": 0.0,
                "duration_seconds": 0.0,
                "peak_memory_gb": 0.0,
            },
        ),
    ],
)
def test_training_step_row_fields_are_finite_numbers(last_step, expected):
    assert training_step_row_fields(last_step) == pytest.approx(expected)


@pytest.mark.parametrize("value, expected", [("987654", "987654"), (" 42 ", "42")])
def test_parse_bilibili_room_id_accepts_positive_digits(value, expected):
    assert parse_bilibili_room_id(value) == expected


@pytest.mark.parametrize("value", ["", "   ", "room-abc", "-5", "0", "12a"])
def test_parse_bilibili_room_id_rejects_invalid(value):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_bilibili_room_id(value)


def test_arg_parser_reads_archon_key_from_env(monkeypatch):
    monkeypatch.setenv("ARCHON_API_KEY", "env-key")
    assert build_arg_parser().parse_args([]).archon_api_key == "env-key"


def test_arg_parser_parses_stream_and_tailing_flags(tmp_path):
    url_file = tmp_path / "live-stream-url.txt"
    args = build_arg_parser().parse_args(
        [
            "--mode",
            "vm",
            "--from-beginning",
            "--stream-bilibili-room",
            "22637261",
            "--stream-url-file",
            str(url_file),
            "--stream-live-url",
            "https://live.cormick.tech/stream.mjpg",
            "--max-trajs-per-match",
            "8",
        ]
    )
    assert args.from_beginning is True
    assert args.stream_bilibili_room == "22637261"
    assert args.stream_url_file == url_file
    assert args.stream_live_url == "https://live.cormick.tech/stream.mjpg"
    assert args.max_trajs_per_match == 8


@pytest.mark.parametrize(
    "argv",
    [
        ["--stream-bilibili-room", "room-abc"],
        ["--algorithm", "ppo"],
        ["--mode", "cloud"],
        ["--infer-model", "1"],
        ["--update-every-matches", "1"],
        ["--max-cycles", "1"],
        ["--dry-run-mock-url", "1"],
        ["--text-only-load", "1"],
        ["--lr", "1"],
    ],
)
def test_arg_parser_rejects_invalid_or_removed_flags(argv):
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(argv)


@pytest.mark.parametrize(
    "argv", [["--max-matches", "-1"], ["--max-trajs-per-match", "-2"]]
)
def test_main_rejects_negative_limits(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert "must be >= 0" in capsys.readouterr().err


def test_main_runs_dry_run_and_prints_summary(tmp_path, capsys):
    with FakeArchon() as fake:
        code = main(
            [
                "--archon-url",
                fake.url,
                "--max-matches",
                "1",
                "--dry-run-turns",
                "2",
                "--output",
                str(tmp_path / "out"),
            ]
        )
        policy = fake.policy_requests()
        chat = list(fake.chat)
    out = capsys.readouterr().out
    summary = json.loads(out[out.index("{\n") :])
    assert code == 0
    assert summary["matches_completed"] == 1
    assert summary["stopped_reason"] == "max_matches"
    assert '"event": "group_submitted"' in out
    assert summary["algorithm"] == "grpo"
    assert policy and len(policy) == len(chat)
    for request in policy:
        assert request["body"]["temperature"] == pytest.approx(0.7)
        assert request["body"]["top_p"] == pytest.approx(0.85)
        assert all(
            not isinstance(m["content"], list) for m in request["body"]["messages"]
        )


def test_dry_run_submits_one_turn_bucketed_group_per_match(tmp_path):
    output = tmp_path / "bg_run"
    with FakeArchon(groups_per_step=2) as fake:
        args = runner_args(
            fake.url,
            output,
            "--max-matches",
            "3",
            "--max-trajs-per-match",
            "0",
            "--algorithm",
            "dr_grpo",
            "--dataset-dir",
            str(tmp_path / "custom_sft_ds"),
            "--dry-run-turns",
            "6",
        )
        summary = asyncio.run(run_online_rl(args))
        policy = fake.policy_requests()
        submissions = list(fake.submissions)
        assert fake.rejected == [] and fake.open == set()
        assert fake.discarded_ids() == []

    assert summary["matches_completed"] == 3
    assert summary["match_attempts"] == 3
    assert summary["groups_submitted"] == 3
    assert summary["algorithm"] == "drgrpo"
    assert summary["model_name"] == "fake-bg-model"
    assert summary["episodes_missing"] == 0
    assert summary["stopped_reason"] == "max_matches"
    assert summary["policy_version"] == 1
    assert summary["episodes_submitted"] == len(policy)
    assert summary["trajectories_submitted"] == len(policy)
    assert len(summary["placements"]) == 3

    turns = read_rows(output, "bg_turns")
    matches = sorted(read_rows(output, "bg_matches"), key=lambda m: m["started_at"])
    assert len(submissions) == len(matches) == 3
    for submission, match in zip(submissions, matches):
        rows = sorted(
            (t for t in turns if t["match_id"] == match["id"]),
            key=lambda t: t["step_idx"],
        )
        episodes = submission["episodes"]
        assert submission["task"] == "battlegrounds"
        assert [round(e["reward"], 4) for e in episodes] == [
            r["step_reward"] for r in rows
        ]
        assert [e["group"] for e in episodes] == build_turn_group_ids(
            [r["turn"] for r in rows]
        )
        assert all("advantage" not in e for e in episodes)
    groups = {e["group"] for s in submissions for e in s["episodes"]}
    assert {"bg:early", "bg:mid"} <= groups <= {"bg:early", "bg:mid", "bg:late"}
    assert {c["id"] for c in policy} == {
        e["id"] for s in submissions for e in s["episodes"]
    }
    for call in policy:
        assert call["outcome"] == "recorded"
        assert "x-archon-adapter" not in call["headers"]
        assert "x-archon-record" not in call["headers"]
        assert call["body"]["model"] == "fake-bg-model"
        assert call["body"]["temperature"] == pytest.approx(0.7)
        for penalty in ("repetition_penalty", "presence_penalty", "frequency_penalty"):
            assert penalty not in call["body"]

    [step] = summary["training_steps"]
    assert step["step"] == 1
    assert (step["policy_version"], step["parent_version"]) == ("v1", "v0")
    assert step["algorithm"] == "dr_grpo"
    assert step["matches_included"] == 2
    assert step["turns_included"] == sum(len(s["episodes"]) for s in submissions[:2])
    assert step["policy_loss"] == pytest.approx(-0.0123)
    assert step["kl_divergence"] == pytest.approx(0.0042)
    assert step["duration_seconds"] == pytest.approx(1.25)
    placements = [m["placement"] for m in matches[:2]]
    assert step["avg_placement"] == pytest.approx(sum(placements) / 2)

    [status] = read_rows(output, "bg_agent_status")
    assert status["phase"] == "offline" and status["is_live"] == 0
    assert status["policy_version"] == "v1"
    [step_row] = read_rows(output, "bg_training_steps")
    assert step_row["algorithm"] == "dr_grpo"
    episodes = read_jsonl_records(tmp_path / "custom_sft_ds" / "episodes.jsonl")
    assert [e["policy_version"] for e in episodes] == ["v0", "v0", "v1"]
    assert not (output / "sft_dataset").exists()


def test_dry_run_subsamples_decisions_and_discards_the_rest(tmp_path):
    with FakeArchon(api_key="sekret") as fake:
        args = runner_args(
            fake.url,
            tmp_path / "out",
            "--archon-api-key",
            "sekret",
            "--max-matches",
            "1",
            "--max-trajs-per-match",
            "2",
            "--dry-run-turns",
            "4",
        )
        summary = asyncio.run(run_online_rl(args))
        issued = [c["id"] for c in fake.policy_requests()]
        [submission] = fake.submissions
        discarded = fake.discarded_ids()
        auth = list(fake.auth_headers)
        assert fake.open == set()

    submitted = [e["id"] for e in submission["episodes"]]
    assert len(issued) > 2 and len(submitted) == 2
    assert submitted[-1] == issued[-1]
    assert sorted(discarded) == sorted(set(issued) - set(submitted))
    assert summary["episodes_submitted"] == 2
    assert {path for path, _ in auth} >= {"/v1/rl/groups", "/v1/rl/discard"}
    assert all(header == "Bearer sekret" for path, header in auth if path != "/health")


def test_dry_run_multimodal_duplex_trains_on_frames(tmp_path):
    output = tmp_path / "mm_run"
    with FakeArchon() as fake:
        args = runner_args(
            fake.url,
            output,
            "--duplex",
            "--multimodal-train",
            "--algorithm",
            "dr_grpo",
            "--max-matches",
            "1",
            "--dry-run-turns",
            "2",
        )
        summary = asyncio.run(run_online_rl(args))
        policy = fake.policy_requests()
        [submission] = fake.submissions
        assert fake.open == set() and fake.rejected == []

    assert summary["duplex"] is True and summary["multimodal_train"] is True
    assert summary["matches_completed"] == summary["groups_submitted"] == 1
    assert summary["training_steps"][0]["algorithm"] == "dr_grpo"
    assert {e["id"] for e in submission["episodes"]} == {c["id"] for c in policy}
    for call in policy:
        urls = image_urls_of(call["body"]["messages"])
        assert urls and all(u.startswith("data:image/jpeg;base64,") for u in urls)
    turns = read_rows(output, "bg_turns")
    assert len(turns) >= 2
    for row in turns:
        duplex = json.loads(row["board_snapshot"])["duplex"]
        assert duplex["multimodal_train"] is True
        assert duplex["visual_mode"] == "hybrid"


def test_status_heartbeats_carry_stream_identifiers(tmp_path):
    output = tmp_path / "out"
    with FakeArchon() as fake:
        args = runner_args(
            fake.url,
            output,
            "--dry-run-turns",
            "1",
            "--max-matches",
            "1",
            "--stream-bilibili-room",
            "22637261",
            "--stream-youtube-id",
            "ytLive12345",
        )
        asyncio.run(run_online_rl(args))
    [status] = read_rows(output, "bg_agent_status")
    assert status["stream_youtube_id"] == "ytLive12345"
    assert json.loads(status["current_board"])["duplex"]["stream"] == {
        "provider": "bilibili",
        "bilibili_room_id": "22637261",
        "youtube_video_id": "ytLive12345",
    }


def test_status_heartbeats_publish_stream_url_file(tmp_path, monkeypatch):
    url_file = tmp_path / "live-stream-url.txt"
    url_file.write_text(
        "https://runner-live.trycloudflare.com/stream.mjpg\n", encoding="utf-8"
    )
    with JsonHTTPServer(lambda _request: (201, None)) as supabase:
        monkeypatch.setenv("SUPABASE_URL", supabase.url)
        monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-key")
        with FakeArchon() as fake:
            args = runner_args(
                fake.url,
                tmp_path / "out",
                "--dry-run-turns",
                "1",
                "--max-matches",
                "1",
                "--stream-bilibili-room",
                "22637261",
                "--stream-url-file",
                str(url_file),
                "--stream-live-url",
                "https://live.cormick.tech/stream.mjpg",
            )
            asyncio.run(run_online_rl(args))
        statuses = [
            r["body"]
            for r in supabase.requests
            if r["path"] == "/rest/v1/bg_agent_status"
        ]
    assert len(statuses) >= 2
    for status in statuses:
        stream = status["current_board"]["duplex"]["stream"]
        assert stream["bilibili_room_id"] == "22637261"
        assert stream["live_mjpeg_url"] == (
            "https://runner-live.trycloudflare.com/stream.mjpg"
        )


def test_invalid_static_stream_url_is_ignored(tmp_path):
    output = tmp_path / "out"
    with FakeArchon() as fake:
        args = runner_args(
            fake.url,
            output,
            "--dry-run-turns",
            "1",
            "--max-matches",
            "1",
            "--stream-live-url",
            "http://127.0.0.1:8788/stream.mjpg",
        )
        summary = asyncio.run(run_online_rl(args))
    [status] = read_rows(output, "bg_agent_status")
    assert summary["matches_completed"] == 1
    assert json.loads(status["current_board"]) == {}


class TrainingOverArchon(FakeArchon):
    def handle_groups(self, body):
        return 503, {"error": "training is over"}


def test_training_over_response_stops_the_loop(tmp_path):
    with TrainingOverArchon() as fake:
        args = runner_args(
            fake.url, tmp_path / "out", "--dry-run-turns", "2", "--max-matches", "3"
        )
        summary = asyncio.run(run_online_rl(args))
    assert summary["stopped_reason"] == "training_over"
    assert summary["match_attempts"] == 1
    assert summary["matches_completed"] == 0


class RejectingArchon(FakeArchon):
    def handle_groups(self, body):
        return 400, {"error": "episode submitted twice"}


def test_dry_run_submission_error_is_raised(tmp_path):
    from skydive.archon import ArchonError

    with RejectingArchon() as fake:
        args = runner_args(
            fake.url, tmp_path / "out", "--dry-run-turns", "1", "--max-matches", "1"
        )
        with pytest.raises(ArchonError) as exc:
            asyncio.run(run_online_rl(args))
    assert exc.value.status_code == 400


def test_archon_without_rl_api_is_reported(tmp_path):
    def chat_only(request):
        if request["path"] == "/health":
            return 200, None
        return 404, {"error": "not found"}

    with JsonHTTPServer(chat_only) as server:
        args = runner_args(server.url, tmp_path / "out", "--max-matches", "1")
        with pytest.raises(RuntimeError, match="does not serve /v1/rl"):
            asyncio.run(run_online_rl(args))


def test_dry_run_turn_limit_is_clamped_to_at_least_one_decision_turn(tmp_path):
    with FakeArchon() as fake:
        args = runner_args(
            fake.url, tmp_path / "out", "--dry-run-turns", "0", "--max-matches", "2"
        )
        summary = asyncio.run(run_online_rl(args))
        submissions = list(fake.submissions)
        assert fake.open == set()
    assert summary["match_attempts"] == 2
    assert summary["matches_completed"] == 2
    assert len(submissions) == 2
    turns = read_rows(tmp_path / "out", "bg_turns")
    assert {t["turn"] for t in turns} == {1}


def fake_vm(request):
    if request["path"] == "/health":
        return 200, {"ok": True}
    return 200, {"ok": True, "interrupted": False}


async def run_until_signalled(args, output, delay_s):
    task = asyncio.ensure_future(run_online_rl(args))
    while not (output / "battlegrounds.sqlite3").exists():
        await asyncio.sleep(0.01)
    await asyncio.sleep(delay_s)
    os.kill(os.getpid(), signal.SIGINT)
    return await asyncio.wait_for(task, 30)


def test_live_mode_keeps_waiting_after_matches_without_decisions(tmp_path):
    power_log = finished_match_log(tmp_path)
    output = tmp_path / "out"
    with JsonHTTPServer(fake_vm) as vm, FakeArchon() as fake:
        args = runner_args(
            fake.url,
            output,
            "--mode",
            "vm",
            "--vm-url",
            vm.url,
            "--power-log",
            str(power_log),
            "--from-beginning",
            "--max-matches",
            "1",
        )
        summary = asyncio.run(run_until_signalled(args, output, 3.0))
        assert fake.chat == [] and fake.submissions == []
    assert summary["mode"] == "vm"
    assert summary["stopped_reason"] == "signal"
    assert summary["matches_completed"] == 0
    assert summary["match_attempts"] >= 2


def test_live_mode_ignores_stale_log_and_stops_on_signal(tmp_path):
    power_log = finished_match_log(tmp_path)
    output = tmp_path / "out"
    with JsonHTTPServer(fake_vm) as vm, FakeArchon() as fake:
        args = runner_args(
            fake.url,
            output,
            "--mode",
            "vm",
            "--vm-url",
            vm.url,
            "--power-log",
            str(power_log),
            "--max-matches",
            "1",
        )
        summary = asyncio.run(run_until_signalled(args, output, 0.3))
        assert fake.chat == [] and fake.submissions == []
    assert summary["stopped_reason"] == "signal"
    assert summary["matches_completed"] == 0
    [status] = read_rows(output, "bg_agent_status")
    assert status["phase"] == "offline" and status["executor_mode"] == "vm"


def test_cross_match_ema_baseline_prevents_losing_batch_positive_advantage():
    ema = CrossMatchEmaBaseline(alpha=0.15)
    for placement, reward in ((5, -0.15), (6, -0.35), (7, -0.60), (8, -1.0)):
        steps = [MatchStep(f"id-{placement}", reward, turn=3)]
        eps = build_group_episodes(steps, placement=placement, ema_baseline=ema)
        assert eps[0]["advantage"] < 0.0
        assert eps[0]["episode_outcome"] == f"bottom4:p{placement}"

    win_eps = build_group_episodes(
        [MatchStep("id-win", 1.0, turn=3)],
        placement=1,
        ema_baseline=ema,
    )
    assert win_eps[0]["advantage"] > 1.0
    assert win_eps[0]["episode_outcome"] == "top4:p1"


def test_eval_only_teacher_mode_skips_archon_endpoints_and_headers(tmp_path):
    import httpx

    seen_paths: list[str] = []
    seen_archon_headers: list[dict[str, str]] = []
    call_counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_counter
        seen_paths.append(request.url.path)
        bad = {
            k: v
            for k, v in request.headers.items()
            if k.lower().startswith("x-archon-")
        }
        if bad:
            seen_archon_headers.append(bad)
        if request.url.path == "/v1/chat/completions":
            call_counter += 1
            return httpx.Response(
                200,
                json={
                    "id": f"teacher-{call_counter}",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "spark-deepseek-v4.1-flash",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "<think>Pick first action.</think>\n"
                                    "<action>0</action>"
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            args = build_arg_parser().parse_args(
                [
                    "--mode",
                    "dry-run",
                    "--base-url",
                    "https://teacher.test/v1",
                    "--api-key",
                    "dummy-key",
                    "--model-name",
                    "spark-deepseek-v4.1-flash",
                    "--eval-only",
                    "--max-matches",
                    "1",
                    "--dry-run-turns",
                    "1",
                    "--output",
                    str(tmp_path / "out"),
                ]
            )
            return await run_online_rl(args, http_client=client)

    summary = asyncio.run(scenario())
    assert summary["eval_only"] is True
    assert summary["matches_completed"] == 1
    assert summary["groups_submitted"] == 0
    assert seen_archon_headers == []
    assert all(p == "/v1/chat/completions" for p in seen_paths)


def test_training_pause_and_vm_ssh_cli_flags():
    parsed_args = build_arg_parser().parse_args(
        [
            "--mode",
            "vm",
            "--vm-ssh-target",
            "x@192.168.64.2",
            "--groups-per-step",
            "4",
            "--training-poll-interval-s",
            "10",
        ]
    )
    assert parsed_args.vm_ssh_target == "x@192.168.64.2"
    assert parsed_args.groups_per_step == 4
    assert parsed_args.training_poll_interval_s == 10.0


def test_process_reward_cli_defaults_and_episode_info_propagation(tmp_path):
    defaults = build_arg_parser().parse_args([])
    assert defaults.process_reward_weight == 0.0
    assert defaults.return_gamma == 1.0
    assert defaults.opd_every_matches == 0

    with FakeArchon() as fake:
        args = runner_args(
            fake.url,
            tmp_path / "proc_out",
            "--max-matches",
            "1",
            "--dry-run-turns",
            "3",
            "--process-reward-weight",
            "0.35",
            "--return-gamma",
            "0.95",
        )
        summary = asyncio.run(run_online_rl(args))
        [submission] = fake.submissions

    assert summary["process_reward_weight"] == pytest.approx(0.35)
    assert summary["return_gamma"] == pytest.approx(0.95)
    episodes = submission["episodes"]
    assert episodes
    expected_keys = {
        "terminal_reward",
        "process_reward",
        "combat_delta",
        "tempo_bonus",
        "blunder_penalty",
    }
    for ep in episodes:
        assert "info" in ep
        assert set(ep["info"].keys()) == expected_keys
        assert all(math.isfinite(v) for v in ep["info"].values())


def test_build_group_episodes_includes_info_when_present():
    steps = build_match_steps(
        ["r1", "r2"],
        [2, 6],
        {"r1": 0.2, "r2": -0.3},
        step_info={
            "r1": {
                "terminal_reward": 0.15,
                "process_reward": 0.14,
                "combat_delta": 0.04,
                "tempo_bonus": 0.10,
                "blunder_penalty": 0.0,
            }
        },
    )
    episodes = build_group_episodes(steps, placement=4)
    assert episodes[0]["info"]["tempo_bonus"] == pytest.approx(0.10)
    assert "info" not in episodes[1]


def test_phase2_jepa_gae_and_vision_opd_cli_defaults():
    defaults = build_arg_parser().parse_args([])
    assert defaults.jepa_gae_weight == pytest.approx(0.5)
    assert defaults.gae_lambda == pytest.approx(0.95)
    assert defaults.jepa_fast_exec is True
    assert defaults.hierarchical_plan_prompt is False
    assert defaults.vision_opd_every_matches == 0

    parsed = build_arg_parser().parse_args(
        [
            "--jepa-gae-weight",
            "0.4",
            "--gae-lambda",
            "0.9",
            "--no-jepa-fast-exec",
            "--hierarchical-plan-prompt",
            "--vision-opd-every-matches",
            "5",
        ]
    )
    assert parsed.jepa_gae_weight == pytest.approx(0.4)
    assert parsed.gae_lambda == pytest.approx(0.9)
    assert parsed.jepa_fast_exec is False
    assert parsed.hierarchical_plan_prompt is True
    assert parsed.vision_opd_every_matches == 5
