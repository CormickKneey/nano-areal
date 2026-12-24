from __future__ import annotations

import json
import re

import pytest

from skydive.dataset import (
    DATASET_SCHEMA_VERSION,
    BattlegroundsSFTDatasetRecorder,
    read_jsonl_records,
    sanitize_match_id,
)
from skydive.executor import make_synthetic_jpeg_frame


def turn_kwargs(step, **overrides):
    base = dict(
        turn=step + 1,
        step_in_match=step,
        system_prompt="SYS",
        user_prompt=f"State {step}",
        raw_response=f"<think>Plan {step}</think>\n<action>0</action>",
        think_text=f"Plan {step}",
        action={"id": 0, "type": "BUY", "label": "BUY"},
        valid_action=True,
        phase="recruiting",
    )
    base.update(overrides)
    return base


class HeroObject:
    def __init__(self, name):
        self.name = name


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("bg-match-01", "bg-match-01"),
        ("bg match/01:x", "bg_match_01_x"),
        ("../../etc/passwd", "etc_passwd"),
        ("  .hidden.  ", "hidden"),
        ("v1.2_ok-3", "v1.2_ok-3"),
        ("", "unknown_match"),
        ("///", "unknown_match"),
        (None, "unknown_match"),
    ],
)
def test_sanitize_match_id_is_filesystem_safe(raw, expected):
    assert sanitize_match_id(raw) == expected


def test_read_jsonl_records_keeps_only_dict_lines(tmp_path):
    path = tmp_path / "data.jsonl"
    assert read_jsonl_records(path) == []
    assert read_jsonl_records(tmp_path) == []
    path.write_text(
        '{"a": 1}\n\n   \n{not json\n[1, 2]\n"str"\n{"b": 2}\n', encoding="utf-8"
    )
    assert read_jsonl_records(path) == [{"a": 1}, {"b": 2}]
    path.write_text("", encoding="utf-8")
    assert read_jsonl_records(path) == []


def test_recorder_creates_layout_and_default_run_id(tmp_path):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path / "ds", model_name=None)
    assert (tmp_path / "ds" / "images").is_dir()
    assert (tmp_path / "ds" / "episodes_live").is_dir()
    assert recorder.episodes_path == tmp_path / "ds" / "episodes.jsonl"
    assert recorder.sft_turns_path == tmp_path / "ds" / "sft_turns.jsonl"
    assert re.fullmatch(r"run-\d{8}T\d{6}Z-[0-9a-f]{8}", recorder.run_id)
    assert (recorder.model_name, recorder.mode, recorder.duplex) == ("", "vm", True)
    assert recorder.adapter_path == ""
    other = BattlegroundsSFTDatasetRecorder(tmp_path / "ds2", mode="", duplex=0)
    assert (other.mode, other.duplex) == ("vm", False)
    assert other.run_id != recorder.run_id


def test_live_episode_path_is_sanitized_and_tracks_staging(tmp_path):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, run_id="r")
    path = recorder.live_episode_path("a/b c")
    assert path == tmp_path / "episodes_live" / "a_b_c.jsonl"
    assert recorder.has_live_match("a/b c") is False
    recorder.record_turn(match_id="a/b c", **turn_kwargs(0))
    assert recorder.has_live_match("a/b c") is True
    assert recorder.has_live_match("a_b_c") is True


def test_record_turn_multimodal_record_and_keyframe(tmp_path):
    recorder = BattlegroundsSFTDatasetRecorder(
        tmp_path,
        model_name="mlx-community/Qwen3-VL-4B-Instruct-4bit",
        mode="vm",
        duplex=True,
        run_id="run-unit-001",
        adapter_path="/adapters/v1.safetensors",
    )
    jpeg = make_synthetic_jpeg_frame(width=64, height=36, step=11)
    rec = recorder.record_turn(
        match_id="bg-match-01",
        turn=1,
        step_in_match=0,
        system_prompt="You are a BG agent.",
        user_prompt="Turn 1 | Gold 3/3\nActions:\n[0] BUY Alleycat",
        raw_response="<think>Take economy.</think>\n<action>0</action>",
        think_text="Take economy.",
        action={"id": 0, "type": "BUY", "label": "BUY Alleycat", "params": {}},
        valid_action=True,
        phase="recruiting",
        hero="The Lich King",
        board_state={"turn": 1, "gold": 3, "board": []},
        policy_version="v1",
        image_bytes=jpeg,
        timestamp="2026-12-19T10:00:00+00:00",
    )
    image = "images/bg-match-01/t01_s0000.jpg"
    assert rec == {
        "id": "bg-match-01:t1:s0",
        "match_id": "bg-match-01",
        "run_id": "run-unit-001",
        "turn": 1,
        "step_in_match": 0,
        "timestamp": "2026-12-19T10:00:00+00:00",
        "policy_version": "v1",
        "model_name": "mlx-community/Qwen3-VL-4B-Instruct-4bit",
        "adapter_path": "/adapters/v1.safetensors",
        "mode": "vm",
        "duplex": True,
        "hero": "The Lich King",
        "phase": "recruiting",
        "placement": None,
        "is_top4": None,
        "turn_reward": None,
        "match_final_reward": None,
        "valid_action": True,
        "action": {"id": 0, "type": "BUY", "label": "BUY Alleycat", "params": {}},
        "think_text": "Take economy.",
        "raw_response": "<think>Take economy.</think>\n<action>0</action>",
        "board_state": {"turn": 1, "gold": 3, "board": []},
        "images": [image],
        "messages": [
            {"role": "system", "content": "You are a BG agent."},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {
                        "type": "text",
                        "text": "Turn 1 | Gold 3/3\nActions:\n[0] BUY Alleycat",
                    },
                ],
            },
            {
                "role": "assistant",
                "content": "<think>Take economy.</think>\n<action>0</action>",
            },
        ],
    }
    assert (tmp_path / image).read_bytes() == jpeg
    assert not list((tmp_path / "images").rglob("*.tmp"))
    staged = read_jsonl_records(recorder.live_episode_path("bg-match-01"))
    assert staged == [rec]


@pytest.mark.parametrize("image_bytes", [None, b""])
def test_record_turn_without_image_falls_back_to_text(tmp_path, image_bytes):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, run_id="r")
    rec = recorder.record_turn(
        match_id="m",
        image_bytes=image_bytes,
        **turn_kwargs(1, user_prompt="Turn 2 | Gold 4/4"),
    )
    assert rec["images"] == []
    assert rec["messages"][1] == {"role": "user", "content": "Turn 2 | Gold 4/4"}
    assert list((tmp_path / "images").iterdir()) == []


@pytest.mark.parametrize(
    ("hero", "expected"),
    [
        ("  Millhouse  ", "Millhouse"),
        ({"name": " Yogg "}, "Yogg"),
        ({"name": None}, ""),
        (HeroObject(" Patchwerk "), "Patchwerk"),
        (None, ""),
        (42, "42"),
    ],
)
def test_record_turn_coerces_hero_to_name(tmp_path, hero, expected):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, run_id="r")
    rec = recorder.record_turn(match_id="m", hero=hero, **turn_kwargs(0))
    assert rec["hero"] == expected


def test_record_turn_normalizes_optional_fields(tmp_path):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, adapter_path="/a/default")
    rec = recorder.record_turn(
        match_id="m",
        adapter_path="/a/override",
        response_id=77,
        board_state=["not", "a", "dict"],
        **turn_kwargs(
            0,
            action="END_TURN",
            think_text=None,
            raw_response=None,
            turn="3",
            step_in_match="5",
            valid_action=1,
        ),
    )
    assert rec["adapter_path"] == "/a/override"
    assert rec["_response_id"] == "77"
    assert rec["action"] == {} and rec["board_state"] == {}
    assert rec["think_text"] == "" and rec["raw_response"] == ""
    assert (rec["turn"], rec["step_in_match"], rec["id"]) == (3, 5, "m:t3:s5")
    assert rec["valid_action"] is True
    assert rec["timestamp"]
    default_adapter = recorder.record_turn(match_id="m", **turn_kwargs(1))
    assert default_adapter["adapter_path"] == "/a/default"
    assert "_response_id" not in default_adapter


def test_record_and_finalize_fail_soft_when_dataset_dir_unwritable(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("occupied", encoding="utf-8")
    broken = BattlegroundsSFTDatasetRecorder(blocker / "child_ds")
    assert broken.record_turn(match_id="bg-fail", **turn_kwargs(0)) is None
    assert broken.has_live_match("bg-fail") is False
    assert (
        broken.finalize_match(
            match_id="bg-fail", started_at="2026-12-19T10:00:00+00:00", placement=4
        )
        is None
    )


def test_record_turn_fails_soft_on_unconvertible_turn(tmp_path):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, run_id="r")
    assert recorder.record_turn(match_id="m", **turn_kwargs(0, turn="x")) is None
    assert recorder.has_live_match("m") is False


def test_finalize_match_backfills_outcome_and_writes_episode(tmp_path):
    recorder = BattlegroundsSFTDatasetRecorder(
        tmp_path, model_name="qwen", run_id="run-unit-001", adapter_path="/a"
    )
    jpeg = make_synthetic_jpeg_frame(width=64, height=36, step=1)
    recorder.record_turn(match_id="bg-match-01", image_bytes=jpeg, **turn_kwargs(0))
    recorder.record_turn(
        match_id="bg-match-01", response_id="resp-1", **turn_kwargs(1, turn=5)
    )
    recorder.record_turn(
        match_id="bg-match-01", **turn_kwargs(2, valid_action=False, turn=4)
    )
    ep = recorder.finalize_match(
        match_id="bg-match-01",
        started_at="2026-12-19T10:00:00+00:00",
        ended_at="2026-12-19T10:15:00+00:00",
        hero={"name": "The Lich King"},
        placement=2,
        final_turn=2,
        final_reward=0.75,
        turn_rewards={0: 0.65, 1: 0.25},
        policy_version="v1",
    )
    assert ep == {
        "match_id": "bg-match-01",
        "run_id": "run-unit-001",
        "started_at": "2026-12-19T10:00:00+00:00",
        "ended_at": "2026-12-19T10:15:00+00:00",
        "hero": "The Lich King",
        "placement": 2,
        "is_top4": True,
        "final_turn": 5,
        "turns_count": 3,
        "valid_actions_count": 2,
        "avg_reward": pytest.approx(0.3),
        "final_reward": 0.75,
        "policy_version": "v1",
        "model_name": "qwen",
        "adapter_path": "/a",
        "mode": "vm",
        "duplex": True,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
    }
    assert recorder.has_live_match("bg-match-01") is False
    turns = read_jsonl_records(recorder.sft_turns_path)
    assert [t["turn_reward"] for t in turns] == [0.65, 0.25, 0.0]
    assert {t["placement"] for t in turns} == {2}
    assert {t["is_top4"] for t in turns} == {True}
    assert {t["match_final_reward"] for t in turns} == {0.75}
    assert {t["hero"] for t in turns} == {"The Lich King"}
    assert all("_response_id" not in t for t in turns)
    assert turns[0]["images"] == ["images/bg-match-01/t01_s0000.jpg"]
    assert turns[1]["images"] == []
    assert read_jsonl_records(recorder.episodes_path) == [ep]


@pytest.mark.parametrize(
    ("placement", "is_top4"),
    [(1, True), (4, True), (5, False), (8, False), (0, False), (None, None)],
)
def test_finalize_match_top4_flag_by_placement(tmp_path, placement, is_top4):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, run_id="r")
    recorder.record_turn(match_id="m", **turn_kwargs(0))
    ep = recorder.finalize_match(match_id="m", started_at="s", placement=placement)
    assert ep["is_top4"] is is_top4
    assert ep["placement"] == placement
    assert read_jsonl_records(recorder.sft_turns_path)[0]["is_top4"] is is_top4


@pytest.mark.parametrize(
    ("turn_rewards", "expected"),
    [
        (None, [0.0, 0.0, 0.0]),
        ([0.5, -0.5], [0.5, -0.5, 0.0]),
        ({0: 0.1, "1": 0.2, "m:t3:s2": 0.3}, [0.1, 0.2, 0.3]),
        ({"resp-b": 0.9}, [0.0, 0.9, 0.0]),
        ({1: 0.4, "resp-b": 0.9}, [0.0, 0.4, 0.0]),
    ],
)
def test_finalize_match_turn_reward_lookup(tmp_path, turn_rewards, expected):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, run_id="r")
    for step, rid in enumerate(["resp-a", "resp-b", None]):
        recorder.record_turn(match_id="m", response_id=rid, **turn_kwargs(step))
    ep = recorder.finalize_match(
        match_id="m", started_at="s", placement=3, turn_rewards=turn_rewards
    )
    turns = read_jsonl_records(recorder.sft_turns_path)
    assert [t["turn_reward"] for t in turns] == expected
    assert ep["avg_reward"] == pytest.approx(sum(expected) / 3)


def test_finalize_match_keeps_recorded_hero(tmp_path):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, run_id="r")
    recorder.record_turn(match_id="m", hero="Yogg", **turn_kwargs(0))
    recorder.record_turn(match_id="m", hero="", **turn_kwargs(1))
    recorder.finalize_match(match_id="m", started_at="s", hero="Millhouse")
    turns = read_jsonl_records(recorder.sft_turns_path)
    assert [t["hero"] for t in turns] == ["Yogg", "Millhouse"]


def test_finalize_match_without_staged_turns_writes_summary_only(tmp_path):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, run_id="r")
    ep = recorder.finalize_match(
        match_id="empty",
        started_at="s",
        placement=7,
        final_turn=9,
        final_reward=-0.5,
        adapter_path="/override",
    )
    assert ep["turns_count"] == 0 and ep["valid_actions_count"] == 0
    assert ep["avg_reward"] == -0.5 and ep["final_turn"] == 9
    assert ep["adapter_path"] == "/override"
    assert ep["ended_at"]
    assert not recorder.sft_turns_path.exists()
    assert read_jsonl_records(recorder.episodes_path) == [ep]


def test_finalize_match_appends_across_matches_and_isolates_staging(tmp_path):
    recorder = BattlegroundsSFTDatasetRecorder(tmp_path, run_id="r")
    recorder.record_turn(match_id="a", **turn_kwargs(0))
    recorder.record_turn(match_id="b", **turn_kwargs(0))
    recorder.record_turn(match_id="a", **turn_kwargs(1))
    recorder.finalize_match(match_id="a", started_at="s", placement=1)
    assert recorder.has_live_match("b") is True
    recorder.finalize_match(match_id="b", started_at="s", placement=8)
    turns = read_jsonl_records(recorder.sft_turns_path)
    assert [(t["match_id"], t["placement"]) for t in turns] == [
        ("a", 1),
        ("a", 1),
        ("b", 8),
    ]
    episodes = [
        json.loads(line)
        for line in recorder.episodes_path.read_text("utf-8").splitlines()
    ]
    assert [(e["match_id"], e["turns_count"]) for e in episodes] == [
        ("a", 2),
        ("b", 1),
    ]
