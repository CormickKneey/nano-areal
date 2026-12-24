from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.export_bg_sft_dataset import (
    build_arg_parser,
    build_dataset_info,
    compute_dataset_stats,
    export_dataset,
    filter_turns,
    format_stats_report,
    format_turn_record,
    load_dataset_turns,
    main,
    split_turns_by_match,
)
from skydive.dataset import BattlegroundsSFTDatasetRecorder, read_jsonl_records
from skydive.executor import make_synthetic_jpeg_frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MATCH_SPECS = [
    ("m1", 1, "v0", 0.9, True, True),
    ("m2", 2, "v1", 0.7, True, True),
    ("m3", 3, "v1", 0.5, True, False),
    ("m4", 4, "v2", 0.3, True, True),
    ("m5", 6, "v2", -0.3, True, True),
    ("m6", 8, "v2", -0.9, False, False),
]


def record_turn(recorder, match_id, step, *, valid, policy_version, image):
    recorder.record_turn(
        match_id=match_id,
        turn=step + 1,
        step_in_match=step,
        system_prompt="SYS_BG",
        user_prompt=f"State {match_id} turn {step + 1}",
        raw_response=f"<think>Plan {match_id} s{step}</think>\n<action>0</action>",
        think_text=f"Plan {match_id} s{step}",
        action={"id": 0, "type": "BUY", "label": "BUY"},
        valid_action=valid,
        phase="recruiting",
        hero="Millhouse",
        board_state={"turn": step + 1},
        policy_version=policy_version,
        image_bytes=image,
    )


@pytest.fixture
def recorded(tmp_path):
    root = tmp_path / "dataset"
    recorder = BattlegroundsSFTDatasetRecorder(
        root, model_name="qwen3-vl-4b", mode="vm", duplex=True, run_id="run-exp"
    )
    jpg = make_synthetic_jpeg_frame(width=64, height=36, step=3)
    for mid, place, version, reward, valid_later, with_image in MATCH_SPECS:
        for step in range(3):
            record_turn(
                recorder,
                mid,
                step,
                valid=step == 0 or valid_later,
                policy_version=version,
                image=jpg if with_image else None,
            )
        recorder.finalize_match(
            match_id=mid,
            started_at="2026-12-19T10:00:00+00:00",
            ended_at="2026-12-19T10:10:00+00:00",
            hero="Millhouse",
            placement=place,
            final_turn=3,
            final_reward=reward,
            turn_rewards={0: reward, 1: reward - 0.1, 2: reward + 0.05},
            policy_version=version,
        )
    record_turn(recorder, "m_live_crash", 0, valid=True, policy_version="v2", image=jpg)
    return root


def write_jsonl(path: Path, records) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def turn(match_id, step=0, **fields):
    return {"id": f"{match_id}:s{step}", "match_id": match_id, **fields}


def disk_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def test_load_returns_finalized_turns_deduplicated_by_id(tmp_path):
    write_jsonl(
        tmp_path / "sft_turns.jsonl",
        [turn("a", 0), turn("a", 1), turn("a", 0, dup=True), {"match_id": "b"}],
    )
    write_jsonl(tmp_path / "episodes_live" / "c.jsonl", [turn("c", 0)])
    turns, recovered = load_dataset_turns(tmp_path)
    assert turns == [turn("a", 0), turn("a", 1), {"match_id": "b"}]
    assert recovered == 0


def test_load_recovers_live_turns_of_unfinalized_matches_only(tmp_path):
    write_jsonl(tmp_path / "sft_turns.jsonl", [turn("a", 0)])
    write_jsonl(tmp_path / "episodes_live" / "a.jsonl", [turn("a", 9)])
    write_jsonl(
        tmp_path / "episodes_live" / "c.jsonl",
        [turn("c", 0, _response_id="r0"), turn("c", 0), turn("c", 1)],
    )
    (tmp_path / "episodes_live" / "notes.txt").write_text("{}", encoding="utf-8")
    turns, recovered = load_dataset_turns(tmp_path, include_incomplete=True)
    assert turns == [turn("a", 0), turn("c", 0), turn("c", 1)]
    assert recovered == 2


def test_load_of_a_missing_dataset_is_empty(tmp_path):
    for include_incomplete in (False, True):
        assert load_dataset_turns(
            tmp_path / "missing", include_incomplete=include_incomplete
        ) == ([], 0)


def test_stats_of_a_recorded_dataset(recorded):
    stats = compute_dataset_stats(recorded)
    assert stats == {
        "dataset_dir": str(recorded),
        "matches_total": 6,
        "matches_finalized": 6,
        "matches_incomplete": 1,
        "matches_with_placement": 6,
        "top4_count": 4,
        "top4_rate": round(4 / 6, 6),
        "total_turns": 18,
        "recovered_incomplete_turns": 0,
        "valid_actions_count": 16,
        "valid_action_rate": round(16 / 18, 6),
        "multimodal_turns_count": 12,
        "image_files_count": 13,
        "policy_version_distribution": {"v0": 3, "v1": 6, "v2": 9},
        "match_policy_version_distribution": {"v0": 1, "v1": 2, "v2": 3},
        "disk_size_bytes": disk_bytes(recorded),
        "disk_size_human": stats["disk_size_human"],
    }
    assert stats["disk_size_bytes"] > 0


def test_stats_with_incomplete_count_live_matches_and_turns(recorded):
    stats = compute_dataset_stats(recorded, include_incomplete=True)
    assert stats["matches_total"] == 7
    assert stats["matches_incomplete"] == 1
    assert stats["total_turns"] == 19
    assert stats["recovered_incomplete_turns"] == 1
    assert stats["multimodal_turns_count"] == 13
    assert stats["policy_version_distribution"] == {"v0": 3, "v1": 6, "v2": 10}


def test_stats_of_a_missing_dataset_are_zero(tmp_path):
    root = tmp_path / "missing"
    assert compute_dataset_stats(root, include_incomplete=True) == {
        "dataset_dir": str(root),
        "matches_total": 0,
        "matches_finalized": 0,
        "matches_incomplete": 0,
        "matches_with_placement": 0,
        "top4_count": 0,
        "top4_rate": 0.0,
        "total_turns": 0,
        "recovered_incomplete_turns": 0,
        "valid_actions_count": 0,
        "valid_action_rate": 0.0,
        "multimodal_turns_count": 0,
        "image_files_count": 0,
        "policy_version_distribution": {},
        "match_policy_version_distribution": {},
        "disk_size_bytes": 0,
        "disk_size_human": "0 B",
    }


def test_stats_top4_counts_flagged_or_placed_matches_with_a_placement(tmp_path):
    write_jsonl(
        tmp_path / "episodes.jsonl",
        [
            {"match_id": "a", "placement": 4},
            {"match_id": "b", "placement": 5},
            {"match_id": "c", "placement": 7, "is_top4": True},
            {"match_id": "d", "placement": None},
            {"match_id": "e"},
        ],
    )
    stats = compute_dataset_stats(tmp_path)
    assert stats["matches_finalized"] == 5
    assert stats["matches_with_placement"] == 3
    assert stats["top4_count"] == 2
    assert stats["top4_rate"] == round(2 / 3, 6)
    assert stats["match_policy_version_distribution"] == {"unknown": 5}


def test_stats_incomplete_excludes_matches_finalized_by_episode_or_placed_turn(
    tmp_path,
):
    write_jsonl(tmp_path / "episodes.jsonl", [{"match_id": "a", "placement": 1}])
    write_jsonl(tmp_path / "sft_turns.jsonl", [turn("b", 0, placement=3)])
    live = tmp_path / "episodes_live"
    write_jsonl(live / "a.jsonl", [turn("a", 0)])
    write_jsonl(live / "b.jsonl", [turn("b", 1)])
    write_jsonl(live / "c.jsonl", [turn("c", 0)])
    write_jsonl(live / "d.jsonl", [{"id": "x"}])
    write_jsonl(live / "e.jsonl", [])
    stats = compute_dataset_stats(tmp_path, include_incomplete=True)
    assert stats["matches_incomplete"] == 2
    assert stats["matches_total"] == 3


def test_stats_policy_versions_sort_numerically_then_by_name(tmp_path):
    versions = ["v10", "beta", "v2", None, "3", "V1", "alpha"]
    write_jsonl(
        tmp_path / "sft_turns.jsonl",
        [turn(f"m{i}", policy_version=v) for i, v in enumerate(versions)],
    )
    stats = compute_dataset_stats(tmp_path)
    assert list(stats["policy_version_distribution"]) == [
        "V1",
        "v2",
        "3",
        "v10",
        "alpha",
        "beta",
        "unknown",
    ]


def test_stats_count_only_image_files_under_images(tmp_path):
    for rel in ("images/a.jpg", "images/m/b.PNG", "images/m/c.webp", "images/d.txt"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"x")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "e.jpg").write_bytes(b"x")
    (tmp_path / "f.jpeg").write_bytes(b"x")
    stats = compute_dataset_stats(tmp_path)
    assert stats["image_files_count"] == 3
    assert stats["disk_size_bytes"] == 6


@pytest.mark.parametrize(
    ("size", "human"),
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1.00 KB"),
        (1536, "1.50 KB"),
        (3 * 1024 * 1024, "3.00 MB"),
    ],
)
def test_stats_disk_size_is_human_readable(tmp_path, size, human):
    (tmp_path / "blob").write_bytes(b"\0" * size)
    stats = compute_dataset_stats(tmp_path)
    assert stats["disk_size_bytes"] == size
    assert stats["disk_size_human"] == human


def test_stats_report_lists_every_metric(recorded):
    stats = compute_dataset_stats(recorded, include_incomplete=True)
    assert format_stats_report(stats).splitlines() == [
        f"Battlegrounds SFT Dataset Stats: {recorded}",
        "  Matches: 7 (finalized=6, incomplete_live=1)",
        "  Top-4:   4/6 (66.7%)",
        "  Turns:   19 (recovered_incomplete=1)",
        "  Valid actions: 17/19 (89.5%)",
        "  Images:  13 files on disk (13 multimodal turns)",
        f"  Disk size: {stats['disk_size_human']} ({stats['disk_size_bytes']} bytes)",
        "  Policy versions (turns): v0=3, v1=6, v2=10",
    ]


def test_stats_report_marks_missing_policy_versions(tmp_path):
    report = format_stats_report(compute_dataset_stats(tmp_path))
    assert report.splitlines()[-1] == "  Policy versions (turns): (none)"
    assert "  Top-4:   0/0 (0.0%)" in report.splitlines()


FILTER_TURNS = [
    {"id": 1, "valid_action": True, "placement": 1, "turn_reward": 0.9},
    {"id": 2, "valid_action": False, "placement": 2, "turn_reward": 0.5},
    {"id": 3, "valid_action": True, "placement": 5, "turn_reward": 0.4},
    {"id": 4, "valid_action": True, "placement": None, "turn_reward": 0.8},
    {"id": 5, "valid_action": True, "placement": 4, "turn_reward": None},
    {"id": 6, "valid_action": "yes", "placement": 4, "turn_reward": 0.25},
]


@pytest.mark.parametrize(
    ("kwargs", "kept"),
    [
        ({}, [1, 2, 3, 4, 5, 6]),
        ({"valid_only": True}, [1, 3, 4, 5]),
        ({"max_placement": 4}, [1, 2, 5, 6]),
        ({"max_placement": 1}, [1]),
        ({"min_reward": 0.25}, [1, 2, 3, 4, 6]),
        ({"min_reward": 0.9}, [1]),
        ({"valid_only": True, "max_placement": 4, "min_reward": 0.25}, [1]),
    ],
)
def test_filter_keeps_turns_meeting_every_requested_criterion(kwargs, kept):
    assert [t["id"] for t in filter_turns(FILTER_TURNS, **kwargs)] == kept


def test_filter_of_no_turns_is_empty():
    assert filter_turns([], valid_only=True, max_placement=4, min_reward=0.0) == []


@pytest.mark.parametrize("val_ratio", [-0.1, 1.0, 1.5])
def test_split_rejects_ratio_outside_unit_interval(val_ratio):
    with pytest.raises(ValueError, match="--val-ratio must be in"):
        split_turns_by_match([turn("a")], val_ratio=val_ratio)


def match_turns(count, per_match=2):
    return [turn(f"m{i:02d}", s) for i in range(count) for s in range(per_match)]


@pytest.mark.parametrize(
    ("turns", "val_ratio"),
    [
        (match_turns(3), 0.0),
        (match_turns(1, per_match=3), 0.5),
        ([], 0.5),
    ],
    ids=["zero_ratio", "single_match", "empty"],
)
def test_split_keeps_everything_in_train_without_a_val_ratio_or_matches(
    turns, val_ratio
):
    shuffled = list(reversed(turns))
    train, val = split_turns_by_match(shuffled, val_ratio=val_ratio)
    assert train == sorted(shuffled, key=lambda t: t["match_id"])
    assert val == []


@pytest.mark.parametrize(
    ("matches", "val_ratio", "val_matches"),
    [
        (4, 0.25, 1),
        (4, 0.01, 1),
        (4, 0.99, 3),
        (2, 0.5, 1),
        (10, 0.1, 1),
        (10, 0.3, 3),
        (10, 0.66, 7),
    ],
)
def test_split_is_match_level_with_at_least_one_match_per_side(
    matches, val_ratio, val_matches
):
    turns = match_turns(matches)
    train, val = split_turns_by_match(turns, val_ratio=val_ratio, seed=7)
    train_ids = {t["match_id"] for t in train}
    val_ids = {t["match_id"] for t in val}
    assert len(val_ids) == val_matches
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == {t["match_id"] for t in turns}
    assert sorted(train + val, key=lambda t: t["id"]) == sorted(
        turns, key=lambda t: t["id"]
    )
    for side in (train, val):
        assert side == sorted(side, key=lambda t: (t["match_id"], t["id"]))


def test_split_is_deterministic_per_seed():
    turns = match_turns(20)
    first = split_turns_by_match(turns, val_ratio=0.25, seed=3)
    assert split_turns_by_match(turns, val_ratio=0.25, seed=3) == first
    val_sets = {
        frozenset(
            t["match_id"]
            for t in split_turns_by_match(turns, val_ratio=0.25, seed=seed)[1]
        )
        for seed in range(8)
    }
    assert len(val_sets) > 1


def test_split_treats_each_turn_without_match_id_as_its_own_match():
    turns = [{"id": i} for i in range(4)]
    train, val = split_turns_by_match(turns, val_ratio=0.5, seed=1)
    assert len(train) == 2
    assert len(val) == 2
    assert sorted(t["id"] for t in train + val) == [0, 1, 2, 3]


META = {
    "id": "m1:t1:s0",
    "match_id": "m1",
    "turn": 1,
    "step_in_match": 0,
    "policy_version": "v3",
    "placement": 2,
    "is_top4": True,
    "turn_reward": 0.5,
    "match_final_reward": 0.7,
    "valid_action": True,
}


def recorded_turn(images=(), user="State", assistant="<action>0</action>"):
    user_content = (
        [{"type": "image", "image": img} for img in images]
        + [{"type": "text", "text": user}]
        if images
        else user
    )
    return {
        **META,
        "hero": "Millhouse",
        "raw_response": assistant,
        "images": list(images),
        "messages": [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant},
        ],
    }


@pytest.mark.parametrize(
    ("images", "expected_user"),
    [
        ((), "State"),
        (
            ("images/m1/a.jpg",),
            [
                {"type": "image", "image": "images/m1/a.jpg"},
                {"type": "text", "text": "State"},
            ],
        ),
        (
            ("a.jpg", "b.jpg"),
            [
                {"type": "image", "image": "a.jpg"},
                {"type": "image", "image": "b.jpg"},
                {"type": "text", "text": "State"},
            ],
        ),
    ],
)
def test_openai_format_puts_images_before_user_text(images, expected_user):
    assert format_turn_record(recorded_turn(images), fmt="openai") == {
        **META,
        "images": list(images),
        "messages": [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": expected_user},
            {"role": "assistant", "content": "<action>0</action>"},
        ],
    }


@pytest.mark.parametrize(
    ("images", "human"),
    [
        ((), "State"),
        (("a.jpg",), "<image>\nState"),
        (("a", "b"), "<image>\n" * 2 + "State"),
    ],
)
def test_sharegpt_format_prefixes_one_image_tag_per_image(images, human):
    assert format_turn_record(recorded_turn(images), fmt="sharegpt") == {
        **META,
        "system": "SYS",
        "images": list(images),
        "conversations": [
            {"from": "human", "value": human},
            {"from": "gpt", "value": "<action>0</action>"},
        ],
    }


@pytest.mark.parametrize("images", [(), ("a.jpg",), ("a.jpg", "b.jpg")])
def test_trl_format_uses_typed_content_blocks_with_image_placeholders(images):
    assert format_turn_record(recorded_turn(images), fmt="trl") == {
        **META,
        "images": list(images),
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "SYS"}]},
            {
                "role": "user",
                "content": [{"type": "image"} for _ in images]
                + [{"type": "text", "text": "State"}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "<action>0</action>"}],
            },
        ],
    }


@pytest.mark.parametrize("fmt", ["jsonl", "", "OpenAI"])
def test_unsupported_format_is_rejected(fmt):
    with pytest.raises(ValueError, match="Unsupported format"):
        format_turn_record(recorded_turn(), fmt=fmt)


def test_format_recovers_images_and_text_from_message_blocks():
    record = {
        "raw_response": "fallback",
        "images": [],
        "messages": [
            "garbage",
            {"role": "system", "content": "SYS"},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "x.jpg"},
                    "skip",
                    {"type": "text", "text": "line 1"},
                    {"type": "image"},
                    {"type": "text", "text": "line 2"},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "a"},
                    {"type": "image"},
                    {"type": "text", "text": "b"},
                ],
            },
        ],
    }
    row = format_turn_record(record, fmt="sharegpt")
    assert row["images"] == ["x.jpg"]
    assert row["conversations"] == [
        {"from": "human", "value": "<image>\nline 1\nline 2"},
        {"from": "gpt", "value": "a\nb"},
    ]
    assert row["system"] == "SYS"


def test_format_without_messages_falls_back_to_raw_response():
    row = format_turn_record({"raw_response": "<action>1</action>"}, fmt="openai")
    assert row["messages"] == [
        {"role": "system", "content": ""},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": "<action>1</action>"},
    ]
    assert row["images"] == []
    assert row["id"] is None


@pytest.mark.parametrize("fmt", ["openai", "trl"])
def test_dataset_info_for_openai_style_formats(fmt):
    entry = {
        "formatting": "openai",
        "columns": {"messages": "messages", "images": "images"},
    }
    assert build_dataset_info(fmt) == {
        "battlegrounds_sft_train": {"file_name": "train.jsonl", **entry},
        "battlegrounds_sft_val": {"file_name": "val.jsonl", **entry},
    }


def test_dataset_info_for_sharegpt_maps_columns_and_role_tags():
    entry = {
        "formatting": "sharegpt",
        "columns": {
            "messages": "conversations",
            "system": "system",
            "images": "images",
        },
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
        },
    }
    assert build_dataset_info("sharegpt") == {
        "battlegrounds_sft_train": {"file_name": "train.jsonl", **entry},
        "battlegrounds_sft_val": {"file_name": "val.jsonl", **entry},
    }


def test_export_filters_splits_by_match_and_writes_openai_files(recorded, tmp_path):
    out = tmp_path / "out" / "openai"
    summary = export_dataset(
        dataset_dir=recorded,
        output_dir=out,
        fmt="openai",
        max_placement=4,
        min_reward=0.25,
        valid_only=True,
        val_ratio=0.25,
        seed=123,
    )
    train = read_jsonl_records(out / "train.jsonl")
    val = read_jsonl_records(out / "val.jsonl")
    train_ids = {r["match_id"] for r in train}
    val_ids = {r["match_id"] for r in val}
    assert summary == {
        "dataset_dir": str(recorded),
        "output_dir": str(out),
        "format": "openai",
        "total_loaded_turns": 18,
        "recovered_incomplete_turns": 0,
        "filtered_turns": len(train) + len(val),
        "train_turns": len(train),
        "val_turns": len(val),
        "train_matches": len(train_ids),
        "val_matches": len(val_ids),
        "train_path": str(out / "train.jsonl"),
        "val_path": str(out / "val.jsonl"),
        "dataset_info_path": str(out / "dataset_info.json"),
    }
    assert train and val
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == {"m1", "m2", "m3", "m4"}
    for row in train + val:
        assert row["placement"] <= 4
        assert row["turn_reward"] >= 0.25
        assert row["valid_action"] is True
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        user = row["messages"][1]["content"]
        if row["images"]:
            assert user[0] == {"type": "image", "image": row["images"][0]}
            assert (recorded / row["images"][0]).is_file()
        else:
            assert isinstance(user, str)
    info = json.loads((out / "dataset_info.json").read_text("utf-8"))
    assert info == build_dataset_info("openai")
    assert sorted(p.name for p in out.iterdir()) == [
        "dataset_info.json",
        "train.jsonl",
        "val.jsonl",
    ]


def test_export_with_incomplete_includes_live_turns_in_sharegpt(recorded, tmp_path):
    out = tmp_path / "sharegpt"
    summary = export_dataset(
        dataset_dir=recorded,
        output_dir=out,
        fmt="sharegpt",
        include_incomplete=True,
        valid_only=True,
        val_ratio=0.2,
    )
    rows = read_jsonl_records(out / "train.jsonl") + read_jsonl_records(
        out / "val.jsonl"
    )
    assert summary["total_loaded_turns"] == 19
    assert summary["recovered_incomplete_turns"] == 1
    assert summary["filtered_turns"] == 17 == len(rows)
    assert any(r["match_id"] == "m_live_crash" for r in rows)
    with_image = next(r for r in rows if r["images"])
    assert with_image["system"] == "SYS_BG"
    assert with_image["conversations"][0]["value"].startswith("<image>\n")
    assert with_image["conversations"][1]["from"] == "gpt"
    without_image = next(r for r in rows if not r["images"])
    assert not without_image["conversations"][0]["value"].startswith("<image>")
    info = json.loads((out / "dataset_info.json").read_text("utf-8"))
    assert info == build_dataset_info("sharegpt")


def test_export_without_val_ratio_writes_an_empty_val_split(recorded, tmp_path):
    out = tmp_path / "trl"
    summary = export_dataset(
        dataset_dir=recorded, output_dir=out, fmt="trl", max_placement=4, val_ratio=0.0
    )
    rows = read_jsonl_records(out / "train.jsonl")
    assert (out / "val.jsonl").read_text(encoding="utf-8") == ""
    assert summary["val_turns"] == summary["val_matches"] == 0
    assert summary["train_turns"] == len(rows) == 12
    with_image = next(r for r in rows if r["images"])
    assert with_image["messages"][1]["content"][0] == {"type": "image"}
    assert with_image["messages"][1]["content"][1]["type"] == "text"


def test_export_replaces_previous_outputs(recorded, tmp_path):
    out = tmp_path / "out"
    export_dataset(dataset_dir=recorded, output_dir=out, val_ratio=0.0)
    summary = export_dataset(
        dataset_dir=recorded, output_dir=out, max_placement=1, val_ratio=0.0
    )
    rows = read_jsonl_records(out / "train.jsonl")
    assert summary["train_turns"] == len(rows) == 3
    assert {r["match_id"] for r in rows} == {"m1"}
    assert sorted(p.name for p in out.iterdir()) == [
        "dataset_info.json",
        "train.jsonl",
        "val.jsonl",
    ]


def test_export_of_an_empty_dataset_writes_empty_splits(tmp_path):
    out = tmp_path / "out"
    summary = export_dataset(dataset_dir=tmp_path / "missing", output_dir=out)
    assert summary["total_loaded_turns"] == summary["train_turns"] == 0
    assert (out / "train.jsonl").read_text(encoding="utf-8") == ""
    assert (out / "val.jsonl").read_text(encoding="utf-8") == ""


def test_export_rejects_invalid_val_ratio_before_writing(recorded, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="--val-ratio"):
        export_dataset(dataset_dir=recorded, output_dir=out, val_ratio=1.0)
    assert not out.exists()


def test_main_defaults_to_the_artifacts_dataset_and_export_defaults(
    recorded, tmp_path, monkeypatch, capsys
):
    default_dir = Path("artifacts/battlegrounds/sft_dataset")
    shutil.copytree(recorded, tmp_path / "cwd" / default_dir)
    monkeypatch.chdir(tmp_path / "cwd")
    assert main([]) == 0
    assert capsys.readouterr().out == (
        format_stats_report(compute_dataset_stats(default_dir)) + "\n"
    )
    assert main(["--output-dir", "via_main"]) == 0
    capsys.readouterr()
    export_dataset(dataset_dir=default_dir, output_dir="via_api")
    for name in ("train.jsonl", "val.jsonl", "dataset_info.json"):
        assert (Path("via_main") / name).read_text() == (
            Path("via_api") / name
        ).read_text()
    assert read_jsonl_records(Path("via_main") / "val.jsonl")


@pytest.mark.parametrize(
    "argv",
    [["--format", "csv"], ["--max-placement", "top4"], ["--val-ratio", "x"]],
)
def test_arg_parser_rejects_invalid_values(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        build_arg_parser().parse_args(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize("argv", [[], ["--stats"]])
def test_main_prints_stats_when_not_exporting(recorded, capsys, argv):
    assert main(["--dataset-dir", str(recorded), *argv]) == 0
    out = capsys.readouterr().out
    assert out == format_stats_report(compute_dataset_stats(recorded)) + "\n"
    assert "  Matches: 6 (finalized=6, incomplete_live=1)" in out
    assert "  Top-4:   4/6 (66.7%)" in out
    assert "  Policy versions (turns): v0=3, v1=6, v2=9" in out


def test_main_exports_and_prints_the_summary(recorded, tmp_path, capsys):
    out = tmp_path / "out"
    argv = [
        "--dataset-dir",
        str(recorded),
        "--include-incomplete",
        "--valid-only",
        "--max-placement",
        "4",
        "--min-reward",
        "0.25",
        "--format",
        "sharegpt",
        "--val-ratio",
        "0.2",
        "--seed",
        "5",
        "--output-dir",
        str(out),
    ]
    assert main(argv) == 0
    expected = export_dataset(
        dataset_dir=recorded,
        output_dir=tmp_path / "again",
        fmt="sharegpt",
        include_incomplete=True,
        valid_only=True,
        max_placement=4,
        min_reward=0.25,
        val_ratio=0.2,
        seed=5,
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["format"] == "sharegpt"
    for key in ("total_loaded_turns", "filtered_turns", "train_turns", "val_turns"):
        assert summary[key] == expected[key]
    assert (out / "train.jsonl").read_text() == (
        tmp_path / "again" / "train.jsonl"
    ).read_text()


def test_main_with_stats_and_output_prints_both(recorded, tmp_path, capsys):
    out = tmp_path / "out"
    argv = ["--dataset-dir", str(recorded), "--stats", "--output-dir", str(out)]
    assert main(argv) == 0
    printed = capsys.readouterr().out
    report = format_stats_report(compute_dataset_stats(recorded))
    assert printed.startswith(report + "\n")
    assert json.loads(printed[len(report) + 1 :])["output_dir"] == str(out)


def test_main_rejects_invalid_val_ratio(recorded, tmp_path):
    argv = ["--dataset-dir", str(recorded), "--output-dir", str(tmp_path / "o")]
    with pytest.raises(ValueError, match="--val-ratio"):
        main([*argv, "--val-ratio", "1.0"])


def test_script_runs_as_a_process(recorded, tmp_path):
    out = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/export_bg_sft_dataset.py",
            "--dataset-dir",
            str(recorded),
            "--format",
            "trl",
            "--output-dir",
            str(out),
        ],
        cwd=PROJECT_ROOT,
        env={**os.environ},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["format"] == "trl"
    assert summary["train_turns"] + summary["val_turns"] == 18
    assert (out / "dataset_info.json").is_file()
