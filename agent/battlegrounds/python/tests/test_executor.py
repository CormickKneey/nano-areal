from __future__ import annotations

import asyncio
import base64
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import (
    FakeAppKit,
    JsonHTTPServer,
    MockQuartz,
    SubprocessRecorder,
    hs_window,
    image_bytes,
)

from skydive.duplex import (
    BATTLEGROUNDS_MENU_COORDS,
    BG_LOBBY_PLAY_COORDS,
    SAFE_BACK_COORDS,
)
from skydive.executor import (
    BOARD_REFERENCE_ASPECT,
    UI_REFERENCE_ASPECT,
    BoardGeometry,
    CapturedFrame,
    DryRunExecutor,
    ExecutorCommand,
    LocalMacExecutor,
    Point,
    VMHttpExecutor,
    VMRemoteExecutor,
    action_to_commands,
    activate_hearthstone_app,
    bezier_path,
    check_accessibility_trusted,
    check_screen_recording_ready,
    clamp01,
    create_executor,
    detect_hearthstone_window_bounds,
    detect_hearthstone_window_info,
    get_frontmost_app_name,
    is_local_vm_url,
    make_synthetic_jpeg_frame,
    normalize_overlay,
    normalize_overlay_coords,
    normalized_to_pixel,
    project_reference_coords,
)
from skydive.power_log import (
    BattlegroundsState,
    DiscoverOption,
    HandCardState,
    MinionState,
    TimewarpedOffer,
)
from skydive.state_prompt import LegalAction, generate_legal_actions

HS_WIN = hs_window(288.0, 147.0, 1428.0, 991.0, number=777)
HS_GEOMETRY = {"width": 1428.0, "height": 963.0, "offset_x": 288.0, "offset_y": 175.0}


def projected_x(x_px: float, geom: BoardGeometry) -> float:
    x_ref = x_px / 1280.0
    return 0.5 + (x_ref - 0.5) * (geom.ref_aspect / (geom.width / geom.height))


def recruit_state() -> BattlegroundsState:
    return BattlegroundsState(
        turn=1,
        phase="recruiting",
        gold=6,
        tavern_tier=1,
        upgrade_cost=5,
        shop=[MinionState(1, "CFM_315", "Alleycat", 1, 1, 1, 1, cost=3)],
        board=[MinionState(2, "BGS_115", "Sellemental", 1, 2, 2, 2)],
        hand=[HandCardState(3, "BGS_028", "Deck Swabbie", 1, "MINION", 0, 2, 2)],
    )


def timewarped_state(count: int = 5) -> BattlegroundsState:
    return BattlegroundsState(
        turn=9,
        phase="recruiting",
        is_timewarped_shop=True,
        chronum_left=2,
        chronum_max=2,
        timewarped_cards=[
            TimewarpedOffer(6000 + i, f"BG34_T_{i}", f"TW {i}", i, "MINION", 1, 5, 5)
            for i in range(count)
        ],
    )


def end_turn_action() -> LegalAction:
    state = BattlegroundsState(turn=1, phase="recruiting", gold=0, tavern_tier=1)
    return next(a for a in generate_legal_actions(state) if a.action_type == "END_TURN")


def buy_action() -> tuple[LegalAction, BattlegroundsState]:
    state = recruit_state()
    action = next(a for a in generate_legal_actions(state) if a.action_type == "BUY")
    return action, state


def test_point_and_captured_frame_value_types():
    assert Point(1.5, 2.5).as_tuple() == (1.5, 2.5)
    frame = CapturedFrame(jpeg_bytes=b"\xff\xd8abc", width=4, height=3, timestamp=0)
    assert frame.data_url == "data:image/jpeg;base64," + base64.b64encode(
        b"\xff\xd8abc"
    ).decode("ascii")
    assert frame.window_bounds is None and frame.latency_ms == 0.0


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-0.5, 0.0),
        (0.0, 0.0),
        (0.3, 0.3),
        (1.0, 1.0),
        (1.7, 1.0),
        (math.nan, 0.0),
        (math.inf, 0.0),
        (-math.inf, 0.0),
    ],
)
def test_clamp01_clamps_and_maps_non_finite_to_zero(value, expected):
    assert clamp01(value) == expected


@pytest.mark.parametrize(
    ("args", "kwargs", "expected"),
    [
        ((math.nan, 0.4, BoardGeometry(1440, 900)), {}, (0.5, 0.5)),
        ((0.3, math.inf, None), {}, (0.5, 0.5)),
        ((0.3, 0.4, None), {}, (0.3, 0.4)),
        ((1.2, -0.1, None), {}, (0.99, 0.01)),
        ((0.3, 0.4, BoardGeometry(0, 900)), {}, (0.3, 0.4)),
        ((0.3, 0.4, BoardGeometry(1440, -5)), {}, (0.3, 0.4)),
        ((0.3, 0.4, BoardGeometry(1920, 1080)), {}, (0.3, 0.4)),
        ((0.3, 0.4, BoardGeometry(1440, 900)), {}, (0.2778, 0.4)),
        ((0.3, 0.4, BoardGeometry(1440, 900)), {"ref_aspect": 1.6}, (0.3, 0.4)),
        ((0.3, 0.4, BoardGeometry(1440, 900)), {"ref_aspect": 0.0}, (0.3, 0.4)),
        ((0.0, 1.0, None), {"min_coord": 0.0, "max_coord": 1.0}, (0.0, 1.0)),
        ((0.123456, 0.654321, None), {"round_digits": 2}, (0.12, 0.65)),
    ],
)
def test_project_reference_coords_contract(args, kwargs, expected):
    assert project_reference_coords(*args, **kwargs) == expected


def test_project_reference_coords_unrounded_formula():
    geom = BoardGeometry(1440, 900)
    x, y = project_reference_coords(0.3, 0.4, geom, round_digits=None)
    assert x == 0.5 + (0.3 - 0.5) * (UI_REFERENCE_ASPECT / 1.6)
    assert y == 0.4


@pytest.mark.parametrize(
    "geom",
    [
        BoardGeometry(1920.0, 933.0),
        BoardGeometry(1920.0, 1080.0),
        BoardGeometry(1440.0, 900.0),
        BoardGeometry(1428.0, 963.0),
    ],
)
def test_project_reference_coords_keeps_center_column_fixed(geom):
    assert project_reference_coords(*BATTLEGROUNDS_MENU_COORDS, geom) == (0.5, 0.375)


def test_project_reference_coords_lands_lobby_play_in_live_button_bbox():
    geom_live = BoardGeometry(1920.0, 933.0)
    p_live = project_reference_coords(*BG_LOBBY_PLAY_COORDS, geom_live)
    assert 0.6800 <= p_live[0] <= 0.7612
    assert 0.7111 <= p_live[1] <= 0.8800
    assert abs(p_live[0] - 0.7206) < 0.002
    assert abs(p_live[1] - 0.7956) < 0.002
    px_live = normalized_to_pixel(p_live[0], p_live[1], geom_live)
    assert 1305.0 <= px_live.x <= 1461.0
    assert 663.0 <= px_live.y <= 821.0

    p_1080 = project_reference_coords(*BG_LOBBY_PLAY_COORDS, BoardGeometry(1920, 1080))
    assert p_1080 == BG_LOBBY_PLAY_COORDS
    p_1440 = project_reference_coords(*BG_LOBBY_PLAY_COORDS, BoardGeometry(1440, 900))
    assert p_1440 == (
        round(0.5 + (BG_LOBBY_PLAY_COORDS[0] - 0.5) * (UI_REFERENCE_ASPECT / 1.6), 4),
        BG_LOBBY_PLAY_COORDS[1],
    )
    assert p_1440[0] > p_1080[0] > p_live[0]
    p_1428 = project_reference_coords(*BG_LOBBY_PLAY_COORDS, BoardGeometry(1428, 963))
    assert abs(p_1428[0] - 0.8057) < 0.002


def test_project_reference_coords_clamps_narrow_window_to_max():
    narrow = project_reference_coords(*SAFE_BACK_COORDS, BoardGeometry(500.0, 1000.0))
    assert narrow[0] == 0.99


@pytest.mark.parametrize(
    ("cmd", "geom", "expected"),
    [
        (
            ExecutorCommand("drag", 640.0, 360.0, 1280.0, 720.0),
            BoardGeometry(1280, 720),
            {
                "x1": 0.5,
                "y1": 0.5,
                "x2": 1.0,
                "y2": 1.0,
                "box": [0.45, 0.41, 0.1, 0.18],
            },
        ),
        (
            ExecutorCommand("click", 0.0, 0.0),
            BoardGeometry(1280, 720),
            {"x1": 0.0, "y1": 0.0, "x2": 0.0, "y2": 0.0, "box": [0.0, 0.0, 0.08, 0.1]},
        ),
        (
            ExecutorCommand("click", 1280.0, 720.0),
            BoardGeometry(1280, 720),
            {
                "x1": 1.0,
                "y1": 1.0,
                "x2": 1.0,
                "y2": 1.0,
                "box": [0.96, 0.95, 0.04, 0.05],
            },
        ),
        (
            ExecutorCommand("click", 600.0, 300.0),
            BoardGeometry(1000, 500, 100, 50),
            {
                "x1": 0.5,
                "y1": 0.5,
                "x2": 0.5,
                "y2": 0.5,
                "box": [0.46, 0.45, 0.08, 0.1],
            },
        ),
        (
            ExecutorCommand("click", -500.0, 5000.0),
            BoardGeometry(1280, 720),
            {
                "x1": 0.0,
                "y1": 1.0,
                "x2": 0.0,
                "y2": 1.0,
                "box": [0.0, 0.95, 0.08, 0.05],
            },
        ),
    ],
)
def test_normalize_overlay_maps_pixels_to_unit_square(cmd, geom, expected):
    overlay = normalize_overlay(cmd, geom, timestamp="t0")
    assert overlay == {
        "kind": cmd.kind,
        **expected,
        "label": "",
        "interrupted": False,
        "timestamp": "t0",
    }


def test_normalize_overlay_label_interrupt_and_timestamp_defaults():
    geom = BoardGeometry()
    cmd = ExecutorCommand("click", 10.0, 10.0, description="END_TURN")
    described = normalize_overlay(cmd, geom, interrupted=True)
    assert described["label"] == "END_TURN"
    assert described["interrupted"] is True
    assert isinstance(described["timestamp"], str) and "T" in described["timestamp"]
    assert normalize_overlay(cmd, geom, label="override")["label"] == "override"
    direct = normalize_overlay_coords(
        "drag", 0.0, 0.0, None, None, geom, label="x", timestamp="t"
    )
    assert (direct["x2"], direct["y2"]) == (direct["x1"], direct["y1"])
    assert direct["box"] == [0.0, 0.0, 0.1, 0.18]


@pytest.mark.parametrize(
    ("nx", "ny", "expected"),
    [
        (0.5, 0.25, Point(600.0, 175.0)),
        (0.0, 0.0, Point(100.0, 50.0)),
        (1.5, -1.0, Point(1100.0, 50.0)),
        (math.nan, 1.0, Point(100.0, 550.0)),
        (1 / 3, 2 / 3, Point(433.33, 383.33)),
    ],
)
def test_normalized_to_pixel_offsets_clamps_and_rounds(nx, ny, expected):
    assert normalized_to_pixel(nx, ny, BoardGeometry(1000, 500, 100, 50)) == expected


def test_make_synthetic_jpeg_frame_is_deterministic_jpeg_per_step():
    import io

    from PIL import Image

    frame0 = make_synthetic_jpeg_frame(width=64, height=36, step=0)
    assert frame0.startswith(b"\xff\xd8")
    assert frame0 == make_synthetic_jpeg_frame(width=64, height=36, step=0)
    assert frame0 != make_synthetic_jpeg_frame(width=64, height=36, step=1)
    with Image.open(io.BytesIO(frame0)) as img:
        assert img.size == (64, 36)
    with Image.open(io.BytesIO(make_synthetic_jpeg_frame(width=2, height=0))) as img:
        assert img.size == (16, 16)


def test_board_geometry_to_dict_and_aspect_ratio_fallback():
    geom = BoardGeometry()
    assert geom.to_dict() == {
        "width": 1280.0,
        "height": 720.0,
        "offset_x": 0.0,
        "offset_y": 0.0,
    }
    assert geom.ref_aspect == BOARD_REFERENCE_ASPECT
    assert geom.aspect_ratio == pytest.approx(16 / 9)
    assert BoardGeometry(100, 0).aspect_ratio == BOARD_REFERENCE_ASPECT
    assert BoardGeometry(ref_aspect=2.0).ref_aspect == 2.0


def test_board_geometry_board_and_hand_slots_are_centered_and_ordered():
    geom = BoardGeometry(1280, 720)
    assert geom.board_slot(0, 1) == Point(640.0, 400.0)
    for count in range(2, 8):
        left = geom.board_slot(0, count)
        right = geom.board_slot(count - 1, count)
        assert abs((left.x + right.x) / 2.0 - 640.0) < 1e-6
        assert left.x < right.x
        assert left.y == right.y == 400.0
    for count in range(2, 11):
        xs = [geom.hand_slot(i, count).x for i in range(count)]
        assert xs == sorted(xs)
        assert len(set(xs)) == count
    assert geom.board_slot(99, 3) == geom.board_slot(2, 3)
    assert geom.board_slot(-4, 3) == geom.board_slot(0, 3)


@pytest.mark.parametrize(
    ("method", "count", "spacing_px", "y_px"),
    [
        ("shop_slot", 6, 105.0, 263.0),
        ("shop_slot", 7, 95.0, 263.0),
        ("timewarped_slot", 5, 105.0, 262.8),
        ("timewarped_slot", 7, 95.0, 262.8),
        ("board_slot", 6, 108.0, 400.0),
        ("board_slot", 7, 96.0, 400.0),
        ("discover_slot", 2, 260.0, 360.0),
        ("discover_slot", 3, 240.0, 360.0),
        ("discover_slot", 4, 195.0, 360.0),
        ("discover_slot", 5, 165.0, 360.0),
        ("discover_slot", 8, 820.0 / 7, 360.0),
    ],
)
def test_board_geometry_slot_rows_spacing_on_reference_aspect(
    method, count, spacing_px, y_px
):
    geom = BoardGeometry(1440.0, 900.0)
    pts = [getattr(geom, method)(i, count) for i in range(count)]
    sx = 1440.0 / 1280.0
    for a, b in zip(pts, pts[1:]):
        assert b.x - a.x == pytest.approx(spacing_px * sx, abs=0.02)
    assert (pts[0].x + pts[-1].x) / 2.0 == pytest.approx(720.0, abs=0.02)
    assert all(p.y == pytest.approx(y_px * 900.0 / 720.0, abs=0.01) for p in pts)


@pytest.mark.parametrize(
    ("insert_pos", "current", "expected_x_px"),
    [
        (1, 0, 640.0),
        (5, 0, 640.0),
        (1, 1, 640.0 - 110.0 * 0.55),
        (2, 1, 640.0 + 110.0 * 0.55),
        (2, 3, 640.0 - 110.0 + 0.5 * 110.0),
        (1, 7, 346.0 - 98.0 * 0.55),
        (4, 7, 346.0 + 2.5 * 98.0),
        (8, 7, 346.0 + 6 * 98.0 + 98.0 * 0.55),
        (20, 9, 346.0 + 6 * 98.0 + 98.0 * 0.55),
    ],
)
def test_board_geometry_board_drop_slot_positions(insert_pos, current, expected_x_px):
    geom = BoardGeometry(1440.0, 900.0)
    pt = geom.board_drop_slot(insert_pos, current)
    assert pt.x == pytest.approx(expected_x_px * 1440.0 / 1280.0, abs=0.01)
    assert pt.y == pytest.approx(403.2 * 900.0 / 720.0, abs=0.01)


@pytest.mark.parametrize(("w", "h"), [(1920.0, 1200.0), (1440.0, 900.0)])
def test_board_geometry_calibrated_buttons_on_16_10(w, h):
    geom = BoardGeometry(w, h)
    up = geom.upgrade_button()
    ref = geom.refresh_button()
    frz = geom.freeze_button()
    hp = geom.hero_power_button()
    end = geom.end_turn_button()
    assert abs(up.x / w - 0.400) < 0.005
    assert abs(up.y / h - 0.182) < 0.008
    assert 0.375 <= up.x / w <= 0.425
    assert abs(ref.x / w - 0.597) < 0.006
    assert abs(ref.y / h - 0.182) < 0.008
    assert abs(frz.x / w - 0.658) < 0.006
    assert abs(frz.y / h - 0.164) < 0.010
    assert abs(hp.x / w - 0.591) < 0.006
    assert abs(hp.y / h - 0.803) < 0.008
    assert abs(end.x / w - 0.842) < 0.006
    assert abs(end.y / h - 0.457) < 0.008

    tw_pts = [geom.timewarped_slot(i, 5) for i in range(5)]
    assert abs(tw_pts[2].x / w - 0.500) < 1e-4
    assert abs((tw_pts[0].x + tw_pts[4].x) / (2.0 * w) - 0.500) < 1e-4
    for pt in tw_pts:
        assert abs(pt.y / h - 0.365) < 0.005
    for i in range(4):
        assert abs((tw_pts[i + 1].x - tw_pts[i].x) / w - 0.082) < 0.003


@pytest.mark.parametrize(
    ("fn_name", "ref_x", "ref_y"),
    [
        ("upgrade_button", 512.0, 131.0),
        ("refresh_button", 764.0, 131.0),
        ("freeze_button", 842.0, 118.0),
        ("hero_power_button", 756.0, 578.0),
        ("end_turn_button", 1078.0, 329.0),
        ("bob_sell_zone", 640.0, 140.0),
        ("hand_buy_drop_zone", 640.0, 554.4),
        ("spell_cast_zone", 640.0, 360.0),
        ("hero_confirm_button", 640.0, 554.0),
    ],
)
@pytest.mark.parametrize(
    "geom",
    [
        BoardGeometry(1280.0, 720.0),
        BoardGeometry(1920.0, 933.0),
        BoardGeometry(1920.0, 1080.0),
        BoardGeometry(1440.0, 900.0, 40.0, 28.0),
    ],
)
def test_board_geometry_buttons_project_from_16_10_reference(
    geom, fn_name, ref_x, ref_y
):
    pt = getattr(geom, fn_name)()
    assert (pt.x - geom.offset_x) / geom.width == pytest.approx(
        projected_x(ref_x, geom), abs=1e-4
    )
    assert (pt.y - geom.offset_y) / geom.height == pytest.approx(
        ref_y / 720.0, abs=1e-4
    )


def test_board_geometry_wide_window_pulls_end_turn_inward():
    assert BoardGeometry(1920.0, 933.0).end_turn_button().x / 1920.0 < 0.78
    geom_16_9 = BoardGeometry(1280.0, 720.0)
    assert abs(geom_16_9.upgrade_button().x / 1280.0 - 0.410) < 0.003
    assert abs(geom_16_9.refresh_button().x / 1280.0 - 0.587) < 0.003
    assert abs(geom_16_9.freeze_button().x / 1280.0 - 0.642) < 0.003
    assert abs(geom_16_9.hero_power_button().x / 1280.0 - 0.582) < 0.003
    assert abs(geom_16_9.end_turn_button().x / 1280.0 - 0.808) < 0.003


@pytest.mark.parametrize("steps", [-1, 0, 1])
def test_bezier_path_degenerate_steps_is_straight_segment(steps):
    p0, p1 = Point(1.0, 2.0), Point(3.0, 4.0)
    assert bezier_path(p0, p1, steps=steps) == [p0, p1]


@pytest.mark.parametrize("steps", [2, 16, 18])
def test_bezier_path_endpoints_length_and_rounding(steps):
    p0, p1 = Point(400.0, 265.0), Point(640.0, 620.0)
    pts = bezier_path(p0, p1, steps=steps, rng=random.Random(7))
    assert len(pts) == steps + 1
    assert pts[0] == p0 and pts[-1] == p1
    assert all(round(p.x, 2) == p.x and round(p.y, 2) == p.y for p in pts)
    assert pts == bezier_path(p0, p1, steps=steps, rng=random.Random(7))


def test_action_to_commands_every_legal_action_is_one_in_bounds_command():
    geom = BoardGeometry(1280, 720)
    state = recruit_state()
    actions = generate_legal_actions(state)
    assert {a.action_type for a in actions} >= {
        "BUY",
        "PLAY",
        "SELL",
        "UPGRADE",
        "REFRESH",
        "FREEZE",
        "END_TURN",
    }
    for action in actions:
        cmds = action_to_commands(action, state, geom)
        assert len(cmds) == 1
        assert 0 <= cmds[0].x1 <= 1280
        assert 0 <= cmds[0].y1 <= 720
        assert cmds[0].description == action.label


@pytest.mark.parametrize(
    ("action_type", "params", "src", "dst"),
    [
        ("BUY", {"shop_index": 1, "shop_count": 3}, ("shop_slot", 1, 3), "hand_buy"),
        (
            "BUY",
            {"shop_index": 2, "shop_count": 5, "timewarped": True},
            ("timewarped_slot", 2, 5),
            "hand_buy",
        ),
        (
            "BUY_TIMEWARPED",
            {"shop_index": 0, "shop_count": 4},
            ("timewarped_slot", 0, 4),
            "hand_buy",
        ),
        (
            "SELL",
            {"board_index": 1, "board_count": 2},
            ("board_slot", 1, 2),
            "bob_sell",
        ),
        (
            "PLAY",
            {"hand_index": 0, "hand_count": 2, "board_count": 3, "card_type": "MINION"},
            ("hand_slot", 0, 2),
            ("board_drop_slot", 4, 3),
        ),
        (
            "PLAY",
            {
                "hand_index": 0,
                "hand_count": 1,
                "board_count": 2,
                "board_pos": 1,
                "card_type": "MINION",
            },
            ("hand_slot", 0, 1),
            ("board_drop_slot", 1, 2),
        ),
        (
            "PLAY",
            {
                "hand_index": 1,
                "hand_count": 2,
                "board_count": 3,
                "target_board_index": 2,
                "card_type": "SPELL",
            },
            ("hand_slot", 1, 2),
            ("board_slot", 2, 3),
        ),
        (
            "PLAY",
            {"hand_index": 0, "hand_count": 1, "board_count": 0, "card_type": "SPELL"},
            ("hand_slot", 0, 1),
            "spell_cast",
        ),
        (
            "REORDER",
            {"from_index": 0, "to_index": 1, "board_count": 3},
            ("board_slot", 0, 3),
            ("board_slot", 1, 3),
        ),
    ],
)
def test_action_to_commands_drag_actions(action_type, params, src, dst):
    geom = BoardGeometry(1920.0, 933.0)
    zones = {
        "hand_buy": geom.hand_buy_drop_zone,
        "bob_sell": geom.bob_sell_zone,
        "spell_cast": geom.spell_cast_zone,
    }
    action = LegalAction(0, action_type, "label", params)
    cmds = action_to_commands(action, BattlegroundsState(), geom)
    expected_src = getattr(geom, src[0])(*src[1:])
    expected_dst = (
        zones[dst]() if isinstance(dst, str) else getattr(geom, dst[0])(*dst[1:])
    )
    assert cmds == [
        ExecutorCommand(
            "drag",
            expected_src.x,
            expected_src.y,
            expected_dst.x,
            expected_dst.y,
            380,
            "label",
        )
    ]


@pytest.mark.parametrize(
    ("action_type", "button"),
    [
        ("UPGRADE", "upgrade_button"),
        ("REFRESH", "refresh_button"),
        ("FREEZE", "freeze_button"),
        ("HERO_POWER", "hero_power_button"),
        ("END_TURN", "end_turn_button"),
    ],
)
def test_action_to_commands_button_actions_click(action_type, button):
    geom = BoardGeometry(1440.0, 900.0, 10.0, 20.0)
    action = LegalAction(3, action_type, "lbl", {})
    pt = getattr(geom, button)()
    assert action_to_commands(action, BattlegroundsState(), geom) == [
        ExecutorCommand("click", pt.x, pt.y, description="lbl")
    ]


def test_action_to_commands_defaults_to_reference_geometry():
    action = LegalAction(0, "END_TURN", "e", {})
    pt = BoardGeometry().end_turn_button()
    cmd = action_to_commands(action, BattlegroundsState())[0]
    assert (cmd.x1, cmd.y1) == (pt.x, pt.y)


def test_action_to_commands_discover_clicks_option():
    state = BattlegroundsState(
        phase="recruiting",
        discover_options=[
            DiscoverOption(1, "A", "A", 0, "MINION"),
            DiscoverOption(2, "B", "B", 1, "MINION"),
            DiscoverOption(3, "C", "C", 2, "MINION"),
        ],
    )
    geom = BoardGeometry()
    actions = generate_legal_actions(state)
    assert [a.action_type for a in actions] == ["DISCOVER"] * 3
    for i, action in enumerate(actions):
        pt = geom.discover_slot(i, 3)
        assert action_to_commands(action, state, geom) == [
            ExecutorCommand("click", pt.x, pt.y, description=action.label)
        ]


def test_action_to_commands_hero_select_adds_confirm_click():
    hero_state = BattlegroundsState(
        turn=0,
        phase="hero_select",
        discover_options=[
            DiscoverOption(101, "TB_BaconShop_HERO_22", "The Lich King", 0, "HERO"),
            DiscoverOption(102, "TB_BaconShop_HERO_16", "A. F. Kay", 1, "HERO"),
        ],
    )
    hero_actions = generate_legal_actions(hero_state)
    cmds = action_to_commands(hero_actions[0], hero_state, BoardGeometry())
    assert [c.kind for c in cmds] == ["click", "click"]
    assert cmds[1].x1 == pytest.approx(640.0)
    assert cmds[1].y1 == pytest.approx(554.0)
    assert "Confirm" in cmds[1].description


def test_action_to_commands_timewarped_offers_are_centered_row():
    tw_state = timewarped_state()
    actions = generate_legal_actions(tw_state)
    assert len(actions) == 5
    assert all(a.action_type == "BUY_TIMEWARPED" for a in actions)

    geom_1920 = BoardGeometry(1920.0, 1200.0)
    cmd = action_to_commands(actions[0], tw_state, geom_1920)[0]
    src = geom_1920.timewarped_slot(0, 5)
    dst = geom_1920.hand_buy_drop_zone()
    assert (cmd.kind, cmd.x1, cmd.y1, cmd.x2, cmd.y2) == (
        "drag",
        src.x,
        src.y,
        dst.x,
        dst.y,
    )

    geom_live = BoardGeometry(1920.0, 933.0)
    c0, c2, c4 = (
        action_to_commands(actions[i], tw_state, geom_live)[0] for i in (0, 2, 4)
    )
    assert abs(c2.x1 / 1920.0 - 0.5) < 1e-3
    assert abs((c0.x1 + c4.x1) / (2.0 * 1920.0) - 0.5) < 1e-3
    assert abs((c4.x1 - c0.x1) / (4.0 * 1920.0) - 0.0638) < 0.002


def test_action_to_commands_rejects_unsupported_action():
    with pytest.raises(ValueError, match="Unsupported action_type"):
        action_to_commands(LegalAction(0, "WAIT", "w", {}), BattlegroundsState())


@pytest.mark.parametrize(
    "bounds",
    [
        None,
        [1, 2, 3, 4],
        {"width": 100.0, "height": 100.0, "offset_x": 0.0},
        {"width": "wide", "height": 100.0, "offset_x": 0.0, "offset_y": 0.0},
        {"width": math.inf, "height": 100.0, "offset_x": 0.0, "offset_y": 0.0},
        {"width": 100.0, "height": 100.0, "offset_x": math.nan, "offset_y": 0.0},
        {"width": 0.0, "height": 100.0, "offset_x": 0.0, "offset_y": 0.0},
        {"width": 100.0, "height": -1.0, "offset_x": 0.0, "offset_y": 0.0},
    ],
)
def test_update_geometry_from_bounds_rejects_invalid_bounds(bounds):
    ex = DryRunExecutor(geometry=BoardGeometry(1600, 900, 5, 6))
    assert ex.update_geometry_from_bounds(bounds) is False
    assert ex.geometry.to_dict() == {
        "width": 1600.0,
        "height": 900.0,
        "offset_x": 5.0,
        "offset_y": 6.0,
    }


def test_update_geometry_from_bounds_accepts_numeric_strings_and_keeps_ref_aspect():
    ex = DryRunExecutor(geometry=BoardGeometry(ref_aspect=1.5))
    assert ex.update_geometry_from_bounds(
        {"width": "1440", "height": 900, "offset_x": 40, "offset_y": "28"}
    )
    assert ex.geometry.to_dict() == {
        "width": 1440.0,
        "height": 900.0,
        "offset_x": 40.0,
        "offset_y": 28.0,
    }
    assert ex.geometry.ref_aspect == 1.5


def test_dry_run_executor_records_simulated_commands():
    async def run():
        ex = DryRunExecutor()
        click = await ex.click(640.0, 360.0)
        drag = await ex.drag(0.0, 0.0, 1280.0, 720.0, duration_ms=99)
        health = await ex.health()
        launched = await ex.launch_hearthstone(force_restart=True)
        relaunched = await ex.launch_hearthstone()
        shot = await ex.screenshot()
        await ex.aclose()
        return ex, click, drag, health, launched and relaunched, shot

    ex, click, drag, health, launched, shot = asyncio.run(run())
    assert ex.history == [
        ExecutorCommand("click", 640.0, 360.0),
        ExecutorCommand("drag", 0.0, 0.0, 1280.0, 720.0, 99),
    ]
    for res in (click, drag):
        assert res.ok and res.mode == "dry-run" and not res.interrupted
        assert res.detail["simulated"] is True
        assert res.latency_ms >= 0.1
    assert click.detail["normalized_overlay"]["x1"] == 0.5
    assert drag.detail["normalized_overlay"]["x2"] == 1.0
    assert health == {
        "ok": True,
        "mode": "dry-run",
        "backend": "dry-run",
        "executed_commands": 2,
        "interrupt_count": 0,
    }
    assert launched is True
    assert ex.launch_history == [True, False]
    assert shot.startswith(b"\x89PNG")


def test_dry_run_executor_interrupt_cancels_simulated_delay():
    async def run():
        ex = DryRunExecutor(simulated_action_delay_s=5.0)
        task = asyncio.create_task(ex.click(1.0, 2.0))
        await asyncio.sleep(0.05)
        info = await ex.interrupt()
        res = await asyncio.wait_for(task, timeout=2.0)
        idle_info = await ex.interrupt()
        return ex, info, res, idle_info

    ex, info, res, idle_info = asyncio.run(run())
    assert info == {
        "ok": True,
        "interrupted": True,
        "was_active": True,
        "interrupt_count": 1,
    }
    assert res.ok and res.interrupted is True
    assert res.detail["normalized_overlay"]["interrupted"] is True
    assert idle_info["was_active"] is False and idle_info["interrupt_count"] == 2
    assert ex.interrupt_count == 2


def test_dry_run_executor_capture_frame_uses_provider_or_synthetic_frames():
    calls = []

    def provider(w, h, q, step):
        calls.append((w, h, q, step))
        return b"frame-%d" % step

    async def run(ex):
        return [await ex.capture_frame(32, 18, 55) for _ in range(2)]

    provided = asyncio.run(run(DryRunExecutor(frame_provider=provider)))
    assert [f.jpeg_bytes for f in provided] == [b"frame-0", b"frame-1"]
    assert calls == [(32, 18, 55, 0), (32, 18, 55, 1)]
    geom = BoardGeometry(1000, 500, 3, 4)
    synthetic = asyncio.run(run(DryRunExecutor(geometry=geom)))
    assert synthetic[0].jpeg_bytes == make_synthetic_jpeg_frame(32, 18, 55, 0)
    assert synthetic[1].jpeg_bytes == make_synthetic_jpeg_frame(32, 18, 55, 1)
    assert all(f.window_bounds == geom.to_dict() for f in synthetic)
    assert (synthetic[0].width, synthetic[0].height) == (32, 18)


def test_execute_action_drag_adds_labeled_overlay():
    action, state = buy_action()
    ex = DryRunExecutor()
    res = asyncio.run(ex.execute_action(action, state))
    assert res.ok and res.mode == "dry-run"
    assert [c.kind for c in ex.history] == ["drag"]
    assert res.commands == action_to_commands(action, state, ex.geometry)
    assert res.detail["normalized_overlay"]["kind"] == "drag"


def test_execute_action_pickup_drop_turns_drag_into_two_clicks():
    tw_state = timewarped_state()
    action = generate_legal_actions(tw_state)[0]
    geom = BoardGeometry(1920.0, 1200.0)
    ex = DryRunExecutor(geometry=geom)
    ex.click_pickup_drop = True
    ex.pickup_drop_delay_s = 0.0
    res = asyncio.run(ex.execute_action(action, tw_state))
    src = geom.timewarped_slot(0, 5)
    dst = geom.hand_buy_drop_zone()
    assert res.ok
    assert res.detail["pickup_drop"] is True
    assert res.detail["normalized_overlay"]["label"] == action.label
    assert [(c.kind, c.x1, c.y1) for c in ex.history] == [
        ("click", src.x, src.y),
        ("click", dst.x, dst.y),
    ]


def test_execute_action_pickup_drop_keeps_drag_for_reorder():
    state = BattlegroundsState(
        phase="recruiting",
        board=[
            MinionState(2, "A", "A", 1, 2, 2, 2),
            MinionState(3, "B", "B", 1, 2, 2, 2),
        ],
    )
    reorder = next(
        a for a in generate_legal_actions(state) if a.action_type == "REORDER"
    )
    ex = DryRunExecutor()
    ex.click_pickup_drop = True
    ex.pickup_drop_delay_s = 0.0
    assert asyncio.run(ex.execute_action(reorder, state)).ok
    assert [c.kind for c in ex.history] == ["drag"]


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:8765", True),
        ("http://localhost:8765", True),
        ("http://[::1]:8765", True),
        ("http://0.0.0.0:8765", True),
        ("http://LOCALHOST", True),
        ("http://192.168.64.5:8765", False),
        ("https://example.com", False),
        ("", False),
        ("http://[bad", False),
    ],
)
def test_is_local_vm_url(url, expected):
    assert is_local_vm_url(url) is expected


def test_platform_probes_return_none_off_macos(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert get_frontmost_app_name() is None
    assert check_accessibility_trusted() is None
    assert check_screen_recording_ready() is None
    assert asyncio.run(activate_hearthstone_app(settle_s=0.0)) is False
    assert asyncio.run(LocalMacExecutor(min_jitter_ms=0).launch_hearthstone()) is False


def test_get_frontmost_app_name_reads_workspace(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit("Hearthstone"))
    assert get_frontmost_app_name() == "Hearthstone"
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit(None))
    assert get_frontmost_app_name() is None
    monkeypatch.setitem(sys.modules, "AppKit", None)
    assert get_frontmost_app_name() is None


@pytest.mark.parametrize("frontmost", ["Hearthstone", "炉石传说", "hearthstone beta"])
def test_activate_hearthstone_app_noop_when_already_frontmost(monkeypatch, frontmost):
    spawner = SubprocessRecorder()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit(frontmost))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawner)
    assert asyncio.run(activate_hearthstone_app(settle_s=0.0)) is True
    assert spawner.commands == []


@pytest.mark.parametrize(
    ("app_exists", "failing_targets", "expected_ok", "expected_targets"),
    [
        (True, set(), True, ["APP"]),
        (False, set(), True, ["Hearthstone"]),
        (True, {"APP"}, True, ["APP", "Hearthstone"]),
        (True, {"APP", "Hearthstone"}, False, ["APP", "Hearthstone"]),
    ],
)
def test_activate_hearthstone_app_opens_first_existing_bundle_then_name(
    monkeypatch, tmp_path, app_exists, failing_targets, expected_ok, expected_targets
):
    app = tmp_path / "Hearthstone.app"
    if app_exists:
        app.mkdir()
    names = {str(app): "APP", "Hearthstone": "Hearthstone"}
    spawner = SubprocessRecorder(
        on_spawn=lambda cmd: 1 if names[cmd[2]] in failing_targets else 0
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit("Orca"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawner)
    ok = asyncio.run(
        activate_hearthstone_app(
            app_paths=(str(tmp_path / "missing.app"), str(app)), settle_s=0.0
        )
    )
    assert ok is expected_ok
    assert [c[:2] for c in spawner.commands] == [("open", "-a")] * len(expected_targets)
    assert [names[c[2]] for c in spawner.commands] == expected_targets


def test_detect_window_bounds_picks_largest_layer0_hearthstone_window():
    windows = [
        hs_window(0.0, 0.0, 2560.0, 1440.0, owner="Window Server", layer=2147483630),
        hs_window(0.0, 25.0, 2000.0, 1200.0, owner="Finder"),
        hs_window(100.0, 100.0, 1920.0, 1080.0, layer=25),
        hs_window(50.0, 50.0, 320.0, 200.0),
        hs_window(40.0, 60.0, 640.0, 480.0),
        hs_window(288.0, 147.0, 1428.0, 991.0),
        {"kCGWindowLayer": True, "kCGWindowOwnerName": "Hearthstone"},
        {"kCGWindowLayer": "x", "kCGWindowOwnerName": "Hearthstone"},
        {"kCGWindowLayer": 0, "kCGWindowOwnerName": "Hearthstone"},
        "not-a-window",
    ]
    geom = detect_hearthstone_window_bounds(MockQuartz(windows))
    assert geom.to_dict() == HS_GEOMETRY


@pytest.mark.parametrize(
    ("window", "titlebar", "expected"),
    [
        (
            hs_window(0.0, 0.0, 1920.0, 1080.0, owner="hearthstone"),
            28.0,
            {"width": 1920.0, "height": 1080.0, "offset_x": 0.0, "offset_y": 0.0},
        ),
        (
            hs_window(100.0, 80.0, 1280.0, 748.0, owner="炉石传说"),
            28.0,
            {"width": 1280.0, "height": 720.0, "offset_x": 100.0, "offset_y": 108.0},
        ),
        (
            hs_window(100.0, 80.0, 1280.0, 748.0),
            0.0,
            {"width": 1280.0, "height": 748.0, "offset_x": 100.0, "offset_y": 80.0},
        ),
        (
            hs_window(10.0, 10.0, 800.0, 310.0),
            28.0,
            {"width": 800.0, "height": 300.0, "offset_x": 10.0, "offset_y": 38.0},
        ),
    ],
)
def test_detect_window_bounds_strips_titlebar_only_below_screen_top(
    window, titlebar, expected
):
    geom = detect_hearthstone_window_bounds(MockQuartz([window]), titlebar)
    assert geom.to_dict() == expected


def test_detect_window_bounds_none_without_hearthstone_or_quartz(monkeypatch):
    terminal = hs_window(0.0, 25.0, 1200.0, 800.0, owner="Terminal")
    assert detect_hearthstone_window_bounds(MockQuartz([terminal])) is None
    monkeypatch.setitem(sys.modules, "Quartz", None)
    assert detect_hearthstone_window_bounds() is None
    assert detect_hearthstone_window_info() is None


def test_detect_window_info_prefers_on_screen_then_falls_back_to_all():
    onscreen_q = MockQuartz(windows=[HS_WIN], all_windows=[HS_WIN])
    info_on = detect_hearthstone_window_info(onscreen_q)
    assert info_on["on_screen"] is True
    assert info_on["window_id"] == 777
    assert info_on["owner_name"] == "Hearthstone"
    assert info_on["titlebar_height"] == 28.0
    assert info_on["raw_bounds"] == {
        "x": 288.0,
        "y": 147.0,
        "width": 1428.0,
        "height": 991.0,
    }
    assert info_on["geometry"].to_dict() == HS_GEOMETRY
    assert onscreen_q.window_list_calls == [MockQuartz.kCGWindowListOptionOnScreenOnly]

    offscreen_q = MockQuartz(windows=[], all_windows=[HS_WIN])
    info_off = detect_hearthstone_window_info(offscreen_q)
    assert info_off["on_screen"] is False
    assert info_off["window_id"] == 777
    assert info_off["geometry"].to_dict() == HS_GEOMETRY
    assert offscreen_q.window_list_calls == [
        MockQuartz.kCGWindowListOptionOnScreenOnly,
        MockQuartz.kCGWindowListOptionAll,
    ]

    finder_only = MockQuartz(
        windows=[hs_window(0.0, 25.0, 1920.0, 1080.0, owner="Finder")],
        all_windows=[HS_WIN],
    )
    assert detect_hearthstone_window_bounds(finder_only).to_dict() == HS_GEOMETRY

    empty_q = MockQuartz(windows=[], all_windows=[])
    assert detect_hearthstone_window_info(empty_q) is None
    assert empty_q.window_list_calls == [
        MockQuartz.kCGWindowListOptionOnScreenOnly,
        MockQuartz.kCGWindowListOptionAll,
    ]


def test_detect_window_info_without_window_number_has_no_id():
    info = detect_hearthstone_window_info(MockQuartz([hs_window(0, 0, 800, 600)]))
    assert info["window_id"] is None


def test_vm_http_executor_posts_commands_with_bearer_token():
    def handler(req):
        if req["headers"].get("authorization") != "Bearer tok":
            return 401, {"error": "unauthorized"}
        return 200, {"ok": True, "interrupted": req["path"] == "/drag"}

    async def run(url):
        good = VMHttpExecutor(url, token="tok")
        bad = VMHttpExecutor(url, token="wrong")
        try:
            return (
                await good.click(465.0, 165.0),
                await good.drag(500.0, 265.0, 640.0, 620.0, duration_ms=150),
                await bad.click(100.0, 200.0),
                await bad.drag(1.0, 2.0, 3.0, 4.0),
            )
        finally:
            await good.aclose()
            await bad.aclose()

    with JsonHTTPServer(handler) as srv:
        click, drag, rejected_click, rejected_drag = asyncio.run(run(srv.url + "/"))
        bodies = [(r["path"], r["body"]) for r in srv.requests[:2]]
    assert bodies == [
        ("/click", {"x": 465.0, "y": 165.0}),
        (
            "/drag",
            {"x1": 500.0, "y1": 265.0, "x2": 640.0, "y2": 620.0, "duration_ms": 150},
        ),
    ]
    assert click.ok and click.mode == "vm" and not click.interrupted
    assert click.commands == [ExecutorCommand("click", 465.0, 165.0)]
    assert drag.ok and drag.interrupted is True
    assert drag.commands == [ExecutorCommand("drag", 500.0, 265.0, 640.0, 620.0, 150)]
    for rejected in (rejected_click, rejected_drag):
        assert rejected.ok is False
        assert rejected.error.startswith("HTTPStatusError: ")
        assert "401" in rejected.error


def test_vm_http_executor_token_from_environment(monkeypatch):
    monkeypatch.setenv("BG_VM_EXECUTOR_TOKEN", "env-token")

    async def run(url):
        env_ex = VMHttpExecutor(url)
        anon_ex = VMHttpExecutor(url, token="")
        try:
            await env_ex.click(1.0, 1.0)
            await anon_ex.click(1.0, 1.0)
        finally:
            await env_ex.aclose()
            await anon_ex.aclose()

    with JsonHTTPServer(lambda req: (200, {"ok": True})) as srv:
        asyncio.run(run(srv.url))
        auths = [r["headers"].get("authorization") for r in srv.requests]
    assert auths == ["Bearer env-token", None]


def test_vm_http_executor_reports_body_ok_false_and_transport_errors():
    async def run(url):
        ex = VMHttpExecutor(url, timeout_s=2.0)
        try:
            return await ex.click(1.0, 2.0), await ex.drag(1.0, 2.0, 3.0, 4.0)
        finally:
            await ex.aclose()

    with JsonHTTPServer(lambda req: (200, {"ok": False, "error": "busy"})) as srv:
        click, drag = asyncio.run(run(srv.url))
    assert click.ok is False and click.detail == {"ok": False, "error": "busy"}
    assert drag.ok is False
    dead_click, dead_drag = asyncio.run(run("http://127.0.0.1:9"))
    assert dead_click.ok is False and dead_click.error.startswith("ConnectError")
    assert dead_drag.ok is False and dead_drag.error.startswith("ConnectError")


def test_vm_http_executor_frames_screenshot_interrupt_and_launch():
    jpeg = make_synthetic_jpeg_frame(width=32, height=18)
    bounds = {"width": 1440.0, "height": 900.0, "offset_x": 40.0, "offset_y": 28.0}

    def handler(req):
        if req["path"] == "/screenshot":
            return 200, b"\x89PNGraw"
        if req["path"] == "/frame":
            if "width=1" in req["query"]:
                return 200, {"ok": True}
            return 200, {
                "image_b64": base64.b64encode(jpeg).decode(),
                "width": 32,
                "height": 18,
                "latency_ms": 7.5,
                "window_bounds": bounds,
            }
        if req["path"] == "/interrupt":
            return 200, {"ok": True, "interrupted": True}
        if req["path"] == "/launch-hearthstone":
            if req["body"]["force_restart"]:
                return 500, {"ok": False}
            return 200, {"ok": True}
        return 404, None

    async def run(url):
        ex = VMHttpExecutor(url)
        try:
            return (
                await ex.screenshot(),
                await ex.capture_frame(32, 18, 60),
                await ex.capture_frame(1, 1, 60),
                await ex.interrupt(),
                await ex.launch_hearthstone(),
                await ex.launch_hearthstone(force_restart=True),
                ex.geometry.to_dict(),
            )
        finally:
            await ex.aclose()

    with JsonHTTPServer(handler) as srv:
        shot, frame, empty, intr, launched, restart, geom = asyncio.run(run(srv.url))
        frame_query = srv.requests[1]["query"]
        launch_bodies = [r["body"] for r in srv.requests if "launch" in r["path"]]
    assert shot == b"\x89PNGraw"
    assert frame.jpeg_bytes == jpeg
    assert (frame.width, frame.height, frame.latency_ms) == (32, 18, 7.5)
    assert frame.window_bounds == bounds
    assert frame.data_url.startswith("data:image/jpeg;base64,")
    assert "width=32" in frame_query and "quality=60" in frame_query
    assert empty is None
    assert intr == {"ok": True, "interrupted": True}
    assert launched is True and restart is False
    assert launch_bodies == [{"force_restart": False}, {"force_restart": True}]
    assert geom == bounds
    assert (
        asyncio.run(VMHttpExecutor("http://127.0.0.1:9").launch_hearthstone()) is False
    )


def test_vm_http_executor_health_tracks_window_geometry():
    bounds_seq = [
        {"width": 1920.0, "height": 933.0, "offset_x": 0.0, "offset_y": 0.0},
        {"width": 1440.0, "height": 900.0, "offset_x": 40.0, "offset_y": 28.0},
        {"width": 0.0, "height": 900.0, "offset_x": 0.0, "offset_y": 0.0},
    ]

    def handler(req):
        n = sum(1 for r in srv.requests if r["path"] == "/health") - 1
        return 200, {"ok": True, "hearthstone_window": bounds_seq[n]}

    async def run(url):
        ex = VMHttpExecutor(url)
        try:
            await ex.health()
            wide = (ex.geometry.to_dict(), ex.geometry.end_turn_button())
            await ex.health()
            narrow = (ex.geometry.to_dict(), ex.geometry.end_turn_button())
            health = await ex.health()
            return wide, narrow, ex.geometry.to_dict(), health
        finally:
            await ex.aclose()

    with JsonHTTPServer(handler) as srv:
        wide, narrow, after_invalid, health = asyncio.run(run(srv.url))
    assert wide[0] == bounds_seq[0]
    assert abs(wide[1].x / 1920.0 - 0.7661) < 0.002
    assert narrow[0] == bounds_seq[1]
    assert abs((narrow[1].x - 40.0) / 1440.0 - 0.8422) < 0.002
    assert after_invalid == bounds_seq[1]
    assert health["ok"] is True


def test_vm_http_executor_pickup_drop_clicks_source_then_destination():
    action, state = buy_action()

    async def run(url):
        ex = VMHttpExecutor(url)
        ex.pickup_drop_delay_s = 0.0
        try:
            return ex, await ex.execute_action(action, state)
        finally:
            await ex.aclose()

    with JsonHTTPServer(lambda req: (200, {"ok": True})) as srv:
        ex, res = asyncio.run(run(srv.url))
        clicks = [(r["path"], r["body"]) for r in srv.requests]
    cmd = action_to_commands(action, state, ex.geometry)[0]
    assert VMHttpExecutor.click_pickup_drop is True
    assert clicks == [
        ("/click", {"x": cmd.x1, "y": cmd.y1}),
        ("/click", {"x": cmd.x2, "y": cmd.y2}),
    ]
    assert res.ok and res.detail["pickup_drop"] is True
    assert res.detail["normalized_overlay"]["kind"] == "drag"
    assert res.detail["normalized_overlay"]["label"] == action.label


@pytest.mark.parametrize("failing_click", [1, 2])
def test_vm_http_executor_pickup_drop_failure_aborts_action(failing_click):
    action, state = buy_action()

    def handler(req):
        if len(srv.requests) == failing_click:
            return 500, {"ok": False}
        return 200, {"ok": True}

    async def run(url):
        ex = VMHttpExecutor(url)
        ex.pickup_drop_delay_s = 0.0
        try:
            return await ex.execute_action(action, state)
        finally:
            await ex.aclose()

    with JsonHTTPServer(handler) as srv:
        res = asyncio.run(run(srv.url))
        n_requests = len(srv.requests)
    assert res.ok is False
    assert "500" in res.error
    assert n_requests == failing_click


def test_vm_http_executor_auto_focus_policy(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert VMHttpExecutor("http://127.0.0.1:8765").auto_focus_hearthstone is True
    assert VMHttpExecutor("http://192.168.64.5:8765").auto_focus_hearthstone is False
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "x")
    assert VMHttpExecutor("http://127.0.0.1:8765").auto_focus_hearthstone is False
    assert (
        VMHttpExecutor(
            "http://127.0.0.1:8765", auto_focus_hearthstone=True
        ).auto_focus_hearthstone
        is True
    )
    assert (
        VMHttpExecutor(
            "http://192.168.64.5:8765", auto_focus_hearthstone=True
        ).auto_focus_hearthstone
        is False
    )
    assert VMRemoteExecutor is VMHttpExecutor


def test_vm_http_executor_focuses_hearthstone_before_local_clicks(monkeypatch):
    appkit = FakeAppKit("Orca")
    spawner = SubprocessRecorder()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawner)

    async def run(url):
        ex = VMHttpExecutor(url, auto_focus_hearthstone=True, focus_throttle_s=3.0)
        try:
            first = await ex.click(640.0, 360.0)
            throttled = await ex.click(640.0, 360.0)
            appkit.frontmost = "Hearthstone"
            focused = await ex.click(640.0, 360.0)
            return first, throttled, focused
        finally:
            await ex.aclose()

    with JsonHTTPServer(lambda req: (200, {"ok": True})) as srv:
        results = asyncio.run(run(srv.url))
    assert all(r.ok for r in results)
    assert len(spawner.commands) == 1
    assert spawner.commands[0][:2] == ("open", "-a")


def test_local_mac_executor_without_quartz_reports_errors(monkeypatch):
    monkeypatch.setitem(sys.modules, "Quartz", None)

    async def run():
        ex = LocalMacExecutor(min_jitter_ms=0, max_jitter_ms=0)
        return (
            ex,
            await ex.click(1.0, 2.0),
            await ex.drag(1.0, 2.0, 3.0, 4.0),
            await ex.health(),
            ex.refresh_window_geometry(),
        )

    ex, click, drag, health, refreshed = asyncio.run(run())
    for res in (click, drag):
        assert res.ok is False and res.mode == "local"
        assert res.error.startswith("RuntimeError: ")
        assert "pyobjc" in res.error
    assert health["ok"] is False and health["mode"] == "local"
    assert "pyobjc" in health["error"]
    assert "accessibility_trusted" in health
    assert refreshed is None
    assert ex.geometry.to_dict() == BoardGeometry().to_dict()


def test_local_mac_executor_health_reports_window_and_idle(monkeypatch):
    quartz = MockQuartz([HS_WIN], idle_s=4.25)
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    monkeypatch.setattr(sys, "platform", "linux")
    auto = LocalMacExecutor(min_jitter_ms=0, max_jitter_ms=0)
    fixed = LocalMacExecutor(geometry=BoardGeometry(1600, 900), min_jitter_ms=0)
    health = asyncio.run(auto.health())
    fixed_health = asyncio.run(fixed.health())
    assert health == {
        "ok": True,
        "mode": "local",
        "backend": "quartz",
        "host_idle_seconds": 4.25,
        "accessibility_trusted": None,
        "hearthstone_window": HS_GEOMETRY,
    }
    assert auto.geometry.to_dict() == HS_GEOMETRY
    assert fixed_health["hearthstone_window"] == HS_GEOMETRY
    assert fixed.geometry.to_dict()["width"] == 1600.0


def test_local_mac_executor_click_and_drag_post_mouse_events(monkeypatch):
    quartz = MockQuartz([])
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    async def run():
        ex = LocalMacExecutor(
            geometry=BoardGeometry(), min_jitter_ms=0, max_jitter_ms=0
        )
        click = await ex.click(100.0, 200.0)
        drag = await ex.drag(100.0, 200.0, 300.0, 400.0, duration_ms=40)
        return click, drag

    click, drag = asyncio.run(run())
    assert click.ok and drag.ok
    assert click.commands == [ExecutorCommand("click", 100.0, 200.0)]
    assert drag.commands == [ExecutorCommand("drag", 100.0, 200.0, 300.0, 400.0, 40)]
    assert click.detail["normalized_overlay"]["kind"] == "click"
    assert drag.detail["interrupted"] is False
    assert quartz.events_of(quartz.kCGEventLeftMouseDown) == [
        (100.0, 200.0),
        (100.0, 200.0),
    ]
    assert quartz.events_of(quartz.kCGEventLeftMouseUp) == [
        (100.0, 200.0),
        (300.0, 400.0),
    ]
    dragged = quartz.events_of(quartz.kCGEventLeftMouseDragged)
    assert len(dragged) == 19
    assert dragged[0] == (100.0, 200.0) and dragged[-1] == (300.0, 400.0)
    assert quartz.events_of(quartz.kCGEventMouseMoved)[0] == (640.0, 360.0)


def test_local_mac_executor_interrupt_releases_mouse_mid_drag(monkeypatch):
    quartz = MockQuartz([])
    monkeypatch.setitem(sys.modules, "Quartz", quartz)

    async def run():
        ex = LocalMacExecutor(geometry=BoardGeometry(), min_jitter_ms=0)
        idle = await ex.interrupt()
        task = asyncio.create_task(
            ex.drag(100.0, 200.0, 300.0, 400.0, duration_ms=4000)
        )
        while not quartz.events_of(quartz.kCGEventLeftMouseDragged):
            await asyncio.sleep(0.01)
        busy = await ex.interrupt()
        return idle, busy, await asyncio.wait_for(task, timeout=2.0)

    idle, busy, res = asyncio.run(run())
    assert idle == {"ok": True, "interrupted": False, "was_active": False}
    assert busy == {"ok": True, "interrupted": True, "was_active": True}
    assert res.ok and res.interrupted is True
    assert res.detail["normalized_overlay"]["interrupted"] is True
    assert quartz.posted_events[-1][0] == quartz.kCGEventLeftMouseUp
    assert len(quartz.events_of(quartz.kCGEventLeftMouseUp)) == 1


def test_local_mac_executor_refreshes_geometry_before_each_action(monkeypatch):
    quartz = MockQuartz([HS_WIN])
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    end_turn = end_turn_action()
    state = BattlegroundsState(turn=1, phase="recruiting")

    async def run():
        ex = LocalMacExecutor(min_jitter_ms=0, max_jitter_ms=0)
        assert ex.auto_detect_window is True
        first = await ex.execute_action(end_turn, state)
        first_geom = ex.geometry.to_dict()
        quartz.windows = [hs_window(100.0, 50.0, 1280.0, 748.0)]
        second = await ex.execute_action(end_turn, state)
        quartz.windows = []
        third = await ex.execute_action(end_turn, state)
        return first, first_geom, second, third, ex.geometry.to_dict()

    first, first_geom, second, third, last_geom = asyncio.run(run())
    expected_pt = BoardGeometry(**HS_GEOMETRY).end_turn_button()
    assert first.ok and first_geom == HS_GEOMETRY
    assert (first.commands[0].x1, first.commands[0].y1) == expected_pt.as_tuple()
    assert quartz.events_of(quartz.kCGEventLeftMouseDown)[0] == expected_pt.as_tuple()
    moved = {"width": 1280.0, "height": 720.0, "offset_x": 100.0, "offset_y": 78.0}
    assert second.ok and third.ok
    assert last_geom == moved


def test_local_mac_executor_fixed_geometry_skips_window_detection(monkeypatch):
    quartz = MockQuartz([HS_WIN])
    monkeypatch.setitem(sys.modules, "Quartz", quartz)
    fixed_geom = BoardGeometry(1600.0, 900.0, 10.0, 20.0)
    ex = LocalMacExecutor(geometry=fixed_geom, min_jitter_ms=0, max_jitter_ms=0)
    assert ex.auto_detect_window is False
    res = asyncio.run(
        ex.execute_action(end_turn_action(), BattlegroundsState(phase="recruiting"))
    )
    fixed_pt = fixed_geom.end_turn_button()
    assert res.ok
    assert ex.geometry.to_dict() == fixed_geom.to_dict()
    assert (res.commands[0].x1, res.commands[0].y1) == fixed_pt.as_tuple()
    assert ex.refresh_window_geometry(quartz).to_dict() == HS_GEOMETRY
    assert ex.refresh_window_geometry(MockQuartz([])) is None
    assert ex.geometry.to_dict() == HS_GEOMETRY


def screencapture_fake(png, jpg, window_rc):
    seen = []

    def on_spawn(cmd):
        assert "-" not in cmd
        out = Path(cmd[-1])
        assert out.exists()
        seen.append(out)
        if "-l" in cmd:
            if window_rc == 0:
                out.write_bytes(jpg)
            return window_rc
        out.write_bytes(png)
        return 0

    return SubprocessRecorder(on_spawn=on_spawn), seen


@pytest.mark.parametrize(
    ("window_rc", "expected_cmds"),
    [
        (0, [("screencapture", "-x", "-o", "-l", "777", "-t", "jpg")]),
        (
            1,
            [
                ("screencapture", "-x", "-o", "-l", "777", "-t", "jpg"),
                ("screencapture", "-x", "-t", "png"),
            ],
        ),
    ],
)
def test_local_mac_executor_capture_frame_window_then_fullscreen_fallback(
    monkeypatch, window_rc, expected_cmds
):
    png = image_bytes((20, 120, 220))
    jpg = image_bytes((220, 80, 30), fmt="JPEG")
    spawner, seen = screencapture_fake(png, jpg, window_rc)
    monkeypatch.setitem(
        sys.modules, "Quartz", MockQuartz(windows=[], all_windows=[HS_WIN])
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawner)
    ex = LocalMacExecutor(min_jitter_ms=0)
    frame = asyncio.run(ex.capture_frame(width=160, height=90, quality=75))
    assert frame.jpeg_bytes.startswith(b"\xff\xd8")
    assert (frame.width, frame.height) == (160, 90)
    assert frame.window_bounds == HS_GEOMETRY
    assert [c[: len(e)] for c, e in zip(spawner.commands, expected_cmds)] == (
        expected_cmds
    )
    assert len(spawner.commands) == len(expected_cmds)
    assert all(not p.exists() for p in seen)


def test_local_mac_executor_screenshot_uses_temp_png(monkeypatch):
    png = image_bytes()
    spawner, seen = screencapture_fake(png, b"", 0)
    monkeypatch.setitem(sys.modules, "Quartz", None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawner)
    ex = LocalMacExecutor(min_jitter_ms=0)
    assert asyncio.run(ex.screenshot()) == png
    frame = asyncio.run(ex.capture_frame(width=40, height=30))
    assert (frame.width, frame.height) == (40, 30)
    assert [c[:4] for c in spawner.commands] == [
        ("screencapture", "-x", "-t", "png")
    ] * 2
    assert all(not p.exists() for p in seen)


def test_local_mac_executor_screenshot_failure_returns_none(monkeypatch):
    monkeypatch.setitem(sys.modules, "Quartz", None)
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", SubprocessRecorder(default=1)
    )
    ex = LocalMacExecutor(min_jitter_ms=0)
    assert asyncio.run(ex.screenshot()) is None
    assert asyncio.run(ex.capture_frame()) is None


@pytest.mark.parametrize(
    ("force_restart", "pgrep_rc", "bnet_exists", "expected_spawns", "expected_popen"),
    [
        (False, 0, True, [("pgrep", "-x", "Hearthstone")], []),
        (
            False,
            1,
            True,
            [("pgrep", "-x", "Hearthstone")],
            [["BNET", "--exec=launch WTCG"]],
        ),
        (
            True,
            0,
            True,
            [("pkill", "-x", "Hearthstone")],
            [["BNET", "--exec=launch WTCG"]],
        ),
        (
            True,
            0,
            False,
            [("pkill", "-x", "Hearthstone")],
            [["open", "-a", "Battle.net", "--args", "--exec=launch WTCG"]],
        ),
    ],
)
def test_local_mac_executor_launch_hearthstone(
    monkeypatch,
    tmp_path,
    force_restart,
    pgrep_rc,
    bnet_exists,
    expected_spawns,
    expected_popen,
):
    bnet = tmp_path / "Battle.net"
    if bnet_exists:
        bnet.write_text("#!/bin/sh\n", encoding="utf-8")
    popen_cmds = []

    def fake_popen(cmd, **kwargs):
        assert kwargs["start_new_session"] is True
        popen_cmds.append(["BNET" if c == str(bnet) else c for c in cmd])

    spawner = SubprocessRecorder(returncodes={"pgrep": pgrep_rc})
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit("Hearthstone"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawner)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    ex = LocalMacExecutor(min_jitter_ms=0)
    ok = asyncio.run(
        ex.launch_hearthstone(
            force_restart=force_restart,
            bnet_paths=(str(tmp_path / "missing"), str(bnet)),
            restart_wait_s=0.0,
        )
    )
    assert ok is True
    assert spawner.commands == expected_spawns
    assert popen_cmds == expected_popen


def test_local_mac_executor_launch_failure_returns_false(monkeypatch, tmp_path):
    def broken_popen(cmd, **kwargs):
        raise OSError("spawn failed")

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", SubprocessRecorder(default=1)
    )
    monkeypatch.setattr(subprocess, "Popen", broken_popen)
    ex = LocalMacExecutor(min_jitter_ms=0)
    assert asyncio.run(ex.launch_hearthstone(bnet_paths=())) is False


def test_local_mac_executor_auto_focus_defaults(monkeypatch):
    assert LocalMacExecutor().auto_focus_hearthstone is False
    assert LocalMacExecutor(auto_focus_hearthstone=True).auto_focus_hearthstone
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert LocalMacExecutor().auto_focus_hearthstone is True
    ex = LocalMacExecutor(auto_detect_window=False, focus_throttle_s=-1.0)
    assert ex.auto_detect_window is False and ex.focus_throttle_s == 0.0


def test_local_mac_executor_focuses_hearthstone_before_click(monkeypatch):
    spawner = SubprocessRecorder()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "AppKit", FakeAppKit("Orca"))
    monkeypatch.setitem(sys.modules, "Quartz", MockQuartz([]))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawner)
    ex = LocalMacExecutor(
        geometry=BoardGeometry(), auto_focus_hearthstone=True, min_jitter_ms=0
    )
    assert asyncio.run(ex.click(10.0, 10.0)).ok
    assert [c[:2] for c in spawner.commands] == [("open", "-a")]


@pytest.mark.parametrize(
    ("mode", "cls"),
    [("vm", VMHttpExecutor), ("local", LocalMacExecutor), ("dry-run", DryRunExecutor)],
)
def test_create_executor_modes(mode, cls):
    geom = BoardGeometry(1600, 900)
    ex = create_executor(
        mode,
        vm_url="http://10.0.0.2:9000",
        vm_token="t",
        geometry=geom,
        idle_guard_seconds=1.5,
    )
    assert type(ex) is cls and ex.mode == mode
    assert ex.geometry is geom
    if mode == "vm":
        assert (ex.base_url, ex.token) == ("http://10.0.0.2:9000", "t")
        asyncio.run(ex.aclose())
    if mode == "local":
        assert ex.idle_guard_seconds == 1.5


def test_create_executor_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unknown executor mode"):
        create_executor("cloud")
