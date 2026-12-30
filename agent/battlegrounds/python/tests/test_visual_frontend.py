from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from skydive.executor import BoardGeometry, ExecutionResult
from skydive.games import HearthstoneBGPlugin
from skydive.plugin import (
    VisualAction,
    VisualObservation,
    normalize_policy_mode,
)
from skydive.vision_policy import find_power_log_leakage, parse_vision_action
from skydive.visual_frontend import (
    VISUAL_FRONTEND_HEIGHT,
    VISUAL_FRONTEND_WIDTH,
    VISUAL_STATE_DIM,
    VisualFrontend,
    VisualHudState,
    VisualRewardOracle,
    build_dual_vision_prompt,
    detect_som_slots,
    extract_visual_hud,
    render_som_overlay,
    resolve_som_action,
)


def _make_synthetic_recruit_frame(
    shop_n: int = 4,
    board_n: int = 3,
    hand_n: int = 2,
    gold_cur: int = 4,
    gold_max: int = 7,
    tier: int = 3,
    rope: bool = False,
    width: int = 960,
    height: int = 540,
) -> np.ndarray:
    img = Image.new("RGB", (width, height), (45, 36, 48))
    draw = ImageDraw.Draw(img)

    draw.rectangle(
        [int(0.16 * width), int(0.10 * height), int(0.84 * width), int(0.85 * height)],
        fill=(196, 140, 94),
    )
    draw.rectangle(
        [int(0.16 * width), int(0.85 * height), int(0.84 * width), height],
        fill=(42, 48, 74),
    )

    draw.rectangle(
        [int(0.37 * width), int(0.13 * height), int(0.43 * width), int(0.24 * height)],
        fill=(150, 45, 165),
    )
    draw.rectangle(
        [int(0.57 * width), int(0.13 * height), int(0.62 * width), int(0.24 * height)],
        fill=(150, 45, 165),
    )

    draw.rectangle(
        [
            int(0.436 * width),
            int(0.178 * height),
            int(0.470 * width),
            int(0.252 * height),
        ],
        fill=(128, 38, 128),
    )
    star_coords = [
        (0.445, 0.195),
        (0.461, 0.195),
        (0.453, 0.215),
        (0.445, 0.235),
        (0.461, 0.235),
        (0.453, 0.244),
    ]
    for sx, sy in star_coords[:tier]:
        px, py = int(sx * width), int(sy * height)
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(240, 200, 40))

    draw.rectangle(
        [
            int(0.642 * width),
            int(0.905 * height),
            int(0.706 * width),
            int(0.952 * height),
        ],
        fill=(160, 128, 72),
    )
    for i in range(10):
        cx = int((0.713 + i * 0.0167) * width)
        cy = int(0.928 * height)
        if i < gold_cur:
            color = (225, 175, 55)
        elif i < gold_max:
            color = (90, 62, 22)
        else:
            color = (118, 92, 82)
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=color)

    if rope:
        draw.rectangle(
            [
                int(0.81 * width),
                int(0.44 * height),
                int(0.87 * width),
                int(0.48 * height),
            ],
            fill=(235, 35, 35),
        )
        draw.line(
            [
                (int(0.26 * width), int(0.462 * height)),
                (int(0.77 * width), int(0.462 * height)),
            ],
            fill=(255, 200, 40),
            width=4,
        )

    def _draw_row(
        count: int, y_c: float, sp_s: float, sp_l: float, fill: tuple[int, int, int]
    ) -> None:
        if count <= 0:
            return
        sp = sp_s if count <= 6 else sp_l
        start = 0.50 - 0.5 * (count - 1) * sp
        for idx in range(count):
            cx = start + idx * sp
            x1 = int((cx - 0.032) * width)
            x2 = int((cx + 0.032) * width)
            y1 = int((y_c - 0.068) * height)
            y2 = int((y_c + 0.068) * height)
            draw.ellipse([x1, y1, x2, y2], fill=fill, outline=(20, 20, 30), width=3)

    _draw_row(shop_n, 0.362, 0.082, 0.074, (60, 120, 220))
    _draw_row(board_n, 0.555, 0.084, 0.075, (140, 60, 200))

    if hand_n > 0:
        span = min(0.32, hand_n * 0.068)
        x_left = 0.47 - span / 2.0
        for i in range(hand_n):
            cx = x_left + (i + 0.5) * (span / hand_n)
            x1 = int((cx - 0.025) * width)
            x2 = int((cx + 0.025) * width)
            draw.rectangle(
                [x1, int(0.895 * height), x2, height - 2],
                fill=(90, 230, 90),
                outline=(240, 240, 240),
                width=2,
            )

    return np.asarray(img, dtype=np.uint8)


def _make_synthetic_hero_select_frame(
    width: int = 960, height: int = 540
) -> np.ndarray:
    img = Image.new("RGB", (width, height), (28, 28, 36))
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        [int(0.34 * width), int(0.08 * height), int(0.66 * width), int(0.24 * height)],
        fill=(130, 50, 175),
    )
    for cx in (0.205, 0.405, 0.605, 0.805):
        x1 = int((cx - 0.06) * width)
        x2 = int((cx + 0.06) * width)
        y1 = int(0.31 * height)
        y2 = int(0.58 * height)
        draw.rectangle(
            [x1, y1, x2, y2], fill=(200, 140, 70), outline=(255, 255, 255), width=3
        )
        draw.ellipse([x1 + 10, y1 + 10, x2 - 10, y2 - 10], fill=(40, 90, 200))
    draw.rectangle(
        [int(0.45 * width), int(0.75 * height), int(0.55 * width), int(0.82 * height)],
        fill=(180, 175, 165),
    )
    return np.asarray(img, dtype=np.uint8)


def _to_jpeg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_detect_som_slots_dynamic_counts_and_latency():
    for shop_n, board_n, hand_n in ((3, 0, 1), (4, 2, 2), (6, 5, 4)):
        frame = _make_synthetic_recruit_frame(
            shop_n=shop_n, board_n=board_n, hand_n=hand_n
        )
        det = detect_som_slots(frame)
        assert len(det.shop) == shop_n
        assert len(det.board) == board_n
        assert abs(len(det.hand) - hand_n) <= 1
        assert det.latency_ms < 50.0
        assert [s.tag for s in det.shop] == [f"S{i}" for i in range(shop_n)]
        assert [s.tag for s in det.board] == [f"B{i}" for i in range(board_n)]
        for btn in ("UPGRADE", "ROLL", "FREEZE", "HERO_POWER", "END_TURN"):
            assert btn in det.buttons


def test_detect_som_hero_select_and_resolve_actions():
    hero_frame = _make_synthetic_hero_select_frame()
    det = detect_som_slots(hero_frame)
    assert len(det.hero_choices) == 4
    geom = BoardGeometry(width=1920.0, height=1200.0)
    cmds = resolve_som_action(VisualAction(op="PICK_HERO", args=(2,)), det, geom)
    assert len(cmds) == 2
    assert cmds[0].kind == "click"
    assert abs(cmds[0].x1 - det.hero_choices[2].cx * 1920.0) < 2.0

    rec_frame = _make_synthetic_recruit_frame(shop_n=3, board_n=4, hand_n=2)
    rec_det = detect_som_slots(rec_frame)
    buy_cmds = resolve_som_action(VisualAction(op="BUY", args=(0,)), rec_det, geom)
    assert len(buy_cmds) == 1
    assert buy_cmds[0].kind == "drag"
    assert abs(buy_cmds[0].x1 - rec_det.shop[0].cx * 1920.0) < 2.0

    swap_cmds = resolve_som_action(VisualAction(op="SWAP", args=(0, 3)), rec_det, geom)
    assert len(swap_cmds) == 1
    assert swap_cmds[0].kind == "drag"
    assert abs(swap_cmds[0].x1 - rec_det.board[0].cx * 1920.0) < 2.0
    assert abs(swap_cmds[0].x2 - rec_det.board[3].cx * 1920.0) < 2.0


def test_visual_hud_oracle_zero_powerlog_and_ocr_injection():
    frame = _make_synthetic_recruit_frame(
        shop_n=4, board_n=2, hand_n=2, gold_cur=4, gold_max=7, tier=3, rope=True
    )
    calls = {"n": 0}

    def fake_ocr(_img):
        calls["n"] += 1
        return [("28", 0.95)] if calls["n"] == 1 else [("6", 0.92)]

    hud = extract_visual_hud(frame, ocr_fn=fake_ocr, enable_ocr=True)
    assert hud.phase == "RECRUIT"
    assert hud.gold_cur == 4
    assert hud.gold_max == 7
    assert hud.tavern_tier == 3
    assert hud.hp_cur == 28
    assert hud.armor_cur == 0
    assert hud.upgrade_cost == 6
    assert hud.timer_rope_active is True
    assert hud.shop_count == 4
    assert hud.board_count == 2


def test_visual_frontend_overlay_and_zero_powerlog_leakage():
    frame = _make_synthetic_recruit_frame(shop_n=5, board_n=3, hand_n=3)
    fe = VisualFrontend(enable_ocr=False)
    out = fe.process_frame(frame)
    assert out.annotated_rgb.shape == (VISUAL_FRONTEND_HEIGHT, VISUAL_FRONTEND_WIDTH, 3)
    assert len(out.feature_vector) == VISUAL_STATE_DIM
    assert not np.array_equal(out.frame_rgb, out.annotated_rgb)

    rendered = render_som_overlay(frame, out.som)
    assert rendered.shape == (VISUAL_FRONTEND_HEIGHT, VISUAL_FRONTEND_WIDTH, 3)

    msgs = build_dual_vision_prompt(
        out.data_url,
        som=out.som,
        action_history=["BUY(0)", "PLAY(0)"],
        frame_changed=True,
    )
    assert find_power_log_leakage(msgs) == []


def test_visual_reward_oracle_dense_rewards():
    oracle = VisualRewardOracle(
        gamma=0.95, process_reward_weight=0.35, enable_ocr=False
    )
    huds = [
        VisualHudState(
            phase="RECRUIT",
            gold_cur=3,
            gold_max=3,
            hp_cur=30,
            armor_cur=10,
            tavern_tier=1,
            shop_count=3,
            board_count=0,
            hand_count=0,
        ),
        VisualHudState(
            phase="RECRUIT",
            gold_cur=0,
            gold_max=3,
            hp_cur=30,
            armor_cur=10,
            tavern_tier=1,
            shop_count=2,
            board_count=1,
            hand_count=0,
        ),
        VisualHudState(
            phase="RECRUIT",
            gold_cur=4,
            gold_max=4,
            hp_cur=30,
            armor_cur=10,
            tavern_tier=2,
            shop_count=4,
            board_count=1,
            hand_count=0,
        ),
        VisualHudState(
            phase="RECRUIT",
            gold_cur=4,
            gold_max=4,
            hp_cur=24,
            armor_cur=0,
            tavern_tier=2,
            shop_count=4,
            board_count=1,
            hand_count=1,
        ),
    ]
    actions = [
        VisualAction(op="BUY", args=(0,)),
        VisualAction(op="END_TURN"),
        VisualAction(op="UPGRADE"),
        VisualAction(op="END_TURN"),
    ]
    rids = ["r0", "r1", "r2", "r3"]
    rewards, infos = oracle.compute_visual_rewards(
        huds,
        actions,
        rids,
        state_changed=[True, True, True, True],
        action_valid=[True, True, True, True],
        placement=2,
    )
    assert set(rewards.keys()) == set(rids)
    assert infos["r2"]["tempo_bonus"] > 0.0
    assert infos["r3"]["blunder_penalty"] < 0.0
    assert rewards["r2"] > rewards["r3"]


def test_dual_vision_plugin_and_action_aliases():
    assert normalize_policy_mode("dual-vision") == "dual-vision"
    assert normalize_policy_mode("dual_vision") == "dual-vision"

    parsed_swap = parse_vision_action("<think>swap</think><action>SWAP(0, 2)</action>")
    assert parsed_swap.valid and parsed_swap.action is not None
    assert parsed_swap.action.op == "REORDER"
    assert parsed_swap.action.args == (0, 2)

    parsed_roll = parse_vision_action("<think>roll</think><action>ROLL</action>")
    assert parsed_roll.valid and parsed_roll.action is not None
    assert parsed_roll.action.op == "REFRESH"

    plugin = HearthstoneBGPlugin()
    jpeg = _to_jpeg(_make_synthetic_recruit_frame(shop_n=4, board_n=2, hand_n=2))
    obs = VisualObservation(
        frame_jpeg=jpeg,
        width=VISUAL_FRONTEND_WIDTH,
        height=VISUAL_FRONTEND_HEIGHT,
        timestamp=1.0,
        episode_id="ep-dual-1",
        step_idx=0,
        action_history=("BUY(0)",),
    )
    msgs = plugin.build_prompt(obs, "dual-vision")
    assert find_power_log_leakage(msgs) == []
    parsed = plugin.parse_action(
        "<think>buy S1</think><action>BUY(1)</action>", obs, "dual-vision"
    )
    assert parsed.valid
    cmds = plugin.ground_action(parsed, obs, BoardGeometry(1920.0, 1200.0))
    assert len(cmds) == 1 and cmds[0].kind == "drag"
    fb = plugin.visual_reward_oracle().on_step(
        obs,
        parsed.action or VisualAction(op="WAIT"),
        ExecutionResult(ok=True, mode="dry-run"),
    )
    assert fb.action_valid is True
