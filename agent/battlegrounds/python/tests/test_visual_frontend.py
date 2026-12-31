from __future__ import annotations

import asyncio
import io
import json

import httpx
import numpy as np
from PIL import Image, ImageDraw

from skydive.agent import BattlegroundsAgent
from skydive.archon import ArchonClient
from skydive.executor import (
    BoardGeometry,
    CapturedFrame,
    DryRunExecutor,
    ExecutionResult,
)
from skydive.games import HearthstoneBGPlugin
from skydive.plugin import (
    VisualAction,
    VisualObservation,
    normalize_policy_mode,
)
from skydive.vision_policy import find_power_log_leakage, parse_vision_action
from skydive.visual_frontend import (
    DUAL_VISION_SYSTEM_PROMPT,
    VISUAL_FRONTEND_HEIGHT,
    VISUAL_FRONTEND_WIDTH,
    VISUAL_STATE_DIM,
    VisualFrontend,
    VisualHudState,
    VisualRewardOracle,
    build_dual_vision_prompt,
    build_hud_composite_strip,
    detect_som_slots,
    extract_leaderboard_rank,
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

    parsed_som_buy = parse_vision_action("<action>BUY(S2)</action>")
    assert parsed_som_buy.valid and parsed_som_buy.action is not None
    assert parsed_som_buy.action.op == "BUY" and parsed_som_buy.action.args == (2,)

    parsed_som_play = parse_vision_action("<action>PLAY([H0], [B1])</action>")
    assert parsed_som_play.valid and parsed_som_play.action is not None
    assert parsed_som_play.action.op == "PLAY"
    assert parsed_som_play.action.args == (0, 1)

    parsed_som_hero = parse_vision_action("<action>PICK_HERO(C3)</action>")
    assert parsed_som_hero.valid and parsed_som_hero.action is not None
    assert parsed_som_hero.action.op == "PICK_HERO"
    assert parsed_som_hero.action.args == (3,)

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


def test_hud_composite_strip_and_single_call_ocr():
    frame = _make_synthetic_recruit_frame(
        shop_n=4, board_n=3, hand_n=2, gold_cur=6, gold_max=8, tier=3
    )
    strip_img, labels = build_hud_composite_strip(
        frame, include_armor=True, include_upgrade=True
    )
    assert strip_img.width >= 180 and strip_img.height >= 120
    assert labels == ["GOLD", "HP", "ARM", "UPG"]

    strip_no_arm, labels_no_arm = build_hud_composite_strip(
        frame, include_armor=False, include_upgrade=False
    )
    assert labels_no_arm == ["GOLD", "HP"]
    assert strip_no_arm.height < strip_img.height


def test_archon_client_jepa_http_endpoints():
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/v1/jepa/status":
            return httpx.Response(200, json={"steps": 3, "shared_vit_attached": True})
        if request.url.path == "/v1/jepa/encode":
            body = json.loads(request.content)
            assert body.get("return_vision_features") is True
            return httpx.Response(
                200,
                json={
                    "latent": [0.1] * 8,
                    "vision_features": [0.2] * 16,
                    "latency_ms": 1.5,
                },
            )
        if request.url.path == "/v1/jepa/score":
            body = json.loads(request.content)
            n = len(body["candidates"])
            return httpx.Response(
                200,
                json={
                    "ranked": [
                        {
                            "index": i,
                            "label": body["candidates"][i]["label"],
                            "state_changed_prob": 0.9 if i == 1 else 0.1,
                            "score": 0.9 if i == 1 else 0.1,
                        }
                        for i in reversed(range(n))
                    ],
                    "latency_ms": 1.2,
                },
            )
        if request.url.path == "/v1/jepa/train_step":
            return httpx.Response(200, json={"step": 4, "total_loss": 0.42})
        return httpx.Response(404)

    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test.local"
        ) as http:
            client = ArchonClient("http://test.local", http_client=http)
            st = await client.jepa_status()
            assert st["shared_vit_attached"] is True
            enc = await client.jepa_encode(
                image_base64="AA==",
                hud_features=[0.0] * 4,
                return_vision_features=True,
            )
            assert len(enc["latent"]) == 8
            sc = await client.jepa_score(
                latent=enc["latent"],
                candidates=[
                    {"op": "BUY", "label": "BUY(0)"},
                    {"op": "UPGRADE", "label": "UPGRADE"},
                ],
            )
            assert sc["ranked"][0]["index"] == 1
            tr = await client.jepa_train_step([{"match_id": "m1"}])
            assert tr["step"] == 4

    asyncio.run(_run())
    assert seen_paths == [
        "/v1/jepa/status",
        "/v1/jepa/encode",
        "/v1/jepa/score",
        "/v1/jepa/train_step",
    ]


def test_dual_vision_live_zero_powerlog_and_jepa_rerank():
    recruit_a = _to_jpeg(
        _make_synthetic_recruit_frame(shop_n=4, board_n=2, hand_n=1, gold_cur=6)
    )
    recruit_b = _to_jpeg(
        _make_synthetic_recruit_frame(shop_n=3, board_n=3, hand_n=1, gold_cur=3)
    )
    lobby_rgb = np.full((540, 960, 3), 24, dtype=np.uint8)
    lobby_jpeg = _to_jpeg(lobby_rgb)

    class SequenceExecutor(DryRunExecutor):
        def __init__(self) -> None:
            super().__init__()
            self.seq = [recruit_a, recruit_a, recruit_b, lobby_jpeg, lobby_jpeg]
            self.idx = 0
            self.executed_labels: list[str] = []

        async def capture_frame(
            self, width: int = 640, height: int = 360, quality: int = 70
        ) -> CapturedFrame:
            raw = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            return CapturedFrame(
                jpeg_bytes=raw,
                width=width,
                height=height,
                timestamp=float(self.idx),
            )

        async def execute_commands(
            self, commands, *, label: str = "", pickup_drop: bool = True
        ) -> ExecutionResult:
            self.executed_labels.append(label)
            return ExecutionResult(ok=True, mode="vm")

    chat_calls = {"n": 0}

    def http_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            chat_calls["n"] += 1
            return httpx.Response(
                200,
                json={
                    "id": f"resp-{chat_calls['n']}",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "test-vlm",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "<think>buy S0</think><action>BUY(0)</action>"
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        if request.url.path == "/v1/jepa/encode":
            return httpx.Response(
                200,
                json={
                    "latent": [0.1] * 8,
                    "vision_features": [0.1] * 16,
                    "latency_ms": 1.0,
                },
            )
        if request.url.path == "/v1/jepa/score":
            body = json.loads(request.content)
            cands = body["candidates"]
            ranked = []
            for i, cand in enumerate(cands):
                p = 0.12 if i == 0 else (0.88 if cand.get("op") == "UPGRADE" else 0.40)
                ranked.append(
                    {
                        "candidate_index": i,
                        "label": cand.get("label", ""),
                        "state_changed_prob": p,
                        "score": p,
                    }
                )
            ranked.sort(key=lambda r: r["score"], reverse=True)
            return httpx.Response(200, json={"ranked": ranked, "latency_ms": 1.1})
        return httpx.Response(200, json={"step": 1, "total_loss": 0.1})

    async def _run() -> tuple[BattlegroundsAgent, SequenceExecutor, dict[str, float]]:
        ex = SequenceExecutor()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(http_handler), base_url="http://test.local"
        ) as http:
            archon = ArchonClient("http://test.local", http_client=http)
            agent = BattlegroundsAgent(
                executor=ex,
                tailer=None,
                policy_mode="dual-vision",
                action_settle_s=0.01,
                max_total_steps=1,
                duplex_enabled=False,
                visual_ui_grounding=False,
                jepa_client=archon,
                jepa_causal_filter=True,
                jepa_online_train=True,
            )
            rewards = await agent.run(
                {"mode": "vm", "match_id": "vis-e2e-1"},
                base_url="http://test.local/v1",
                api_key="test-key",
                http_client=http,
            )
            return agent, ex, rewards

    agent, ex, rewards = asyncio.run(_run())
    assert len(rewards) == 1
    assert agent.jepa_score_calls == 1
    assert agent.jepa_causal_reranks == 1
    assert ex.executed_labels == ["UPGRADE"]
    assert agent.last_match_summary is not None
    assert agent.last_match_summary.step_state_changed == [True]


def _paint_leaderboard_sidebar(arr: np.ndarray, player_rank: int) -> np.ndarray:
    img = Image.fromarray(arr.copy(), mode="RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    y_centers = [0.205 + i * 0.0875 for i in range(8)]
    for idx, yc in enumerate(y_centers, start=1):
        x0, x1 = int(0.090 * w), int(0.140 * w)
        y0, y1 = int((yc - 0.028) * h), int((yc + 0.028) * h)
        border = (20, 145, 215) if idx == player_rank else (185, 32, 32)
        draw.rectangle([x0, y0, x1, y1], fill=(80, 75, 70), outline=border, width=5)
    return np.asarray(img, dtype=np.uint8)


def test_leaderboard_rank_and_pure_vision_placement_fallback():
    base = _make_synthetic_recruit_frame(shop_n=4, board_n=2, hand_n=1, gold_cur=5)
    for expected_rank in (1, 4, 7, 8):
        framed = _paint_leaderboard_sidebar(base, expected_rank)
        assert extract_leaderboard_rank(framed) == expected_rank
        hud = extract_visual_hud(framed, enable_ocr=False)
        assert hud.leaderboard_rank == expected_rank

    oracle = VisualRewardOracle(
        gamma=0.95, process_reward_weight=0.35, enable_ocr=False
    )
    rewards, infos = oracle.compute_visual_rewards(
        [VisualHudState(phase="RECRUIT", gold_cur=5, gold_max=5, leaderboard_rank=7)],
        [VisualAction(op="BUY", args=(0,))],
        ["r-place"],
        placement=7,
    )
    assert infos["r-place"]["terminal_reward"] != 0.0
    assert rewards["r-place"] < 0.0


def test_dual_vision_prompt_enforces_think_and_action_format():
    assert "<think>" in DUAL_VISION_SYSTEM_PROMPT
    assert "</think>" in DUAL_VISION_SYSTEM_PROMPT
    assert "Example:" in DUAL_VISION_SYSTEM_PROMPT

    frame = _make_synthetic_recruit_frame(
        shop_n=3, board_n=1, hand_n=4, gold_cur=0, gold_max=9, tier=2
    )
    fe = VisualFrontend(enable_ocr=False)
    out = fe.process_frame(frame)
    msgs = build_dual_vision_prompt(
        out.data_url,
        som=out.som,
        hud=out.hud,
        action_history=["BUY(0)"],
        frame_changed=False,
    )
    assert find_power_log_leakage(msgs) == []
    user_txt = msgs[1]["content"][1]["text"]
    assert "Visual HUD:" in user_txt
    assert "coins=0/9" in user_txt
    assert "Affordability:" in user_txt
    assert "<think>...</think>" in user_txt


def test_dual_vision_gold_zero_affordability_mask_reranks_buy_to_play():
    zero_gold_a = _to_jpeg(
        _paint_leaderboard_sidebar(
            _make_synthetic_recruit_frame(
                shop_n=3, board_n=1, hand_n=4, gold_cur=0, gold_max=9, tier=2
            ),
            player_rank=5,
        )
    )
    zero_gold_b = _to_jpeg(
        _paint_leaderboard_sidebar(
            _make_synthetic_recruit_frame(
                shop_n=3, board_n=2, hand_n=3, gold_cur=0, gold_max=9, tier=2
            ),
            player_rank=5,
        )
    )

    class ZeroGoldExecutor(DryRunExecutor):
        def __init__(self) -> None:
            super().__init__()
            self.seq = [zero_gold_a, zero_gold_a, zero_gold_b]
            self.idx = 0
            self.executed_labels: list[str] = []

        async def capture_frame(
            self, width: int = 640, height: int = 360, quality: int = 70
        ) -> CapturedFrame:
            raw = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            return CapturedFrame(
                jpeg_bytes=raw, width=width, height=height, timestamp=float(self.idx)
            )

        async def execute_commands(
            self, commands, *, label: str = "", pickup_drop: bool = True
        ) -> ExecutionResult:
            self.executed_labels.append(label)
            return ExecutionResult(ok=True, mode="vm")

    seen_candidates: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "id": "resp-z0",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "test-vlm",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "<think>try buy</think>\n<action>BUY(0)</action>"
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        if request.url.path == "/v1/jepa/encode":
            return httpx.Response(
                200,
                json={
                    "latent": [0.1] * 8,
                    "vision_features": [0.1] * 16,
                    "latency_ms": 1.0,
                },
            )
        if request.url.path == "/v1/jepa/score":
            body = json.loads(request.content)
            cands = body["candidates"]
            seen_candidates.append([c.get("label", "") for c in cands])
            ranked = [
                {
                    "candidate_index": i,
                    "label": c.get("label", ""),
                    "state_changed_prob": 0.85 if c.get("op") == "PLAY" else 0.70,
                    "score": 0.85 if c.get("op") == "PLAY" else 0.70,
                }
                for i, c in enumerate(cands)
            ]
            ranked.sort(key=lambda r: r["score"], reverse=True)
            return httpx.Response(200, json={"ranked": ranked, "latency_ms": 1.2})
        return httpx.Response(200, json={"step": 1, "total_loss": 0.2})

    async def _run():
        ex = ZeroGoldExecutor()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test.local"
        ) as http:
            archon = ArchonClient("http://test.local", http_client=http)
            agent = BattlegroundsAgent(
                executor=ex,
                tailer=None,
                policy_mode="dual-vision",
                action_settle_s=0.01,
                max_total_steps=1,
                duplex_enabled=False,
                visual_ui_grounding=False,
                jepa_client=archon,
                jepa_causal_filter=True,
                jepa_online_train=False,
            )
            rewards = await agent.run(
                {"mode": "vm", "match_id": "vis-zero-gold"},
                base_url="http://test.local/v1",
                api_key="test-key",
                http_client=http,
            )
            return agent, ex, rewards

    agent, ex, _rewards = asyncio.run(_run())
    assert agent.jepa_causal_reranks == 1
    assert ex.executed_labels and ex.executed_labels[0].startswith("PLAY(")
    assert seen_candidates
    assert all(
        not lbl.startswith("BUY(") and lbl not in ("REFRESH", "UPGRADE")
        for lbl in seen_candidates[0][1:]
    )


def test_dual_vision_online_jepa_balanced_replay_fires_train_step():
    f_a = _to_jpeg(
        _make_synthetic_recruit_frame(shop_n=4, board_n=2, hand_n=2, gold_cur=6)
    )
    f_b = _to_jpeg(
        _make_synthetic_recruit_frame(shop_n=3, board_n=3, hand_n=1, gold_cur=3)
    )

    class AlternatingExecutor(DryRunExecutor):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def capture_frame(
            self, width: int = 640, height: int = 360, quality: int = 70
        ) -> CapturedFrame:
            self.calls += 1
            raw = f_a if (self.calls % 3 != 0) else f_b
            return CapturedFrame(
                jpeg_bytes=raw, width=width, height=height, timestamp=float(self.calls)
            )

        async def execute_commands(
            self, commands, *, label: str = "", pickup_drop: bool = True
        ) -> ExecutionResult:
            return ExecutionResult(ok=True, mode="vm")

    train_batches: list[list[dict]] = []
    chat_n = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            chat_n["n"] += 1
            return httpx.Response(
                200,
                json={
                    "id": f"resp-rb-{chat_n['n']}",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "test-vlm",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "<think>play hand</think>\n<action>PLAY(0)</action>"
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        if request.url.path == "/v1/jepa/encode":
            return httpx.Response(
                200,
                json={
                    "latent": [0.1] * 8,
                    "vision_features": [0.1] * 16,
                    "latency_ms": 1.0,
                },
            )
        if request.url.path == "/v1/jepa/score":
            body = json.loads(request.content)
            ranked = [
                {
                    "candidate_index": i,
                    "label": c.get("label", ""),
                    "state_changed_prob": 0.75,
                    "score": 0.75,
                }
                for i, c in enumerate(body["candidates"])
            ]
            return httpx.Response(200, json={"ranked": ranked, "latency_ms": 1.0})
        if request.url.path == "/v1/jepa/train_step":
            body = json.loads(request.content)
            train_batches.append(body["transitions"])
            return httpx.Response(
                200,
                json={
                    "step": len(train_batches),
                    "total_loss": 1.25,
                    "causal_bce": 0.42,
                    "latent_std_min": 0.31,
                },
            )
        return httpx.Response(404)

    async def _run():
        ex = AlternatingExecutor()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test.local"
        ) as http:
            archon = ArchonClient("http://test.local", http_client=http)
            agent = BattlegroundsAgent(
                executor=ex,
                tailer=None,
                policy_mode="dual-vision",
                action_settle_s=0.005,
                max_total_steps=11,
                max_steps_per_turn=20,
                duplex_enabled=False,
                visual_ui_grounding=False,
                jepa_client=archon,
                jepa_causal_filter=True,
                jepa_online_train=True,
            )
            await agent.run(
                {"mode": "vm", "match_id": "vis-rb-1"},
                base_url="http://test.local/v1",
                api_key="test-key",
                http_client=http,
            )
            await agent.run(
                {"mode": "vm", "match_id": "vis-rb-2"},
                base_url="http://test.local/v1",
                api_key="test-key",
                http_client=http,
            )
            return agent

    agent = asyncio.run(_run())
    assert agent.jepa_train_steps >= 1
    assert len(train_batches) >= 1
    b0 = train_batches[0]
    assert len(b0) == 16
    n_pos = sum(1 for item in b0 if item["state_changed"])
    n_neg = len(b0) - n_pos
    assert n_pos >= 4 and n_neg >= 4
