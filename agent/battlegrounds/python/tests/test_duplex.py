from __future__ import annotations

import asyncio
import base64
import io
import math

import httpx
import pytest
from conftest import (
    REALISTIC_POWER_LOG,
    FakeArchon,
    JsonHTTPServer,
    MockOpenAI,
    assert_valid_duplex_block,
    discover_choice_lines,
    gs,
    image_bytes,
    image_urls_of,
    solid_jpeg,
    user_text_of,
)
from openai import AsyncOpenAI
from PIL import Image, ImageDraw

from skydive.archon import ArchonClient
from skydive.duplex import (
    BATTLEGROUNDS_MENU_COORDS,
    BG_INTRO_GO_COORDS,
    BG_LOBBY_PLAY_COORDS,
    BG_LOBBY_RATING_BOX_REF,
    GAME_OVER_CONTINUE_COORDS,
    HERO_CONFIRM_COORDS,
    POPUP_DISMISS_COORDS,
    SAFE_BACK_COORDS,
    TUTORIAL_OK_COORDS,
    VALID_UI_SCREENS,
    VISUAL_UI_SYSTEM_PROMPT,
    DuplexStreamController,
    FrameDiffGate,
    RollingFrameBuffer,
    apply_lobby_safety_guardrail,
    build_duplex_telemetry,
    build_hybrid_multimodal_prompt,
    build_stream_telemetry,
    build_visual_ui_prompt,
    detect_bg_lobby_play_button,
    extract_bg_lobby_rating,
    extract_placement_from_text,
    extract_rating_from_text,
    is_danger_zone,
    parse_rating_int,
    parse_ui_action,
    project_bg_lobby_rating_box,
    ui_action_to_overlay,
    validate_bilibili_room_id,
)
from skydive.executor import (
    BoardGeometry,
    CapturedFrame,
    DryRunExecutor,
    VMHttpExecutor,
    normalized_to_pixel,
    project_reference_coords,
)
from skydive.power_log import PowerLogTailer

LIVE_GEOMETRY = BoardGeometry(1920.0, 933.0)
PLAY_BBOX_X = (0.6800, 0.7612)
PLAY_BBOX_Y = (0.7111, 0.8800)
TUNNEL_URL = "https://abc-123.trycloudflare.com/stream.mjpg"


def lobby_frame_1920x933():
    w, h = 640, 360
    img = Image.new("RGB", (w, h), (42, 30, 22))
    draw = ImageDraw.Draw(img)
    draw.rectangle([int(w * 0.18), 0, int(w * 0.82), h], fill=(95, 72, 48))
    cx, cy = int(w * 0.7206), int(h * 0.7956)
    rx, ry = int(w * 0.041), int(h * 0.085)
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(40, 195, 255))
    draw.ellipse(
        [cx - rx // 2, cy - ry // 2, cx + rx // 2, cy + ry // 2],
        fill=(220, 235, 245),
    )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def rating_lobby_frame():
    img = Image.new("RGB", (640, 360), (62, 42, 24))
    px = img.load()
    for y in range(256, 317):
        for x in range(435, 487):
            if ((x - 461) / 26.0) ** 2 + ((y - 286) / 30.0) ** 2 <= 1.0:
                px[x, y] = (35, 175, 255)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def desaturated_game_over_frame():
    img = Image.new("RGB", (640, 360), (92, 88, 85))
    draw = ImageDraw.Draw(img)
    draw.ellipse([240, 100, 400, 260], fill=(130, 124, 118))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def ui_reply(screen, action, *, think="Visual check.", rating=None):
    parts = [f"<think>{think}</think>"]
    if screen is not None:
        parts.append(f"<screen>{screen}</screen>")
    if rating is not None:
        parts.append(f"<rating>{rating}</rating>")
    parts.append(f"<ui_action>{action}</ui_action>")
    return "\n".join(parts)


def summary(action):
    coords = (action.x1, action.y1) if action.kind == "click" else None
    return (action.kind, coords, action.screen)


def guarded(text, phase="lobby", geometry=None):
    return apply_lobby_safety_guardrail(
        parse_ui_action(text), phase=phase, geometry=geometry
    )


def fixed_frames(frame):
    return lambda _w, _h, _q, _step: frame


async def grounding_steps(controller, base_url, count=1, **kwargs):
    client = AsyncOpenAI(base_url=base_url, api_key="test-key", max_retries=0)
    try:
        results = []
        for _ in range(count):
            results.append(
                await controller.step_visual_ui_grounding(client, "default", **kwargs)
            )
        return results
    finally:
        await client.close()


def run_grounding(controller, content, count=1, **kwargs):
    with MockOpenAI(lambda _body: content) as vlm:
        return asyncio.run(grounding_steps(controller, vlm.url, count, **kwargs))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Desaturated crest shows 第七名 (+0).", 7),
        ("第 3 名", 3),
        ("第2名", 2),
        ("第二名 even though 1st was close", 2),
        ("Finished 1st place victory!", 1),
        ("ended 8th", 8),
        ("You placed #4 in Battlegrounds", 4),
        ("rank 5 overall", 5),
        ("Still recruiting in tavern", None),
        ("ended 9th", None),
        ("", None),
    ],
)
def test_extract_placement_reads_chinese_then_ordinal_then_place_phrases(
    text, expected
):
    assert extract_placement_from_text(text) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0, 0),
        ("0", 0),
        ("572", 572),
        (" 572 ", 572),
        ("6,420", 6420),
        (30000, 30000),
        ("30000", 30000),
    ],
)
def test_parse_rating_int_accepts_plain_ratings_in_range(raw, expected):
    assert parse_rating_int(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        None,
        True,
        False,
        -10,
        30001,
        "+95",
        "-22",
        "007",
        "30001",
        "等级 572",
    ],
)
def test_parse_rating_int_rejects_signed_padded_out_of_range_or_labelled(raw):
    assert parse_rating_int(raw) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<rating>572</rating>", 572),
        ("<RATING> 6,420 </RATING>", 6420),
        ("<rating>500</rating><rating>abc</rating>", 500),
        ("<rating>1</rating><rating>2</rating>", 2),
        ("<think>Clicked 0.72</think>", None),
        ("", None),
    ],
)
def test_extract_rating_takes_last_valid_rating_tag(text, expected):
    assert extract_rating_from_text(text) == expected


@pytest.mark.parametrize("geometry", [None, BoardGeometry(1920.0, 1080.0)])
def test_rating_box_is_reference_box_at_reference_aspect(geometry):
    assert project_bg_lobby_rating_box(geometry) == BG_LOBBY_RATING_BOX_REF


def test_rating_box_projects_horizontally_for_other_aspects():
    x0, y0, x1, y1 = project_bg_lobby_rating_box(LIVE_GEOMETRY)
    assert x0 == pytest.approx(0.6641, abs=0.001)
    assert x1 == pytest.approx(0.7764, abs=0.001)
    assert (y0, y1) == (0.18, 0.255)
    wide_x0, _, wide_x1, _ = project_bg_lobby_rating_box(BoardGeometry(1920.0, 1200.0))
    assert wide_x0 > BG_LOBBY_RATING_BOX_REF[0]
    assert wide_x1 > BG_LOBBY_RATING_BOX_REF[2]


@pytest.mark.parametrize(
    ("items", "kwargs", "expected"),
    [
        ([("572", 0.99)], {}, 572),
        ([("6,420", 0.9)], {}, 6420),
        ([("572", 0.7), ("6,420", 0.9)], {}, 6420),
        ([("57", 0.9), ("572", 0.9)], {}, 572),
        ([("等级", 0.99), ("572", 0.8)], {}, 572),
        ([("572", 0.4)], {}, None),
        ([("572", 0.4)], {"min_confidence": 0.3}, 572),
        ([("30001", 0.99)], {}, None),
        ([], {}, None),
        (None, {}, None),
    ],
)
def test_lobby_rating_ocr_picks_most_confident_valid_reading(items, kwargs, expected):
    crops = []

    def ocr(crop):
        crops.append(crop.size)
        return items

    frame = rating_lobby_frame()
    assert extract_bg_lobby_rating(frame, LIVE_GEOMETRY, ocr_fn=ocr, **kwargs) == (
        expected
    )
    assert len(crops) == 1
    assert crops[0][1] >= 64


@pytest.mark.parametrize(
    ("frame", "screen"),
    [
        (solid_jpeg((20, 20, 20)), None),
        (solid_jpeg((20, 20, 20)), "GAME_OVER"),
        (b"", "BG_LOBBY"),
        (b"not an image", "BG_LOBBY"),
        (image_bytes((20, 20, 20), (32, 20), "PNG"), "BG_LOBBY"),
    ],
)
def test_lobby_rating_ocr_skipped_without_lobby_or_usable_frame(frame, screen):
    calls = []

    def ocr(crop):
        calls.append(crop)
        return [("572", 1.0)]

    assert (
        extract_bg_lobby_rating(frame, LIVE_GEOMETRY, screen=screen, ocr_fn=ocr) is None
    )
    assert calls == []


@pytest.mark.parametrize("screen", ["BG_LOBBY", " bg_lobby "])
def test_lobby_rating_ocr_trusts_bg_lobby_screen_without_play_button(screen):
    frame = solid_jpeg((20, 20, 20))
    rating = extract_bg_lobby_rating(
        frame, LIVE_GEOMETRY, screen=screen, ocr_fn=lambda _crop: [("572", 0.9)]
    )
    assert rating == 572


def test_lobby_rating_ocr_failure_yields_none():
    def broken(_crop):
        raise RuntimeError("ocr crashed")

    assert extract_bg_lobby_rating(rating_lobby_frame(), ocr_fn=broken) is None


def test_lobby_rating_defaults_to_macos_vision_ocr(vision_ocr):
    vision_ocr.items = [("572", 0.98)]
    assert extract_bg_lobby_rating(rating_lobby_frame(), LIVE_GEOMETRY) == 572
    assert vision_ocr.calls == 1


def test_lobby_rating_default_ocr_unavailable_off_macos(monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    assert extract_bg_lobby_rating(rating_lobby_frame(), LIVE_GEOMETRY) is None


@pytest.mark.parametrize("frame", [lobby_frame_1920x933(), rating_lobby_frame()])
def test_play_button_detected_inside_live_lobby_button_bbox(frame):
    detected = detect_bg_lobby_play_button(frame, LIVE_GEOMETRY)
    assert detected is not None
    assert PLAY_BBOX_X[0] <= detected[0] <= PLAY_BBOX_X[1]
    assert PLAY_BBOX_Y[0] <= detected[1] <= PLAY_BBOX_Y[1]


@pytest.mark.parametrize(
    "frame",
    [
        desaturated_game_over_frame(),
        solid_jpeg((20, 180, 255)),
        solid_jpeg((20, 20, 20)),
        image_bytes((40, 195, 255), (32, 20), "PNG"),
        b"",
        b"not an image",
    ],
)
def test_play_button_not_detected_without_isolated_blue_button(frame):
    assert detect_bg_lobby_play_button(frame, LIVE_GEOMETRY) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "<ui_action>CLICK 0.50 0.72</ui_action>",
            ("click", 0.5, 0.72, 0.5, 0.72, "CLICK 0.50 0.72"),
        ),
        (
            "<ui_action>CLICK 0.25, 0.75</ui_action>",
            ("click", 0.25, 0.75, 0.25, 0.75, "CLICK 0.25, 0.75"),
        ),
        (
            "<UI_ACTION> click 0.123456 1 </UI_ACTION>",
            ("click", 0.1235, 1.0, 0.1235, 1.0, "click 0.123456 1"),
        ),
        (
            "<ui_action>\nCLICK 0.5\n0.5\n</ui_action>",
            ("click", 0.5, 0.5, 0.5, 0.5, "CLICK 0.5\n0.5"),
        ),
        (
            "<ui_action>DRAG 0.4 0.3 0.5 0.8</ui_action>",
            ("drag", 0.4, 0.3, 0.5, 0.8, "DRAG 0.4 0.3 0.5 0.8"),
        ),
        (
            "<ui_action>DRAG 0,0,1,1</ui_action>",
            ("drag", 0.0, 0.0, 1.0, 1.0, "DRAG 0,0,1,1"),
        ),
        (
            "<ui_action>wait</ui_action>",
            ("wait", None, None, None, None, "wait"),
        ),
        (
            "<ui_action>CLICK 0.1 0.1</ui_action> then "
            "<ui_action>CLICK 0.9 0.2</ui_action>",
            ("click", 0.9, 0.2, 0.9, 0.2, "CLICK 0.9 0.2"),
        ),
    ],
)
def test_parse_ui_action_accepts_click_drag_wait_in_unit_square(text, expected):
    action = parse_ui_action(text)
    assert action.valid is True
    assert action.error is None
    assert (
        action.kind,
        action.x1,
        action.y1,
        action.x2,
        action.y2,
        action.raw_action,
    ) == expected


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("no action tag at all", "Missing <ui_action>...</ui_action> tag"),
        ("", "Missing <ui_action>...</ui_action> tag"),
        ("<ui_action>  </ui_action>", "Empty <ui_action> body"),
        ("<ui_action>, ,</ui_action>", "Empty <ui_action> body"),
        ("<ui_action>WAIT 1</ui_action>", "WAIT takes no arguments"),
        (
            "<ui_action>CLICK 0.5</ui_action>",
            "CLICK requires exactly 2 normalized coordinates (x y)",
        ),
        (
            "<ui_action>CLICK 0.5 0.5 0.5</ui_action>",
            "CLICK requires exactly 2 normalized coordinates (x y)",
        ),
        (
            "<ui_action>CLICK 1.25 0.5</ui_action>",
            "CLICK coordinates must be finite floats in [0.0, 1.0]",
        ),
        (
            "<ui_action>CLICK nan 0.5</ui_action>",
            "CLICK coordinates must be finite floats in [0.0, 1.0]",
        ),
        (
            "<ui_action>CLICK abc 0.5</ui_action>",
            "CLICK coordinates must be finite floats in [0.0, 1.0]",
        ),
        (
            "<ui_action>DRAG 0.1 0.2 0.3</ui_action>",
            "DRAG requires exactly 4 normalized coordinates (x1 y1 x2 y2)",
        ),
        (
            "<ui_action>DRAG -0.1 0.2 0.3 0.4</ui_action>",
            "DRAG coordinates must be finite floats in [0.0, 1.0]",
        ),
        (
            "<ui_action>DRAG 0.1 0.2 0.3 inf</ui_action>",
            "DRAG coordinates must be finite floats in [0.0, 1.0]",
        ),
        (
            "<ui_action>SCROLL 0.5 0.5</ui_action>",
            "Unsupported UI action verb: 'SCROLL'",
        ),
    ],
)
def test_parse_ui_action_rejects_malformed_actions_with_reason(text, error):
    action = parse_ui_action(text)
    assert action.valid is False
    assert action.kind is None
    assert (action.x1, action.y1, action.x2, action.y2) == (None, None, None, None)
    assert action.error == error
    assert action.label == "UI_INVALID"
    assert action.think_text != ""


@pytest.mark.parametrize(
    ("tag", "screen"),
    [
        ("BG_LOBBY", "BG_LOBBY"),
        ("lobby", "BG_LOBBY"),
        ("Main Menu", "MAIN_MENU"),
        ("hero-select", "HERO_SELECT"),
        ("intro", "BG_INTRO"),
        ("Tutorial", "TUTORIAL_POPUP"),
        ("CLOSED", "DISCONNECT_POPUP"),
        ("RECONNECT_FAILED", "DISCONNECT_POPUP"),
        ("disconnected", "DISCONNECT_POPUP"),
        ("post-game", "GAME_OVER"),
        ("victory", "GAME_OVER"),
        ("DEFEAT", "GAME_OVER"),
        ("shop", "COLLECTION_OR_OTHER"),
        ("collection", "COLLECTION_OR_OTHER"),
        ("in match", "IN_MATCH"),
        ("SOMETHING_ELSE", "SOMETHING_ELSE"),
        ("   ", None),
    ],
)
def test_parse_ui_action_normalizes_screen_tag_and_aliases(tag, screen):
    action = parse_ui_action(f"<screen>{tag}</screen><ui_action>WAIT</ui_action>")
    assert action.screen == screen


def test_parse_ui_action_every_valid_screen_round_trips():
    for screen in VALID_UI_SCREENS:
        assert parse_ui_action(f"<screen>{screen}</screen>").screen == screen
    assert parse_ui_action("<ui_action>WAIT</ui_action>").screen is None


def test_parse_ui_action_keeps_screen_and_rating_even_when_invalid():
    action = parse_ui_action(
        "<screen>lobby</screen><rating>6,420</rating><ui_action>CLICK 2 2</ui_action>"
    )
    assert action.valid is False
    assert action.screen == "BG_LOBBY"
    assert action.rating == 6420
    lobby = parse_ui_action(
        "<think>Lobby ready.</think>\n<screen>BG_LOBBY</screen>\n"
        "<rating>572</rating>\n<ui_action>CLICK 0.721 0.795</ui_action>"
    )
    assert (lobby.valid, lobby.screen, lobby.rating) == (True, "BG_LOBBY", 572)


@pytest.mark.parametrize(
    ("text", "think"),
    [
        (
            "<think>Click Play button.</think>\n<ui_action>CLICK 0.50 0.72</ui_action>",
            "Click Play button.",
        ),
        (
            "I see the Play button in the Battlegrounds lobby.\n"
            "<screen>BG_LOBBY</screen>\n<ui_action>CLICK 0.65 0.72</ui_action>",
            "I see the Play button in the Battlegrounds lobby.",
        ),
        ("B" * 500 + "\n<ui_action>WAIT</ui_action>", "B" * 400),
        (
            "<think>Looking at lobby\n<ui_action>WAIT</ui_action>",
            "Looking at lobby",
        ),
        (
            "<screen>POPUP</screen>\nDismissing the quest overlay.\n"
            "<ui_action>WAIT</ui_action>",
            "Dismissing the quest overlay.",
        ),
        (
            "<screen>BG_LOBBY</screen>\n<ui_action>CLICK 0.65 0.72</ui_action>",
            "Selected action: UI CLICK (0.65, 0.72) [BG_LOBBY] "
            "(direct model output without <think> tag)",
        ),
        (
            "<think>   </think>\n<ui_action>WAIT</ui_action>",
            "Selected action: UI WAIT (direct model output without <think> tag)",
        ),
        (
            "<ui_action>DRAG 0.4 0.3 0.5 0.8</ui_action>",
            "Selected action: UI DRAG (0.40, 0.30) -> (0.50, 0.80) "
            "(direct model output without <think> tag)",
        ),
        (
            "<ui_action>SCROLL 0.5 0.5</ui_action>",
            "Selected action: UI_INVALID (SCROLL) "
            "(direct model output without <think> tag)",
        ),
        (
            "",
            "Selected action: UI_INVALID (missing <ui_action> tag) "
            "(direct model output without <think> tag)",
        ),
    ],
)
def test_parse_ui_action_always_yields_reasoning_text(text, think):
    assert parse_ui_action(text).think_text == think


def test_parse_ui_action_think_body_is_not_truncated():
    body = "x" * 600
    assert (
        parse_ui_action(f"<think>{body}</think><ui_action>WAIT</ui_action>").think_text
        == body
    )


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("<ui_action>CLICK 0.50 0.72</ui_action>", "UI CLICK (0.50, 0.72)"),
        (
            "<ui_action>DRAG 0.4 0.3 0.5 0.8</ui_action>",
            "UI DRAG (0.40, 0.30) -> (0.50, 0.80)",
        ),
        ("<ui_action>WAIT</ui_action>", "UI WAIT"),
        ("<ui_action>JUMP</ui_action>", "UI_INVALID"),
    ],
)
def test_parse_ui_action_label_describes_action(text, label):
    assert parse_ui_action(text).label == label


TUTORIAL_TEXT = ui_reply(
    "TUTORIAL_POPUP",
    "CLICK 0.42 0.61",
    think="Tutorial dialog with 好！ button blocking board.",
)
DISCONNECT_TEXT = ui_reply(
    "DISCONNECT_POPUP", "CLICK 0.50 0.55", think="游戏连接中断 / Closed popup shown."
)
QUEST_WAIT_TEXT = ui_reply(
    "POPUP", "WAIT", think="Daily quests overlay 你的任务 is shown."
)
CONTINUE_LABEL = "DISMISS GAME_OVER -> Click to Continue (点击继续)"
POPUP_LABEL = "DISMISS POPUP -> Safe top area"
MENU_LABEL = "NAV MAIN_MENU -> Battlegrounds (酒馆战棋)"
PLAY_LABEL = "NAV BG_LOBBY -> Play (开始)"
BLOCKED_LABEL = "GUARDRAIL BLOCKED (danger zone) -> WAIT"


@pytest.mark.parametrize(
    ("text", "phase", "expected"),
    [
        *[
            (
                TUTORIAL_TEXT,
                phase,
                (
                    "click",
                    TUTORIAL_OK_COORDS,
                    "TUTORIAL_POPUP",
                    True,
                    "DISMISS TUTORIAL_POPUP -> OK (好！)",
                ),
            )
            for phase in ("lobby", "hero_select", "recruiting")
        ],
        *[
            (
                DISCONNECT_TEXT,
                phase,
                (
                    "wait",
                    None,
                    "DISCONNECT_POPUP",
                    True,
                    "DISCONNECT_POPUP -> Relaunch Hearthstone",
                ),
            )
            for phase in ("lobby", "recruiting")
        ],
        *[
            (
                QUEST_WAIT_TEXT,
                phase,
                ("click", POPUP_DISMISS_COORDS, "POPUP", True, POPUP_LABEL),
            )
            for phase in ("lobby", "game_over", "recruiting")
        ],
        (
            ui_reply("POPUP", "CLICK 0.50 0.50"),
            "lobby",
            ("click", (0.5, 0.5), "POPUP", False, "UI CLICK (0.50, 0.50)"),
        ),
        (
            ui_reply("POPUP", "CLICK 0.50 0.86"),
            "game_over",
            ("click", GAME_OVER_CONTINUE_COORDS, "GAME_OVER", True, CONTINUE_LABEL),
        ),
        (
            ui_reply("POPUP", "CLICK 0.22 0.85"),
            "lobby",
            ("click", POPUP_DISMISS_COORDS, "POPUP", True, POPUP_LABEL),
        ),
        *[
            (
                ui_reply("GAME_OVER", "CLICK 0.50 0.88"),
                phase,
                ("click", GAME_OVER_CONTINUE_COORDS, "GAME_OVER", True, CONTINUE_LABEL),
            )
            for phase in ("lobby", "game_over")
        ],
        (
            ui_reply("GAME_OVER", "CLICK 0.50 0.88"),
            "recruiting",
            ("click", (0.5, 0.88), "GAME_OVER", False, "UI CLICK (0.50, 0.88)"),
        ),
        (
            ui_reply("MAIN_MENU", "CLICK 0.49 0.34"),
            "lobby",
            ("click", BATTLEGROUNDS_MENU_COORDS, "MAIN_MENU", True, MENU_LABEL),
        ),
        (
            ui_reply("MAIN_MENU", "WAIT"),
            "game_over",
            ("click", BATTLEGROUNDS_MENU_COORDS, "MAIN_MENU", True, MENU_LABEL),
        ),
        (
            ui_reply("MAIN_MENU", "CLICK 0.502 0.382"),
            "lobby",
            ("click", (0.502, 0.382), "MAIN_MENU", False, "UI CLICK (0.50, 0.38)"),
        ),
        (
            ui_reply("MAIN_MENU", "CLICK 0.49 0.34"),
            "recruiting",
            ("click", (0.49, 0.34), "MAIN_MENU", False, "UI CLICK (0.49, 0.34)"),
        ),
        (
            ui_reply("BG_INTRO", "CLICK 0.50 0.375", think="Bob splash with Let's Go."),
            "lobby",
            (
                "click",
                BG_INTRO_GO_COORDS,
                "BG_INTRO",
                True,
                "NAV BG_INTRO -> Let's Go (出发！)",
            ),
        ),
        (
            ui_reply("BG_INTRO", "CLICK 0.78 0.72", think='Shows a "开始" button.'),
            "lobby",
            ("click", (0.78, 0.72), "BG_LOBBY", True, PLAY_LABEL),
        ),
        (
            ui_reply("BG_INTRO", "CLICK 0.20 0.20", think='Shows a "开始" button.'),
            "lobby",
            ("click", BG_LOBBY_PLAY_COORDS, "BG_LOBBY", True, PLAY_LABEL),
        ),
        (
            ui_reply("BG_INTRO", "CLICK 0.78 0.72", think="开始 after 出发！ splash."),
            "lobby",
            (
                "click",
                BG_INTRO_GO_COORDS,
                "BG_INTRO",
                True,
                "NAV BG_INTRO -> Let's Go (出发！)",
            ),
        ),
        (
            ui_reply("COLLECTION_OR_OTHER", "CLICK 0.32 0.85"),
            "game_over",
            (
                "click",
                SAFE_BACK_COORDS,
                "COLLECTION_OR_OTHER",
                True,
                "SAFE ESCAPE -> Back from Collection/Other",
            ),
        ),
        (
            ui_reply(None, "CLICK 0.720 0.795", think="Lobby with 开始 button."),
            "lobby",
            ("click", (0.72, 0.795), "BG_LOBBY", True, PLAY_LABEL),
        ),
        (
            ui_reply(
                None, "CLICK 0.782 0.743", think="Ready in the Battlegrounds lobby."
            ),
            "game_over",
            ("click", (0.782, 0.743), "BG_LOBBY", True, PLAY_LABEL),
        ),
        (
            ui_reply(None, "CLICK 0.782 0.743", think="Something glows."),
            "lobby",
            ("click", (0.782, 0.743), None, False, "UI CLICK (0.78, 0.74)"),
        ),
        (
            ui_reply(None, "CLICK 0.22 0.85"),
            "lobby",
            ("wait", None, None, True, BLOCKED_LABEL),
        ),
        (
            ui_reply("IN_MATCH", "CLICK 0.22 0.85"),
            "lobby",
            ("wait", None, "IN_MATCH", True, BLOCKED_LABEL),
        ),
        (
            ui_reply("IN_MATCH", "DRAG 0.4 0.3 0.5 0.8"),
            "lobby",
            ("wait", None, "IN_MATCH", True, BLOCKED_LABEL),
        ),
        (
            ui_reply("IN_MATCH", "DRAG 0.4 0.9 0.5 0.3"),
            "game_over",
            ("wait", None, "IN_MATCH", True, BLOCKED_LABEL),
        ),
        (
            ui_reply("IN_MATCH", "CLICK 0.22 0.85"),
            "recruiting",
            ("click", (0.22, 0.85), "IN_MATCH", False, "UI CLICK (0.22, 0.85)"),
        ),
        (
            ui_reply("BG_LOBBY", "CLICK 0.65 0.82"),
            "lobby",
            ("click", (0.65, 0.82), "BG_LOBBY", False, "UI CLICK (0.65, 0.82)"),
        ),
        (
            ui_reply("HERO_SELECT", "CLICK 0.50 0.77"),
            "lobby",
            ("click", (0.5, 0.77), "HERO_SELECT", False, "UI CLICK (0.50, 0.77)"),
        ),
        (
            ui_reply("HERO_SELECT", "CLICK 0.20 0.85"),
            "lobby",
            ("wait", None, "HERO_SELECT", True, BLOCKED_LABEL),
        ),
    ],
)
def test_lobby_guardrail_routes_each_screen_to_its_safe_target(text, phase, expected):
    action = guarded(text, phase)
    assert action.valid is True
    assert (
        action.kind,
        (action.x1, action.y1) if action.kind == "click" else None,
        action.screen,
        action.guardrail_applied,
        action.label,
    ) == expected
    if action.kind == "wait":
        assert (action.x1, action.y1, action.x2, action.y2) == (None,) * 4


def test_lobby_guardrail_appends_note_to_model_reasoning():
    original = parse_ui_action(ui_reply("IN_MATCH", "CLICK 0.22 0.85", think="Bottom."))
    blocked = apply_lobby_safety_guardrail(original, phase="lobby")
    assert blocked.think_text.startswith("Bottom. | [Guardrail] ")
    assert "Blocked danger-zone" in blocked.think_text
    assert "converted to WAIT" in blocked.think_text
    menu = guarded(ui_reply("MAIN_MENU", "CLICK 0.49 0.34", think="Menu."))
    assert menu.think_text.startswith("Menu. | [Guardrail] MAIN_MENU")


def test_lobby_guardrail_passes_invalid_actions_through_unchanged():
    invalid = parse_ui_action(ui_reply("TUTORIAL_POPUP", "CLICK 2 2"))
    assert apply_lobby_safety_guardrail(invalid, phase="lobby") is invalid


@pytest.mark.parametrize(
    ("text", "reference"),
    [
        (TUTORIAL_TEXT, TUTORIAL_OK_COORDS),
        (QUEST_WAIT_TEXT, POPUP_DISMISS_COORDS),
        (ui_reply("GAME_OVER", "CLICK 0.50 0.88"), GAME_OVER_CONTINUE_COORDS),
        (ui_reply("MAIN_MENU", "CLICK 0.49 0.34"), BATTLEGROUNDS_MENU_COORDS),
        (ui_reply("BG_INTRO", "CLICK 0.50 0.375"), BG_INTRO_GO_COORDS),
        (
            ui_reply("BG_INTRO", "CLICK 0.15 0.25", think="Shows 开始 Play button."),
            BG_LOBBY_PLAY_COORDS,
        ),
        (ui_reply("COLLECTION_OR_OTHER", "CLICK 0.3 0.85"), SAFE_BACK_COORDS),
    ],
)
def test_lobby_guardrail_projects_fallback_targets_onto_window_geometry(
    text, reference
):
    action = guarded(text, geometry=LIVE_GEOMETRY)
    assert (action.x1, action.y1) == project_reference_coords(*reference, LIVE_GEOMETRY)


def test_lobby_guardrail_projected_play_fallback_lands_on_live_button():
    action = guarded(
        ui_reply("BG_INTRO", "CLICK 0.15 0.25", think="Shows 开始 Play button."),
        geometry=LIVE_GEOMETRY,
    )
    assert PLAY_BBOX_X[0] <= action.x1 <= PLAY_BBOX_X[1]


def test_lobby_guardrail_keeps_model_targets_unprojected():
    action = guarded(
        ui_reply("BG_INTRO", "CLICK 0.78 0.72", think="开始 visible."),
        geometry=LIVE_GEOMETRY,
    )
    assert (action.x1, action.y1) == (0.78, 0.72)


@pytest.mark.parametrize(
    ("x", "y", "screen", "danger"),
    [
        (0.50, 0.78, None, True),
        (0.15, 0.88, None, True),
        (0.50, 0.779, None, False),
        (0.70, 0.90, "BG_INTRO", False),
        (0.805, 0.795, "BG_LOBBY", False),
        (0.50, 0.95, " bg_lobby ", False),
        (0.50, 0.77, "HERO_SELECT", False),
        (0.50, 0.84, "HERO_SELECT", False),
        (0.50, 0.85, "HERO_SELECT", True),
        (0.20, 0.80, "HERO_SELECT", True),
        (0.20, 0.85, "MAIN_MENU", True),
        (0.30, 0.85, "COLLECTION_OR_OTHER", True),
        (0.20, 0.85, "POPUP", True),
        (math.nan, 0.90, None, False),
        (0.50, math.inf, None, False),
    ],
)
def test_danger_zone_is_bottom_band_except_lobby_intro_and_hero_confirm(
    x, y, screen, danger
):
    assert is_danger_zone(x, y, screen=screen) is danger


@pytest.mark.parametrize(
    ("text", "kind", "box"),
    [
        ("<ui_action>CLICK 0.50 0.72</ui_action>", "click", [0.46, 0.67, 0.08, 0.10]),
        (
            "<ui_action>DRAG 0.4 0.3 0.5 0.8</ui_action>",
            "drag",
            [0.35, 0.21, 0.10, 0.18],
        ),
        ("<ui_action>CLICK 0.99 0.99</ui_action>", "click", [0.95, 0.94, 0.05, 0.06]),
        ("<ui_action>CLICK 0 0</ui_action>", "click", [0.0, 0.0, 0.08, 0.10]),
    ],
)
def test_overlay_box_centers_on_target_and_stays_on_screen(text, kind, box):
    action = parse_ui_action(text)
    overlay = ui_action_to_overlay(action)
    assert overlay["kind"] == kind
    assert (overlay["x1"], overlay["y1"], overlay["x2"], overlay["y2"]) == (
        action.x1,
        action.y1,
        action.x2,
        action.y2,
    )
    assert overlay["box"] == pytest.approx(box)
    assert overlay["box"][0] + overlay["box"][2] <= 1.0 + 1e-9
    assert overlay["box"][1] + overlay["box"][3] <= 1.0 + 1e-9


@pytest.mark.parametrize(
    "text", ["<ui_action>WAIT</ui_action>", "<ui_action>CLICK 5 5</ui_action>", ""]
)
def test_overlay_absent_for_wait_and_invalid_actions(text):
    assert ui_action_to_overlay(parse_ui_action(text)) is None


def test_overlay_carries_label_screen_guardrail_and_timestamp():
    action = guarded(ui_reply("MAIN_MENU", "CLICK 0.49 0.34"))
    overlay = ui_action_to_overlay(action)
    assert overlay["label"] == MENU_LABEL
    assert overlay["screen"] == "MAIN_MENU"
    assert overlay["guardrail_applied"] is True
    assert overlay["interrupted"] is False
    assert overlay["timestamp"]
    custom = ui_action_to_overlay(
        action, label="custom", interrupted=True, timestamp="2026-01-01T00:00:00Z"
    )
    assert (custom["label"], custom["interrupted"], custom["timestamp"]) == (
        "custom",
        True,
        "2026-01-01T00:00:00Z",
    )
    telemetry = build_duplex_telemetry(overlay=overlay, last_think=action.think_text)
    assert telemetry["overlay"]["guardrail_applied"] is True
    assert telemetry["overlay"]["screen"] == "MAIN_MENU"
    assert telemetry["overlay"]["label"] == MENU_LABEL
    assert telemetry["last_think"] == action.think_text


def test_hybrid_prompt_prepends_frame_to_last_text_message():
    url = "data:image/jpeg;base64,AAAA"
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "T1 | Gold=3\nActions:\n[0] END_TURN"},
    ]
    out = build_hybrid_multimodal_prompt(messages, url)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1] == {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "T1 | Gold=3\nActions:\n[0] END_TURN"},
        ],
    }
    assert messages[1]["content"] == "T1 | Gold=3\nActions:\n[0] END_TURN"
    assert image_urls_of(out) == [url]
    assert "END_TURN" in user_text_of({"messages": out})


def test_hybrid_prompt_replaces_stale_images_and_keeps_text_blocks():
    url = "data:image/jpeg;base64,NEW"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:old"}},
                {"type": "text", "text": "a"},
                "junk",
                {"type": "text", "text": "b"},
            ],
        }
    ]
    out = build_hybrid_multimodal_prompt(messages, url)
    assert out[0]["content"] == [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]


def test_hybrid_prompt_without_messages_is_single_image_turn():
    url = "data:image/jpeg;base64,AAAA"
    assert build_hybrid_multimodal_prompt([], url) == [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": ""},
            ],
        }
    ]


@pytest.mark.parametrize(
    ("phase", "hint", "prefix"),
    [
        ("lobby", "", "Current UI phase: lobby.\n"),
        ("lobby", "   ", "Current UI phase: lobby.\n"),
        (
            "game_over",
            "  click play ",
            "Current UI phase: game_over. Context: click play\n",
        ),
    ],
)
def test_visual_prompt_is_system_rules_plus_frame_and_phase(phase, hint, prefix):
    url = "data:image/jpeg;base64,AAAA"
    messages = build_visual_ui_prompt(url, phase=phase, context_hint=hint)
    assert messages[0] == {"role": "system", "content": VISUAL_UI_SYSTEM_PROMPT}
    assert messages[1]["role"] == "user"
    image, text = messages[1]["content"]
    assert image == {"type": "image_url", "image_url": {"url": url}}
    assert text["text"].startswith(prefix)
    assert "<ui_action>" in text["text"]
    assert "MAIN_MENU" in text["text"]


def test_visual_prompt_system_message_lists_screens_disconnect_cues_and_format():
    system = build_visual_ui_prompt("data:image/jpeg;base64,AAAA")[0]["content"]
    for screen in VALID_UI_SCREENS:
        assert screen in system
    for cue in (
        "重新连接失败",
        "无法重新连接",
        "请重新启动",
        "退出游戏",
        "游戏连接中断",
        "关闭",
        "Wi-Fi X",
        "<think>",
        "<screen>",
        "<rating>",
        "<ui_action>",
        "Example:",
    ):
        assert cue in system
    assert "0.50 0.375" not in system


@pytest.mark.parametrize(
    ("room", "expected"),
    [
        (None, None),
        ("22637261", "22637261"),
        ("  12345  ", "12345"),
        (22637261, "22637261"),
    ],
)
def test_bilibili_room_id_accepts_positive_digits(room, expected):
    assert validate_bilibili_room_id(room) == expected


@pytest.mark.parametrize(
    "room",
    [
        "",
        "   ",
        "0",
        "-123",
        "abc",
        "123abc",
        "123?foo=1",
        "https://live.bilibili.com/123",
        0,
        -5,
        True,
        False,
    ],
)
def test_bilibili_room_id_rejects_non_positive_or_non_numeric(room):
    with pytest.raises(ValueError):
        validate_bilibili_room_id(room)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, None),
        ({"youtube_video_id": "   "}, None),
        ({"live_mjpeg_url": "javascript:alert(1)"}, None),
        ({"provider": "twitch"}, None),
        (
            {"bilibili_room_id": "22637261"},
            {
                "provider": "bilibili",
                "bilibili_room_id": "22637261",
                "youtube_video_id": None,
            },
        ),
        (
            {"bilibili_room_id": 22637261},
            {
                "provider": "bilibili",
                "bilibili_room_id": "22637261",
                "youtube_video_id": None,
            },
        ),
        (
            {"youtube_video_id": " dQw4w9WgXcQ "},
            {
                "provider": "youtube",
                "bilibili_room_id": None,
                "youtube_video_id": "dQw4w9WgXcQ",
            },
        ),
        (
            {"bilibili_room_id": "22637261", "youtube_video_id": "dQw4w9WgXcQ"},
            {
                "provider": "bilibili",
                "bilibili_room_id": "22637261",
                "youtube_video_id": "dQw4w9WgXcQ",
            },
        ),
        (
            {"bilibili_room_id": "22637261", "provider": "youtube"},
            {
                "provider": "youtube",
                "bilibili_room_id": "22637261",
                "youtube_video_id": None,
            },
        ),
        (
            {"live_mjpeg_url": f"  {TUNNEL_URL} "},
            {
                "provider": "mjpeg",
                "bilibili_room_id": None,
                "youtube_video_id": None,
                "live_mjpeg_url": TUNNEL_URL,
            },
        ),
        (
            {"bilibili_room_id": "1", "live_mjpeg_url": TUNNEL_URL},
            {
                "provider": "bilibili",
                "bilibili_room_id": "1",
                "youtube_video_id": None,
                "live_mjpeg_url": TUNNEL_URL,
            },
        ),
        (
            {"bilibili_room_id": "1", "live_mjpeg_url": "http://localhost/x"},
            {"provider": "bilibili", "bilibili_room_id": "1", "youtube_video_id": None},
        ),
    ],
)
def test_stream_telemetry_picks_provider_and_keeps_only_valid_sources(kwargs, expected):
    assert build_stream_telemetry(**kwargs) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bilibili_room_id": "room-abc"},
        {"bilibili_room_id": "22637261", "provider": "twitch"},
    ],
)
def test_stream_telemetry_rejects_bad_room_or_provider(kwargs):
    with pytest.raises(ValueError):
        build_stream_telemetry(**kwargs)


def test_duplex_telemetry_without_inputs_is_an_idle_snapshot():
    assert build_duplex_telemetry() == {
        "enabled": True,
        "capture_hz": 2.5,
        "vision_latency_ms": 0,
        "frame_diff": 0.0,
        "interrupts": 0,
        "multimodal_train": False,
        "visual_mode": "hybrid",
        "overlay": None,
        "last_think": "",
    }


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"capture_hz": 2.3456}, {"capture_hz": 2.35}),
        ({"vision_latency_ms": 12.6}, {"vision_latency_ms": 13}),
        ({"vision_latency_ms": -5.0}, {"vision_latency_ms": 0}),
        ({"frame_diff": 0.123456}, {"frame_diff": 0.1235}),
        ({"frame_diff": -0.2}, {"frame_diff": 0.0}),
        ({"interrupts": -3}, {"interrupts": 0}),
        (
            {"enabled": 0, "multimodal_train": 1},
            {"enabled": False, "multimodal_train": True},
        ),
        ({"last_think": "  hi \n"}, {"last_think": "hi"}),
        ({"last_think": None}, {"last_think": ""}),
        ({"visual_mode": "visual"}, {"visual_mode": "visual"}),
    ],
)
def test_duplex_telemetry_coerces_scalar_fields(kwargs, expected):
    telemetry = build_duplex_telemetry(**kwargs)
    assert {key: telemetry[key] for key in expected} == expected


def test_duplex_telemetry_clamps_overlay_and_fills_defaults():
    overlay = build_duplex_telemetry(overlay={"x1": 1.5, "y1": -0.2})["overlay"]
    assert {k: v for k, v in overlay.items() if k != "timestamp"} == {
        "kind": "click",
        "x1": 1.0,
        "y1": 0.0,
        "x2": 1.0,
        "y2": 0.0,
        "box": [0.96, 0.0, 0.08, 0.10],
        "label": "",
        "interrupted": False,
        "screen": None,
        "guardrail_applied": False,
    }
    assert overlay["timestamp"]


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ([-1.0, 0.5, 2.0, 0.1], [0.0, 0.5, 1.0, 0.1]),
        ([0.1, 0.2], [0.46, 0.45, 0.08, 0.10]),
        (None, [0.46, 0.45, 0.08, 0.10]),
    ],
)
def test_duplex_telemetry_overlay_box_clamped_or_derived(box, expected):
    overlay = build_duplex_telemetry(
        overlay={"kind": "drag", "x1": 0.5, "y1": 0.5, "box": box, "screen": "X"}
    )["overlay"]
    assert overlay["box"] == pytest.approx(expected)
    assert (overlay["kind"], overlay["screen"]) == ("drag", "X")


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        (
            {"bilibili_room_id": "22637261"},
            {
                "provider": "bilibili",
                "bilibili_room_id": "22637261",
                "youtube_video_id": None,
            },
        ),
        ({}, None),
        ({"live_mjpeg_url": "javascript:alert(1)"}, None),
        ("not-a-dict", None),
    ],
)
def test_duplex_telemetry_embeds_stream_only_when_valid(stream, expected):
    telemetry = build_duplex_telemetry(stream=stream)
    assert telemetry.get("stream") == expected


def test_frame_diff_gate_classifies_initial_static_motion_scene_cut_and_idle():
    gate = FrameDiffGate(
        threshold=0.025, scene_cut_threshold=0.12, max_idle_interval_s=4.0
    )
    dark = solid_jpeg((30, 30, 30))
    slight = solid_jpeg((45, 45, 45))
    bright = solid_jpeg((230, 230, 230))
    results = [
        gate.evaluate(dark, timestamp=10.0),
        gate.evaluate(dark, timestamp=10.5),
        gate.evaluate(slight, timestamp=11.0),
        gate.evaluate(bright, timestamp=11.4),
        gate.evaluate(bright, timestamp=16.0),
    ]
    assert [(r.reason, r.accepted, r.scene_cut) for r in results] == [
        ("initial", True, False),
        ("static", False, False),
        ("motion", True, False),
        ("scene_cut", True, True),
        ("max_idle", True, False),
    ]
    assert [r.timestamp for r in results] == [10.0, 10.5, 11.0, 11.4, 16.0]
    assert results[0].diff == 1.0
    assert results[1].diff < 0.005
    assert 0.025 <= results[2].diff < 0.12
    assert results[3].diff >= 0.12


def test_frame_diff_gate_compares_against_last_accepted_frame_and_resets():
    gate = FrameDiffGate(threshold=0.025, max_idle_interval_s=100.0)
    base = solid_jpeg((30, 30, 30))
    assert gate.evaluate(base, timestamp=0.0).reason == "initial"
    assert gate.evaluate(solid_jpeg((34, 34, 34)), timestamp=1.0).accepted is False
    assert gate.evaluate(solid_jpeg((36, 36, 36)), timestamp=2.0).accepted is False
    assert gate.evaluate(solid_jpeg((38, 38, 38)), timestamp=3.0).reason == "motion"
    gate.reset()
    assert gate.evaluate(solid_jpeg((38, 38, 38)), timestamp=4.0).reason == "initial"


@pytest.mark.parametrize("max_frames", [0, -1])
def test_rolling_buffer_requires_capacity(max_frames):
    with pytest.raises(ValueError):
        RollingFrameBuffer(max_frames=max_frames)


def test_rolling_buffer_keeps_latest_frames_with_monotonic_seq():
    buf = RollingFrameBuffer(max_frames=2)
    assert buf.latest() is None and len(buf) == 0
    frames = [
        CapturedFrame(
            jpeg_bytes=solid_jpeg((i * 50, 0, 0)),
            width=640,
            height=360,
            timestamp=float(i),
        )
        for i in range(3)
    ]
    pushed = [
        buf.push(frame, diff=0.05 * (i + 1), scene_cut=(i == 2))
        for i, frame in enumerate(frames)
    ]
    assert [p.seq for p in pushed] == [1, 2, 3]
    assert len(buf) == 2
    assert [f.seq for f in buf.frames()] == [2, 3]
    latest = buf.latest()
    assert (latest.seq, latest.scene_cut, latest.timestamp) == (3, True, 2.0)
    assert latest.diff == pytest.approx(0.15)
    assert buf.push(frames[0], diff=0.0, timestamp=99.0).timestamp == 99.0
    buf.clear()
    assert buf.latest() is None and len(buf) == 0


@pytest.mark.parametrize("capture_hz", [0.0, -1.0])
def test_controller_requires_positive_capture_rate(capture_hz):
    with pytest.raises(ValueError, match="capture_hz must be > 0"):
        DuplexStreamController(DryRunExecutor(), capture_hz=capture_hz)


def test_controller_perception_runs_decoupled_and_barges_in_on_scene_cut():
    dark = solid_jpeg((20, 20, 20))
    bright = solid_jpeg((240, 240, 240))
    frames = [dark, dark, bright, bright, bright]

    def provider(_w, _h, _q, step):
        return frames[min(step, len(frames) - 1)]

    async def scenario():
        executor = DryRunExecutor(simulated_action_delay_s=0.4, frame_provider=provider)
        decisions = []

        async def on_decision(buffered):
            if buffered is not None:
                decisions.append(buffered.seq)

        controller = DuplexStreamController(
            executor,
            capture_hz=40.0,
            diff_gate=FrameDiffGate(threshold=0.025, scene_cut_threshold=0.12),
            on_decision=on_decision,
        )
        async with controller:
            assert controller.running is True
            await asyncio.sleep(0.03)
            async with controller.action_guard():
                assert controller.action_in_flight is True
                result = await executor.drag(300.0, 260.0, 640.0, 620.0)
            assert controller.action_in_flight is False
        assert controller.running is False
        return executor, controller, decisions, result

    executor, controller, decisions, result = asyncio.run(scenario())
    assert result.ok is True
    assert result.interrupted is True
    assert executor.interrupt_count >= 1
    assert controller.interrupt_count >= 1
    assert any(ev.reason == "scene_cut" for ev in controller.interrupt_events)
    assert controller.frames_captured >= 3
    assert len(decisions) >= 1


def test_controller_perceive_once_counts_accepted_and_skipped_frames():
    frames = [
        solid_jpeg((20, 20, 20)),
        solid_jpeg((20, 20, 20)),
        solid_jpeg((240, 240, 240)),
    ]
    executor = DryRunExecutor(frame_provider=lambda _w, _h, _q, step: frames[step])
    controller = DuplexStreamController(executor)

    async def scenario():
        return [await controller.perceive_once() for _ in frames]

    first, skipped, cut = asyncio.run(scenario())
    assert (first.seq, first.diff, first.scene_cut) == (1, 1.0, False)
    assert skipped is None
    assert (cut.seq, cut.scene_cut) == (2, True)
    assert (
        controller.frames_captured,
        controller.frames_accepted,
        controller.frames_skipped,
    ) == (3, 2, 1)
    assert controller.last_frame_diff == cut.diff
    assert controller.frame_buffer.latest() is cut
    assert controller.interrupt_count == 0
    assert executor.interrupt_count == 0


@pytest.mark.parametrize(
    ("lines", "reason", "phase"),
    [
        (
            [gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=1")],
            "phase_transition:recruiting->combat",
            "combat",
        ),
        (discover_choice_lines(), "discover_popup", "recruiting"),
    ],
)
@pytest.mark.parametrize("in_flight", [True, False])
def test_controller_barges_in_on_power_log_events_only_during_actions(
    tmp_path, lines, reason, phase, in_flight
):
    log = tmp_path / "Power.log"
    log.write_text(REALISTIC_POWER_LOG + "\n", encoding="utf-8")
    executor = DryRunExecutor(frame_provider=fixed_frames(solid_jpeg((40, 40, 40))))
    controller = DuplexStreamController(
        executor, tailer=PowerLogTailer(log, from_end=False)
    )

    async def scenario():
        await controller.perceive_once()
        with log.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        if in_flight:
            async with controller.action_guard():
                await controller.perceive_once()
        else:
            await controller.perceive_once()

    asyncio.run(scenario())
    expected = [(reason, phase)] if in_flight else []
    assert [(e.reason, e.phase) for e in controller.interrupt_events] == expected
    assert executor.interrupt_count == len(expected)
    assert controller.interrupt_count == len(expected)


def test_controller_phase_barge_in_survives_frame_capture_failure(tmp_path):
    log = tmp_path / "Power.log"
    log.write_text(REALISTIC_POWER_LOG + "\n", encoding="utf-8")
    broken = {"on": False}
    frame = solid_jpeg((40, 40, 40))

    def provider(_w, _h, _q, _step):
        if broken["on"]:
            raise OSError("capture failed")
        return frame

    executor = DryRunExecutor(frame_provider=provider)
    controller = DuplexStreamController(
        executor, tailer=PowerLogTailer(log, from_end=False)
    )

    async def scenario():
        await controller.perceive_once()
        broken["on"] = True
        with log.open("a", encoding="utf-8") as fh:
            fh.write(
                gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=1") + "\n"
            )
        async with controller.action_guard():
            return await controller.perceive_once()

    assert asyncio.run(scenario()) is None
    assert [e.reason for e in controller.interrupt_events] == [
        "phase_transition:recruiting->combat"
    ]
    assert controller.consecutive_frame_failures == 1


def test_controller_trigger_barge_in_interrupts_executor_and_records_event():
    executor = DryRunExecutor()
    controller = DuplexStreamController(executor)
    reply = asyncio.run(
        controller.trigger_barge_in("manual", frame_diff=0.3, phase="combat")
    )
    assert reply == {
        "ok": True,
        "interrupted": True,
        "was_active": False,
        "interrupt_count": 1,
    }
    [event] = controller.interrupt_events
    assert (event.reason, event.frame_diff, event.phase) == ("manual", 0.3, "combat")
    assert controller.interrupt_count == 1


def test_controller_counts_consecutive_vm_frame_failures_until_recovery():
    frame_b64 = base64.b64encode(solid_jpeg((60, 60, 60))).decode("ascii")
    served = {"n": 0}

    def handler(request):
        if request["path"] != "/frame":
            return 404, {"error": "not found"}
        served["n"] += 1
        if served["n"] <= 2:
            return 500, {"error": "capture failed"}
        return 200, {"image_b64": frame_b64, "width": 640, "height": 360}

    async def scenario(url):
        executor = VMHttpExecutor(url, token="tok")
        try:
            controller = DuplexStreamController(executor, capture_hz=40.0)
            first = await controller.ensure_latest_frame()
            after_first = controller.consecutive_frame_failures
            second = await controller.perceive_once()
            after_second = controller.consecutive_frame_failures
            third = await controller.perceive_once()
            return first, after_first, second, after_second, third, controller
        finally:
            await executor.aclose()

    with JsonHTTPServer(handler) as vm:
        first, after_first, second, after_second, third, controller = asyncio.run(
            scenario(vm.url)
        )
    assert (first, after_first) == (None, 1)
    assert (second, after_second) == (None, 2)
    assert third is not None and third.seq == 1
    assert controller.consecutive_frame_failures == 0
    assert controller.frames_captured == 1


def test_controller_ensure_latest_frame_reuses_buffer_unless_forced():
    executor = DryRunExecutor()
    controller = DuplexStreamController(executor)

    async def scenario():
        fresh = await DuplexStreamController(DryRunExecutor()).ensure_latest_frame(
            force=True
        )
        perceived = await controller.perceive_once()
        reused = await controller.ensure_latest_frame()
        forced = await controller.ensure_latest_frame(force=True)
        return fresh, perceived, reused, forced

    fresh, perceived, reused, forced = asyncio.run(scenario())
    assert (fresh.seq, fresh.diff, fresh.scene_cut) == (1, 0.0, False)
    assert reused is perceived
    assert (forced.seq, forced.diff, forced.scene_cut) == (2, perceived.diff, False)
    assert forced.frame.jpeg_bytes != perceived.frame.jpeg_bytes
    assert (controller.frames_captured, controller.frames_accepted) == (2, 2)


@pytest.mark.parametrize(
    ("geometry", "text", "target"),
    [
        (
            BoardGeometry(1920.0, 933.0, 10.0, 20.0),
            ui_reply("BG_LOBBY", "CLICK 0.721 0.796"),
            (0.721, 0.796),
        ),
        (
            BoardGeometry(2560.0, 1080.0, 0.0, 0.0),
            ui_reply("BG_LOBBY", "CLICK 0.691 0.795"),
            (0.691, 0.795),
        ),
        (
            BoardGeometry(1920.0, 933.0, 10.0, 20.0),
            ui_reply("MAIN_MENU", "CLICK 0.502 0.382"),
            (0.502, 0.382),
        ),
        (
            BoardGeometry(1920.0, 933.0, 10.0, 20.0),
            ui_reply("HERO_SELECT", "CLICK 0.44 0.50"),
            (0.44, 0.50),
        ),
        (
            BoardGeometry(1920.0, 933.0, 10.0, 20.0),
            ui_reply("POPUP", "CLICK 0.52 0.15"),
            (0.52, 0.15),
        ),
        (
            BoardGeometry(1920.0, 933.0, 10.0, 20.0),
            ui_reply(None, "CLICK 0.720 0.795", think="Lobby with 开始 button."),
            (0.720, 0.795),
        ),
        (
            BoardGeometry(1000.0, 500.0, 100.0, 50.0),
            ui_reply(None, "CLICK 0.50 0.72"),
            (0.5, 0.72),
        ),
    ],
)
def test_execute_ui_action_maps_viewport_coords_to_pixels_without_reprojection(
    geometry, text, target
):
    executor = DryRunExecutor(geometry=geometry)
    controller = DuplexStreamController(executor)
    action = guarded(text, geometry=geometry)
    result = asyncio.run(controller.execute_ui_action(action))
    [cmd] = executor.history
    assert cmd.kind == "click"
    assert cmd.x1 == pytest.approx(
        round(geometry.offset_x + target[0] * geometry.width, 2)
    )
    assert cmd.y1 == pytest.approx(
        round(geometry.offset_y + target[1] * geometry.height, 2)
    )
    overlay = result.detail["normalized_overlay"]
    assert (overlay["x1"], overlay["y1"]) == pytest.approx(target)
    assert overlay["screen"] == action.screen
    assert overlay["guardrail_applied"] is action.guardrail_applied
    assert controller.last_overlay is overlay


def test_execute_ui_action_drag_maps_both_endpoints():
    geometry = BoardGeometry(1000.0, 500.0, 100.0, 50.0)
    executor = DryRunExecutor(geometry=geometry)
    controller = DuplexStreamController(executor)
    action = parse_ui_action(ui_reply("IN_MATCH", "DRAG 0.4 0.3 0.5 0.8"))
    result = asyncio.run(controller.execute_ui_action(action))
    [cmd] = executor.history
    assert (cmd.kind, cmd.x1, cmd.y1, cmd.x2, cmd.y2) == (
        "drag",
        500.0,
        200.0,
        600.0,
        450.0,
    )
    overlay = result.detail["normalized_overlay"]
    assert (
        overlay["kind"],
        overlay["x1"],
        overlay["y1"],
        overlay["x2"],
        overlay["y2"],
    ) == (
        "drag",
        0.4,
        0.3,
        0.5,
        0.8,
    )
    assert overlay["screen"] == "IN_MATCH"


@pytest.mark.parametrize(
    "text",
    [
        ui_reply("DISCONNECT_POPUP", "WAIT"),
        ui_reply("DISCONNECT_POPUP", "CLICK 7 7"),
    ],
)
def test_execute_ui_action_wait_or_invalid_sends_nothing(text):
    executor = DryRunExecutor()
    controller = DuplexStreamController(executor)
    result = asyncio.run(controller.execute_ui_action(parse_ui_action(text)))
    assert result.ok is True
    assert result.detail == {
        "ui_action": "wait",
        "screen": "DISCONNECT_POPUP",
        "guardrail_applied": False,
    }
    assert executor.history == []
    assert controller.last_overlay is None


def test_visual_step_executes_grounded_click_and_reports_overlay():
    geometry = BoardGeometry(1000.0, 500.0, 100.0, 50.0)
    executor = DryRunExecutor(geometry=geometry)
    controller = DuplexStreamController(executor, capture_hz=10.0)
    [res] = run_grounding(
        controller,
        "<think>Click Play button.</think>\n<ui_action>CLICK 0.50 0.72</ui_action>",
        phase="lobby",
        context_hint="click play",
    )
    assert res["ok"] is True
    assert res["visual_mode"] == "visual"
    assert res["response_id"]
    assert (res["parsed"].kind, res["parsed"].x1, res["parsed"].y1) == (
        "click",
        0.5,
        0.72,
    )
    assert res["think_text"] == "Click Play button."
    assert (res["stuck_recovery"], res["needs_force_restart"]) == (False, False)
    [cmd] = executor.history
    assert (cmd.kind, cmd.x1, cmd.y1) == ("click", 600.0, 410.0)
    assert res["overlay"] is controller.last_overlay
    telemetry = controller.telemetry_dict(multimodal_train=True, visual_mode="visual")
    assert_valid_duplex_block(telemetry)
    assert (telemetry["overlay"]["x1"], telemetry["overlay"]["y1"]) == (0.5, 0.72)
    assert telemetry["last_think"] == "Click Play button."
    assert telemetry["capture_hz"] == 10.0
    assert telemetry["visual_mode"] == "visual"
    assert "stream" not in telemetry
    streamed = controller.telemetry_dict(
        stream={"bilibili_room_id": "22637261"}, last_think="override"
    )
    assert streamed["stream"]["provider"] == "bilibili"
    assert streamed["last_think"] == "override"


def test_visual_step_sends_frame_with_visual_prompt():
    executor = DryRunExecutor()
    controller = DuplexStreamController(executor)
    with MockOpenAI(lambda _body: ui_reply("IN_MATCH", "WAIT")) as vlm:
        asyncio.run(
            grounding_steps(
                controller,
                vlm.url,
                phase="recruiting",
                context_hint="board",
                temperature=0.3,
                top_p=0.5,
                max_tokens=64,
            )
        )
        [body] = vlm.bodies
    frame_url = controller.frame_buffer.latest().frame.data_url
    assert body["messages"] == build_visual_ui_prompt(
        frame_url, phase="recruiting", context_hint="board"
    )
    assert frame_url.startswith("data:image/jpeg;base64,")
    assert (body["model"], body["temperature"], body["top_p"], body["max_tokens"]) == (
        "default",
        0.3,
        0.5,
        64,
    )


@pytest.mark.parametrize(
    ("kwargs", "adapter", "record", "outcome"),
    [
        ({}, "base", "0", "skipped_base"),
        ({"use_base_model": False}, None, "0", "skipped_opt_out"),
        ({"skip_rl_record": False}, "base", None, "skipped_base"),
        (
            {"use_base_model": False, "skip_rl_record": False},
            None,
            None,
            "skipped_temperature",
        ),
    ],
)
def test_visual_step_routes_to_base_adapter_and_skips_rl_recording_by_default(
    vision_ocr, kwargs, adapter, record, outcome
):
    reply = (
        "<think>Battlegrounds lobby with 开始 button visible.</think>\n"
        "<ui_action>CLICK 0.782 0.743</ui_action>"
    )
    controller = DuplexStreamController(DryRunExecutor())
    with FakeArchon(responder=lambda _body: reply) as fake:
        [res] = asyncio.run(
            grounding_steps(controller, f"{fake.url}/v1", phase="lobby", **kwargs)
        )
        [call] = fake.chat
        assert fake.open == set()
        assert fake.rejected == []
    assert call["headers"].get("x-archon-adapter") == adapter
    assert call["headers"].get("x-archon-record") == record
    assert call["outcome"] == outcome
    assert call["body"]["temperature"] == pytest.approx(0.15)
    assert call["body"]["top_p"] == pytest.approx(0.9)
    assert call["body"]["max_tokens"] == 120
    assert "repetition_penalty" not in call["body"]
    assert res["ok"] is True
    assert res["screen"] == "BG_LOBBY"
    assert (res["parsed"].x1, res["parsed"].y1) == (0.782, 0.743)


@pytest.mark.parametrize(
    ("server", "kwargs", "status"),
    [
        ("archon", {"repetition_penalty": 1.05}, "400"),
        ("openai", {}, "503"),
    ],
)
def test_visual_step_inference_failure_reports_error_without_acting(
    server, kwargs, status
):
    executor = DryRunExecutor()
    controller = DuplexStreamController(executor)
    if server == "archon":
        with FakeArchon() as fake:
            [res] = asyncio.run(
                grounding_steps(controller, f"{fake.url}/v1", phase="lobby", **kwargs)
            )
            assert fake.rejected[0]["body"]["repetition_penalty"] == pytest.approx(1.05)
            assert fake.chat == []
    else:
        with MockOpenAI(lambda _body: (503, {"error": {"message": "busy"}})) as vlm:
            [res] = asyncio.run(grounding_steps(controller, vlm.url, **kwargs))
    assert res["ok"] is False
    assert status in str(res["error"])
    assert res["think_text"].startswith("[Visual UI error] ")
    assert controller.last_think == res["think_text"]
    assert (res["parsed"], res["execution"], res["overlay"], res["rating"]) == (
        None,
        None,
        None,
        None,
    )
    assert executor.history == []


def test_visual_step_without_frame_reports_frame_error_and_skips_inference():
    def broken(_w, _h, _q, _step):
        raise OSError("capture failed")

    controller = DuplexStreamController(DryRunExecutor(frame_provider=broken))
    with MockOpenAI() as vlm:
        [res] = asyncio.run(grounding_steps(controller, vlm.url, force=True))
        assert vlm.bodies == []
    assert res["ok"] is False
    assert res["frame_error"] is True
    assert res["error"] == "No frame available for visual UI grounding"
    assert res["needs_force_restart"] is False
    assert controller.consecutive_frame_failures == 2


def test_visual_step_waits_when_screen_not_allowed():
    executor = DryRunExecutor()
    controller = DuplexStreamController(executor)
    [res] = run_grounding(
        controller,
        ui_reply("MAIN_MENU", "CLICK 0.50 0.375"),
        phase="hero_select",
        allow_screens=("HERO_SELECT",),
    )
    assert res["ok"] is True
    assert (res["parsed"].kind, res["screen"]) == ("wait", "MAIN_MENU")
    assert res["execution"].detail == {
        "ui_action": "wait",
        "screen": "MAIN_MENU",
        "guardrail_applied": False,
    }
    assert res["overlay"] is None
    assert executor.history == []


def test_visual_step_without_execute_only_plans():
    executor = DryRunExecutor()
    controller = DuplexStreamController(executor)
    [res] = run_grounding(
        controller,
        ui_reply("IN_MATCH", "CLICK 0.30 0.40", think="Board."),
        phase="recruiting",
        execute=False,
    )
    assert res["ok"] is True
    assert res["execution"] is None
    assert executor.history == []
    assert (res["overlay"]["kind"], res["overlay"]["x1"], res["overlay"]["y1"]) == (
        "click",
        0.3,
        0.4,
    )
    assert controller.last_think == "Board."
    assert controller.last_overlay is None


@pytest.mark.parametrize("screen", ["GAME_OVER", "BG_INTRO", "POPUP", None])
def test_visual_guard_retags_misread_screen_when_play_button_visible(
    vision_ocr, screen
):
    lobby = lobby_frame_1920x933()
    executor = DryRunExecutor(
        geometry=LIVE_GEOMETRY, frame_provider=fixed_frames(lobby)
    )
    controller = DuplexStreamController(executor)
    [res] = run_grounding(
        controller, ui_reply(screen, "CLICK 0.20 0.50"), phase="lobby", force=True
    )
    detected = detect_bg_lobby_play_button(lobby, LIVE_GEOMETRY)
    assert res["screen"] == "BG_LOBBY"
    assert (res["parsed"].x1, res["parsed"].y1) == detected
    assert PLAY_BBOX_X[0] <= detected[0] <= PLAY_BBOX_X[1]
    assert PLAY_BBOX_Y[0] <= detected[1] <= PLAY_BBOX_Y[1]
    assert res["parsed"].label == "VISUAL GUARD BG_LOBBY -> Play (开始)"
    assert res["guardrail_applied"] is True
    assert "[VisualGuard]" in res["think_text"]
    [cmd] = executor.history
    assert (cmd.x1, cmd.y1) == normalized_to_pixel(*detected, LIVE_GEOMETRY).as_tuple()


@pytest.mark.parametrize(
    ("phase", "allow_screens", "frame"),
    [
        ("recruiting", None, lobby_frame_1920x933()),
        ("lobby", ("GAME_OVER",), lobby_frame_1920x933()),
        ("lobby", None, desaturated_game_over_frame()),
    ],
)
def test_visual_guard_needs_unrestricted_lobby_phase_and_visible_button(
    phase, allow_screens, frame
):
    executor = DryRunExecutor(
        geometry=LIVE_GEOMETRY, frame_provider=fixed_frames(frame)
    )
    controller = DuplexStreamController(executor)
    [res] = run_grounding(
        controller,
        ui_reply("GAME_OVER", "CLICK 0.20 0.50"),
        phase=phase,
        allow_screens=allow_screens,
        force=True,
    )
    assert res["screen"] == "GAME_OVER"
    assert "[VisualGuard]" not in res["think_text"]


@pytest.mark.parametrize(
    ("ocr_items", "reply", "rating", "ocr_calls"),
    [
        ([("572", 0.98)], ui_reply("GAME_OVER", "CLICK 0.20 0.50"), 572, 1),
        ([], ui_reply("BG_LOBBY", "CLICK 0.721 0.795", rating="640"), 640, 1),
        (
            [("572", 0.98)],
            ui_reply("BG_LOBBY", "CLICK 0.721 0.795", rating="640"),
            572,
            1,
        ),
        ([], ui_reply("BG_LOBBY", "CLICK 0.721 0.795"), None, 1),
        (
            [("572", 0.98)],
            ui_reply("HERO_SELECT", "CLICK 0.3 0.4", rating="640"),
            None,
            0,
        ),
    ],
)
def test_visual_step_reads_lobby_rating_by_ocr_with_model_fallback(
    vision_ocr, ocr_items, reply, rating, ocr_calls
):
    vision_ocr.items = ocr_items
    executor = DryRunExecutor(
        geometry=LIVE_GEOMETRY, frame_provider=fixed_frames(rating_lobby_frame())
    )
    controller = DuplexStreamController(
        executor, diff_gate=FrameDiffGate(max_idle_interval_s=0.0)
    )
    [res] = run_grounding(controller, reply, phase="lobby", force=True)
    assert res["ok"] is True
    assert res["rating"] == rating
    assert vision_ocr.calls == ocr_calls


PLAY = BG_LOBBY_PLAY_COORDS
MENU = BATTLEGROUNDS_MENU_COORDS
TUTORIAL = TUTORIAL_OK_COORDS


@pytest.mark.parametrize(
    ("reply", "steps", "recoveries"),
    [
        (
            ui_reply("GAME_OVER", "CLICK 0.20 0.50"),
            15,
            [
                ("click", PLAY, "BG_LOBBY"),
                ("click", MENU, "MAIN_MENU"),
                ("click", TUTORIAL, "TUTORIAL_POPUP"),
                ("click", POPUP_DISMISS_COORDS, "POPUP"),
                ("click", SAFE_BACK_COORDS, "COLLECTION_OR_OTHER"),
            ],
        ),
        (
            ui_reply("BG_LOBBY", "CLICK 0.50 0.375"),
            9,
            [
                ("click", PLAY, "BG_LOBBY"),
                ("click", BG_INTRO_GO_COORDS, "BG_INTRO"),
                ("click", TUTORIAL, "TUTORIAL_POPUP"),
            ],
        ),
        (
            ui_reply("BG_INTRO", "CLICK 0.50 0.375"),
            9,
            [
                ("click", PLAY, "BG_LOBBY"),
                ("click", TUTORIAL, "TUTORIAL_POPUP"),
                ("wait", None, "BG_INTRO"),
            ],
        ),
        (
            ui_reply("HERO_SELECT", "CLICK 0.30 0.40"),
            9,
            [
                ("click", HERO_CONFIRM_COORDS, "HERO_SELECT"),
                ("click", TUTORIAL, "TUTORIAL_POPUP"),
                ("wait", None, "HERO_SELECT"),
            ],
        ),
        (
            ui_reply("IN_MATCH", "CLICK 0.30 0.40"),
            9,
            [
                ("click", TUTORIAL, "TUTORIAL_POPUP"),
                ("wait", None, "IN_MATCH"),
                ("click", TUTORIAL, "TUTORIAL_POPUP"),
            ],
        ),
    ],
)
def test_stuck_guard_rotates_screen_specific_recovery_targets(
    vision_ocr, reply, steps, recoveries
):
    executor = DryRunExecutor()
    controller = DuplexStreamController(executor, stuck_click_threshold=3)
    results = run_grounding(controller, reply, steps, phase="lobby", force=True)
    fired = [i for i, r in enumerate(results) if r["stuck_recovery"]]
    assert fired == list(range(2, steps, 3))
    assert [summary(results[i]["parsed"]) for i in fired] == recoveries
    for i in fired:
        assert "[StuckGuard]" in results[i]["think_text"]
        assert results[i]["guardrail_applied"] is True
        assert results[i]["parsed"].label.startswith("STUCK RECOVERY -> ")
    assert results[fired[0]]["consecutive_stuck_recoveries"] == 1
    clicks = [cmd for cmd in executor.history if cmd.kind == "click"]
    assert len(clicks) == steps - sum(1 for r in recoveries if r[0] == "wait")


@pytest.mark.parametrize(
    ("screen", "own", "seen"),
    [
        (
            "POPUP",
            POPUP_DISMISS_COORDS,
            [PLAY, MENU, TUTORIAL, SAFE_BACK_COORDS],
        ),
        (
            "TUTORIAL_POPUP",
            TUTORIAL,
            [PLAY, MENU, POPUP_DISMISS_COORDS, SAFE_BACK_COORDS],
        ),
    ],
)
def test_stuck_guard_skips_recovery_target_at_the_stuck_spot(screen, own, seen):
    controller = DuplexStreamController(DryRunExecutor(), stuck_click_threshold=2)
    reply = ui_reply(
        screen, f"CLICK {own[0]:.2f} {own[1]:.2f}", think=f"Stuck on {screen}."
    )
    results = run_grounding(controller, reply, 8, phase="lobby", force=True)
    recovered = [
        (r["parsed"].x1, r["parsed"].y1) for r in results if r["stuck_recovery"]
    ]
    assert recovered == seen
    assert own not in recovered


def test_stuck_guard_requests_force_restart_after_consecutive_recoveries():
    controller = DuplexStreamController(
        DryRunExecutor(),
        stuck_click_threshold=2,
        stuck_frame_diff_threshold=0.05,
        stuck_force_restart_threshold=5,
    )
    results = run_grounding(
        controller,
        ui_reply(
            "GAME_OVER",
            "CLICK 0.50 0.50",
            think="Misclassified reconnect modal as GAME_OVER.",
        ),
        10,
        phase="lobby",
        force=True,
    )
    assert [r["consecutive_stuck_recoveries"] for r in results] == [
        0,
        1,
        1,
        2,
        2,
        3,
        3,
        4,
        4,
        5,
    ]
    assert [r["needs_force_restart"] for r in results] == [False] * 9 + [True]
    assert results[9]["stuck_recovery"] is True


def test_stuck_guard_resets_when_screen_changes():
    frames = {"now": solid_jpeg((30, 30, 30))}
    executor = DryRunExecutor(frame_provider=lambda _w, _h, _q, _s: frames["now"])
    controller = DuplexStreamController(executor, stuck_click_threshold=2)
    reply = ui_reply("GAME_OVER", "CLICK 0.20 0.50")

    async def scenario(url):
        await controller.perceive_once()
        await controller.perceive_once()
        stuck = await grounding_steps(controller, url, 6, phase="lobby", force=True)
        frames["now"] = solid_jpeg((230, 230, 230))
        await controller.perceive_once()
        after_change = controller.consecutive_stuck_recoveries
        await controller.perceive_once()
        again = await grounding_steps(controller, url, 2, phase="lobby", force=True)
        return stuck, after_change, again

    with MockOpenAI(lambda _body: reply) as vlm:
        stuck, after_change, again = asyncio.run(scenario(vlm.url))
    assert [summary(r["parsed"]) for r in stuck if r["stuck_recovery"]] == [
        ("click", PLAY, "BG_LOBBY"),
        ("click", MENU, "MAIN_MENU"),
        ("click", TUTORIAL, "TUTORIAL_POPUP"),
    ]
    assert stuck[-1]["consecutive_stuck_recoveries"] == 3
    assert after_change == 0
    assert summary(again[1]["parsed"]) == ("click", PLAY, "BG_LOBBY")
    assert again[1]["consecutive_stuck_recoveries"] == 1


def test_stuck_guard_reset_restarts_rotation():
    controller = DuplexStreamController(DryRunExecutor(), stuck_click_threshold=2)
    reply = ui_reply("GAME_OVER", "CLICK 0.20 0.50")
    first = run_grounding(controller, reply, 4, phase="lobby", force=True)
    assert first[-1]["consecutive_stuck_recoveries"] == 2
    controller.reset_stuck_state()
    assert controller.consecutive_stuck_recoveries == 0
    second = run_grounding(controller, reply, 2, phase="lobby", force=True)
    assert [r["stuck_recovery"] for r in second] == [False, True]
    assert summary(second[1]["parsed"]) == ("click", PLAY, "BG_LOBBY")


def test_stuck_guard_play_target_prefers_detected_button_over_projection():
    reply = ui_reply("GAME_OVER", "CLICK 0.20 0.50")
    projected = DuplexStreamController(
        DryRunExecutor(geometry=LIVE_GEOMETRY), stuck_click_threshold=3
    )
    blind = run_grounding(projected, reply, 3, phase="lobby", force=True)
    assert blind[2]["stuck_recovery"] is True
    assert (blind[2]["parsed"].x1, blind[2]["parsed"].y1) == project_reference_coords(
        *BG_LOBBY_PLAY_COORDS, LIVE_GEOMETRY
    )
    assert blind[2]["parsed"].x1 == pytest.approx(0.7203, abs=0.001)

    lobby = lobby_frame_1920x933()
    seeing = DuplexStreamController(
        DryRunExecutor(geometry=LIVE_GEOMETRY, frame_provider=fixed_frames(lobby)),
        stuck_click_threshold=3,
    )
    sighted = run_grounding(
        seeing, reply, 3, phase="lobby", force=True, allow_screens=("GAME_OVER",)
    )
    assert sighted[2]["stuck_recovery"] is True
    assert (sighted[2]["parsed"].x1, sighted[2]["parsed"].y1) == (
        detect_bg_lobby_play_button(lobby, LIVE_GEOMETRY)
    )


def test_popup_wait_dismissal_is_never_recorded_as_a_trajectory():
    def responder(body):
        if "Current UI phase:" in user_text_of(body):
            return ui_reply("POPUP", "WAIT", think="Daily quests popup.")
        return "<think>Buy.</think>\n<action>0</action>"

    async def scenario(url):
        http = httpx.AsyncClient()
        client = AsyncOpenAI(
            base_url=f"{url}/v1", api_key="archon", http_client=http, max_retries=0
        )
        try:
            controller = DuplexStreamController(DryRunExecutor(), capture_hz=10.0)
            ui = await controller.step_visual_ui_grounding(
                client, "default", phase="lobby"
            )
            frame = await controller.ensure_latest_frame(force=True)
            decision = await client.chat.completions.create(
                model="default",
                temperature=0.7,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": frame.frame.data_url},
                            },
                            {"type": "text", "text": "Choose action."},
                        ],
                    }
                ],
            )
            submitted = await ArchonClient(url, http_client=http).submit_group(
                [
                    {"id": decision.id, "reward": 0.5, "group": "bg:early"},
                    {"id": fake.chat[0]["id"], "reward": 0.0, "group": "bg:early"},
                ],
                task="battlegrounds",
            )
            return ui, submitted
        finally:
            await client.close()
            await http.aclose()

    with FakeArchon(responder=responder) as fake:
        ui, submitted = asyncio.run(scenario(fake.url))
        ui_call, match_call = fake.chat
        assert fake.open == set()
    assert (ui["parsed"].kind, ui["parsed"].x1, ui["parsed"].y1) == (
        "click",
        *POPUP_DISMISS_COORDS,
    )
    assert ui["parsed"].label == POPUP_LABEL
    assert ui_call["outcome"] == "skipped_base"
    assert match_call["outcome"] == "recorded"
    assert submitted["trajectories"] == 1
    assert submitted["missing"] == [ui_call["id"]]


def _synthetic_main_menu_jpeg(size: tuple[int, int] = (640, 360)) -> bytes:
    from PIL import Image, ImageDraw

    w, h = size
    im = Image.new("RGB", (w, h), (22, 36, 66))
    draw = ImageDraw.Draw(im)
    draw.rectangle(
        [int(0.18 * w), int(0.05 * h), int(0.82 * w), int(0.78 * h)],
        fill=(138, 86, 42),
    )
    draw.rectangle(
        [int(0.39 * w), int(0.27 * h), int(0.61 * w), int(0.56 * h)],
        fill=(92, 60, 32),
    )
    for by in (0.305, 0.376, 0.448, 0.520):
        draw.rectangle(
            [
                int(0.41 * w),
                int((by - 0.020) * h),
                int(0.59 * w),
                int((by + 0.020) * h),
            ],
            fill=(185, 168, 145),
        )
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_stuck_recovery_escalation_survives_snow_and_wait_until_transition(vision_ocr):
    import time

    from PIL import Image, ImageDraw

    base_frame = solid_jpeg((60, 50, 70), 640, 360)
    snow_im = Image.open(io.BytesIO(base_frame)).convert("RGB")
    draw = ImageDraw.Draw(snow_im)
    for sx, sy in ((40, 80), (90, 140), (560, 100), (590, 210), (110, 260)):
        draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(240, 245, 255))
    snow_buf = io.BytesIO()
    snow_im.save(snow_buf, format="JPEG", quality=80)
    snow_frame = snow_buf.getvalue()
    transitioned_frame = solid_jpeg((210, 230, 180), 640, 360)

    geom = BoardGeometry(width=1920, height=1200)
    ctrl = DuplexStreamController(
        DryRunExecutor(geometry=geom),
        diff_gate=FrameDiffGate(scene_cut_threshold=0.12),
        stuck_click_threshold=3,
        stuck_frame_diff_threshold=0.05,
        stuck_force_restart_threshold=5,
    )
    bad_reply = ui_reply("GAME_OVER", "CLICK 0.17 0.50", think="Misclassified menu")
    wait_reply = ui_reply("POPUP", "WAIT", think="Waiting briefly")
    replies = [
        bad_reply,
        bad_reply,
        bad_reply,
        wait_reply,
        bad_reply,
        bad_reply,
        bad_reply,
        wait_reply,
    ]
    frames = [
        (base_frame, 0.003),
        (base_frame, 0.003),
        (base_frame, 0.003),
        (snow_frame, 0.065),
        (snow_frame, 0.060),
        (snow_frame, 0.060),
        (snow_frame, 0.004),
        (transitioned_frame, 0.35),
    ]
    idx = 0

    def responder(_body):
        nonlocal idx
        out = replies[idx]
        idx += 1
        return out

    async def scenario(url):
        client = AsyncOpenAI(base_url=url, api_key="test-key")
        out = []
        try:
            for jpg, diff in frames:
                fc = CapturedFrame(
                    jpeg_bytes=jpg,
                    width=640,
                    height=360,
                    latency_ms=5.0,
                    timestamp=time.time(),
                )
                ctrl.frame_buffer.push(fc, diff=diff, scene_cut=diff >= 0.12)
                out.append(
                    await ctrl.step_visual_ui_grounding(
                        client, "default", phase="lobby", force=False, execute=True
                    )
                )
        finally:
            await client.close()
        return out

    with MockOpenAI(responder) as mock:
        results = asyncio.run(scenario(mock.url))

    assert results[2]["stuck_recovery"] is True
    assert results[2]["consecutive_stuck_recoveries"] == 1
    assert "BG_LOBBY Play" in (results[2]["parsed"].label_override or "")
    assert results[3]["consecutive_stuck_recoveries"] == 1
    assert results[6]["stuck_recovery"] is True
    assert results[6]["consecutive_stuck_recoveries"] == 2
    assert results[6]["parsed"].screen == "MAIN_MENU"
    assert "MAIN_MENU Battlegrounds" in (results[6]["parsed"].label_override or "")
    assert results[7]["consecutive_stuck_recoveries"] == 0


def test_main_menu_visual_and_ocr_guard_overrides_misclassified_game_over(vision_ocr):
    import time

    from skydive.duplex import detect_main_menu_button

    geom = BoardGeometry(width=1920, height=1200)
    menu_jpg = _synthetic_main_menu_jpeg((640, 360))
    pt_geom = detect_main_menu_button(menu_jpg, geom)
    assert pt_geom is not None
    assert abs(pt_geom[0] - 0.50) < 0.01
    assert abs(pt_geom[1] - 0.375) < 0.01

    non_menu_jpg = solid_jpeg((70, 55, 65), 640, 360)
    assert detect_main_menu_button(non_menu_jpg, geom, ocr_fn=lambda _img: []) is None
    assert (
        detect_main_menu_button(
            non_menu_jpg,
            geom,
            ocr_fn=lambda _img: [("传统对战", 0.5), ("酒馆战棋", 0.4)],
        )
        == (0.5, 0.375)
    )
    assert (
        detect_main_menu_button(
            non_menu_jpg,
            geom,
            ocr_fn=lambda _img: [("Battlegrounds", 0.9)],
        )
        == (0.5, 0.375)
    )
    assert (
        detect_main_menu_button(
            non_menu_jpg,
            geom,
            ocr_fn=lambda _img: [("第四名", 0.9), ("点击继续", 0.9)],
        )
        is None
    )

    async def scenario(url):
        ctrl = DuplexStreamController(DryRunExecutor(geometry=geom))
        fc = CapturedFrame(
            jpeg_bytes=menu_jpg,
            width=640,
            height=360,
            latency_ms=5.0,
            timestamp=time.time(),
        )
        ctrl.frame_buffer.push(fc, diff=0.0, scene_cut=False)
        client = AsyncOpenAI(base_url=url, api_key="test-key")
        try:
            return await ctrl.step_visual_ui_grounding(
                client,
                "Qwen3-VL-8B-Instruct-4bit",
                phase="lobby",
                execute=True,
            )
        finally:
            await client.close()

    with MockOpenAI(
        lambda _body: ui_reply("GAME_OVER", "CLICK 0.17 0.50", think="Game over.")
    ) as mock:
        res = asyncio.run(scenario(mock.url))
    assert res["ok"] is True
    assert res["screen"] == "MAIN_MENU"
    assert res["guardrail_applied"] is True
    assert res["parsed"].kind == "click"
    assert abs(res["parsed"].x1 - 0.50) < 0.01
    assert abs(res["parsed"].y1 - 0.375) < 0.01
