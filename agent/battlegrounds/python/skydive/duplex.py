from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from skydive.archon import archon_headers, sampling_extra_body
from skydive.executor import (
    BaseExecutor,
    BoardGeometry,
    CapturedFrame,
    ExecutionResult,
    clamp01,
    normalize_overlay_coords,
    normalized_to_pixel,
    project_reference_coords,
)
from skydive.power_log import PowerLogTailer
from skydive.telemetry import validate_live_stream_url

logger = logging.getLogger(__name__)

VALID_UI_SCREENS: tuple[str, ...] = (
    "MAIN_MENU",
    "BG_INTRO",
    "BG_LOBBY",
    "HERO_SELECT",
    "TUTORIAL_POPUP",
    "DISCONNECT_POPUP",
    "GAME_OVER",
    "POPUP",
    "COLLECTION_OR_OTHER",
    "IN_MATCH",
)

_SCREEN_ALIASES: dict[str, str] = {
    "INTRO": "BG_INTRO",
    "BATTLEGROUNDS_INTRO": "BG_INTRO",
    "BOB_INTRO": "BG_INTRO",
    "BATTLEGROUNDS_LOBBY": "BG_LOBBY",
    "LOBBY": "BG_LOBBY",
    "TUTORIAL": "TUTORIAL_POPUP",
    "TUTORIAL_DIALOG": "TUTORIAL_POPUP",
    "TUTORIAL_MODAL": "TUTORIAL_POPUP",
    "DISCONNECT": "DISCONNECT_POPUP",
    "DISCONNECTED": "DISCONNECT_POPUP",
    "CLOSED": "DISCONNECT_POPUP",
    "CONNECTION_LOST": "DISCONNECT_POPUP",
    "IDLE_DISCONNECT": "DISCONNECT_POPUP",
    "RECONNECT_FAILED": "DISCONNECT_POPUP",
    "RECONNECT_POPUP": "DISCONNECT_POPUP",
    "RECONNECT": "DISCONNECT_POPUP",
    "CRASH_POPUP": "DISCONNECT_POPUP",
    "POST_GAME": "GAME_OVER",
    "MATCH_END": "GAME_OVER",
    "VICTORY": "GAME_OVER",
    "DEFEAT": "GAME_OVER",
    "RESULT": "GAME_OVER",
    "COLLECTION": "COLLECTION_OR_OTHER",
    "TAVERN_BRAWL": "COLLECTION_OR_OTHER",
    "DECK_EDITOR": "COLLECTION_OR_OTHER",
    "MODES": "COLLECTION_OR_OTHER",
    "OTHER_MODES": "COLLECTION_OR_OTHER",
    "SHOP": "COLLECTION_OR_OTHER",
    "JOURNAL": "COLLECTION_OR_OTHER",
    "OPEN_PACKS": "COLLECTION_OR_OTHER",
}

BATTLEGROUNDS_MENU_COORDS: tuple[float, float] = (0.50, 0.375)
BG_INTRO_GO_COORDS: tuple[float, float] = (0.70, 0.90)
BG_LOBBY_PLAY_COORDS: tuple[float, float] = (0.755, 0.795)
BG_LOBBY_RATING_BOX_REF: tuple[float, float, float, float] = (
    0.690,
    0.180,
    0.820,
    0.255,
)
BG_RATING_MIN: int = 0
BG_RATING_MAX: int = 30000
HERO_CONFIRM_COORDS: tuple[float, float] = (0.50, 0.77)
GAME_OVER_CONTINUE_COORDS: tuple[float, float] = (0.20, 0.50)
POPUP_DISMISS_COORDS: tuple[float, float] = (0.50, 0.12)
TUTORIAL_OK_COORDS: tuple[float, float] = (0.50, 0.72)
SAFE_BACK_COORDS: tuple[float, float] = (0.91, 0.92)
DANGER_ZONE_MIN_Y: float = 0.78

VISUAL_UI_SYSTEM_PROMPT = (
    "You are an autonomous Hearthstone Battlegrounds visual UI agent. "
    "Inspect the game screenshot, classify the exact screen category, and "
    "choose one normalized UI action to enter or progress a Battlegrounds (酒馆战棋) "
    "match. Coordinates are normalized floats in [0.0, 1.0] relative to the current "
    "screenshot viewport (window aspect ratio may vary, so locate the exact visual "
    "center of the target button in this image).\n"
    "Screen categories (choose the single best match):\n"
    "- BG_LOBBY: Colorful Battlegrounds lobby showing hero/key art on the left, "
    "a rating box (等级 / Rating) and season rewards (赛季奖励) on the right, and a "
    "large glowing round blue 开始 / Play button on the lower-right. IMPORTANT: "
    "Whenever the glowing blue 开始 / Play button or 等级 / 赛季奖励 is visible, "
    "ALWAYS output BG_LOBBY and CLICK the center of the blue 开始 button — NEVER "
    "classify this screen as GAME_OVER or BG_INTRO. When the integer rating in "
    "the 等级 / Rating box is readable, also include <rating>INT</rating> "
    "(digits only, e.g. <rating>572</rating>).\n"
    "- BG_INTRO: First-time Bartender Bob (鲍勃) welcome splash with a button "
    "labeled 出发！ / Let's Go! (no 等级 rating box, no 赛季奖励, no 开始 button).\n"
    "- MAIN_MENU: Hearthstone golden/wooden box main menu in the center on a "
    "dark blue background (even with seasonal falling snow) showing 4 stacked "
    "ivory vertical mode buttons (传统对战 / 炉石传说, 酒馆战棋, 竞技模式 / 竞技场, "
    "其他模式) and 5 bottom-bar icons (商店 / 暗月宝藏 / 日志 / 开包 / 收藏). "
    "IMPORTANT: Whenever this wooden box with 4 stacked mode buttons is visible, "
    "ALWAYS output MAIN_MENU and CLICK the second button (酒馆战棋 / Battlegrounds) "
    "— NEVER classify MAIN_MENU as GAME_OVER.\n"
    "- HERO_SELECT: Battlegrounds hero selection showing 2-4 hero portraits "
    "and a Confirm (确认) button.\n"
    "- GAME_OVER: Desaturated end-of-match placement crest or victory/defeat banner "
    "showing 第一名..第八名 / 1st..8th / +0 / +XP / 点击继续 / Click to Continue "
    "(NOT the colorful Battlegrounds lobby with the glowing blue 开始 button). "
    "State the placement number in <think> if visible.\n"
    "- TUTORIAL_POPUP: Modal Battlegrounds tutorial dialog box with a centered "
    "好！ / OK / 继续 button.\n"
    "- DISCONNECT_POPUP: Hearthstone disconnect, reconnect-failed, or "
    "server-closed/crash modal dialog showing 重新连接失败 / 无法重新连接 / "
    "请重新启动 / 退出游戏 / 游戏连接中断 / 与炉石传说的连接已断开 / 关闭 / "
    "Closed / Disconnected / Reconnect Failed / Playful Sprites, or a broken "
    "Wi-Fi X icon.\n"
    "- POPUP: Other dismissible modal dialog or reward claim overlay "
    "(NOT disconnect or reconnect-failed modals).\n"
    "- COLLECTION_OR_OTHER: Wrong menu such as Collection (我的收藏), "
    "Tavern Brawl (乱斗模式), Deck Editor (套牌), Shop (商店), Journal (日志), "
    "or Open Packs (开包).\n"
    "- IN_MATCH: Active Battlegrounds board, tavern shop, or combat.\n"
    "On MAIN_MENU or COLLECTION_OR_OTHER, never click bottom-bar icons "
    "(Shop/Journal/Packs/Collection) or Delete/Craft buttons.\n"
    "Always wrap your 1-2 sentence reasoning in <think>...</think>.\n"
    "Respond strictly in this format:\n"
    "<think>concise visual reasoning (1-2 sentences)</think>\n"
    "<screen>BG_LOBBY|BG_INTRO|MAIN_MENU|HERO_SELECT|GAME_OVER|TUTORIAL_POPUP|"
    "DISCONNECT_POPUP|POPUP|COLLECTION_OR_OTHER|IN_MATCH</screen>\n"
    "<ui_action>CLICK x y</ui_action>\n"
    "or <ui_action>DRAG x1 y1 x2 y2</ui_action>\n"
    "or <ui_action>WAIT</ui_action>\n\n"
    "Example:\n"
    "<think>A Daily Quests or reward popup overlay is blocking the screen, so "
    "click the safe top dark area outside the cards to dismiss it.</think>\n"
    "<screen>POPUP</screen>\n"
    "<ui_action>CLICK 0.50 0.12</ui_action>"
)

_CN_PLACEMENTS: dict[str, int] = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
}
_CN_PLACE_RE = re.compile(r"第\s*([一二三四五六七八1-8])\s*名")
_EN_ORDINAL_RE = re.compile(r"\b([1-8])(?:st|nd|rd|th)\b", re.IGNORECASE)
_EN_PLACE_RE = re.compile(
    r"(?:place|rank|finished|placed)\s*#?\s*([1-8])\b", re.IGNORECASE
)


def extract_placement_from_text(text: str) -> int | None:
    if not text:
        return None
    m_cn = _CN_PLACE_RE.search(text)
    if m_cn:
        tok = m_cn.group(1)
        return _CN_PLACEMENTS.get(tok, int(tok) if tok.isdigit() else None)
    m_ord = _EN_ORDINAL_RE.search(text)
    if m_ord:
        return int(m_ord.group(1))
    m_en = _EN_PLACE_RE.search(text)
    if m_en:
        return int(m_en.group(1))
    return None

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_SCREEN_RE = re.compile(r"<screen>(.*?)</screen>", re.DOTALL | re.IGNORECASE)
_RATING_RE = re.compile(r"<rating>(.*?)</rating>", re.DOTALL | re.IGNORECASE)
_STRICT_RATING_RE = re.compile(r"^\s*([0-9][0-9,\s]{0,6})\s*$")
_UI_ACTION_RE = re.compile(r"<ui_action>(.*?)</ui_action>", re.DOTALL | re.IGNORECASE)
_FIRST_UI_TAG_RE = re.compile(r"<(?:screen|rating|ui_action)\b", re.IGNORECASE)
_UI_ACTION_START_RE = re.compile(r"<ui_action\b", re.IGNORECASE)
_NUM_SEP_RE = re.compile(r"[\s,]+")


def parse_rating_int(raw: str | int | None) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if BG_RATING_MIN <= raw <= BG_RATING_MAX else None
    text = str(raw).strip()
    if not text:
        return None
    match = _STRICT_RATING_RE.match(text)
    if not match:
        return None
    digits = re.sub(r"[,\s]+", "", match.group(1))
    if not digits or not digits.isdigit() or len(digits) > 5:
        return None
    if len(digits) > 1 and digits.startswith("0"):
        return None
    value = int(digits)
    if BG_RATING_MIN <= value <= BG_RATING_MAX:
        return value
    return None


def extract_rating_from_text(text: str) -> int | None:
    if not text:
        return None
    matches = _RATING_RE.findall(text)
    for raw in reversed(matches):
        parsed = parse_rating_int(raw)
        if parsed is not None:
            return parsed
    return None


def project_bg_lobby_rating_box(
    geometry: BoardGeometry | None = None,
) -> tuple[float, float, float, float]:
    rx0, ry0, rx1, ry1 = BG_LOBBY_RATING_BOX_REF
    x0, y0 = project_reference_coords(rx0, ry0, geometry)
    x1, y1 = project_reference_coords(rx1, ry1, geometry)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


MAIN_MENU_BOX_REF: tuple[float, float, float, float] = (
    0.37,
    0.25,
    0.63,
    0.58,
)


def project_main_menu_box(
    geometry: BoardGeometry | None = None,
) -> tuple[float, float, float, float]:
    rx0, ry0, rx1, ry1 = MAIN_MENU_BOX_REF
    x0, y0 = project_reference_coords(rx0, ry0, geometry)
    x1, y1 = project_reference_coords(rx1, ry1, geometry)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


_VISION_OCR_OBJC_SRC = r"""
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <string.h>

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        NSData *data = [[NSFileHandle fileHandleWithStandardInput] readDataToEndOfFile];
        if (!data || data.length == 0) {
            return 2;
        }
        VNRecognizeTextRequest *req = [[VNRecognizeTextRequest alloc] init];
        req.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
        if (argc > 1 && strcmp(argv[1], "--zh") == 0) {
            req.usesLanguageCorrection = YES;
            req.recognitionLanguages = @[@"zh-Hans", @"en-US"];
        } else {
            req.usesLanguageCorrection = NO;
            req.recognitionLanguages = @[@"en-US"];
        }

        NSError *err = nil;
        VNImageRequestHandler *handler =
            [[VNImageRequestHandler alloc] initWithData:data options:@{}];
        BOOL ok = [handler performRequests:@[req] error:&err];
        if (!ok || err) {
            return 3;
        }
        for (VNRecognizedTextObservation *obs in req.results) {
            NSArray<VNRecognizedText *> *cands = [obs topCandidates:1];
            if (cands.count > 0) {
                VNRecognizedText *top = cands[0];
                NSString *s1 =
                    [top.string stringByReplacingOccurrencesOfString:@"\n"
                                                          withString:@" "];
                NSString *clean =
                    [s1 stringByReplacingOccurrencesOfString:@"\t"
                                                  withString:@" "];
                printf("%.4f\t%s\n", top.confidence, [clean UTF8String]);
            }
        }
        return 0;
    }
}
""".strip() + "\n"

_VISION_HELPER_LOCK = threading.Lock()
_VISION_HELPER_PATH: Path | None = None
_VISION_HELPER_FAILED: bool = False


def _ensure_macos_vision_helper() -> Path | None:
    global _VISION_HELPER_PATH, _VISION_HELPER_FAILED
    if sys.platform != "darwin":
        return None
    with _VISION_HELPER_LOCK:
        if _VISION_HELPER_PATH is not None and _VISION_HELPER_PATH.is_file():
            return _VISION_HELPER_PATH
        if _VISION_HELPER_FAILED:
            return None
        digest = hashlib.sha256(_VISION_OCR_OBJC_SRC.encode("utf-8")).hexdigest()[:12]
        cache_dir = Path.home() / ".cache" / "nano-areal"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            cache_dir = Path(tempfile.gettempdir())
        target_bin = cache_dir / f"skydive-vision-ocr-{digest}"
        if target_bin.is_file() and os.access(target_bin, os.X_OK):
            _VISION_HELPER_PATH = target_bin
            return target_bin
        clang = shutil.which("clang")
        if not clang:
            _VISION_HELPER_FAILED = True
            return None
        tmp_src: Path | None = None
        tmp_bin: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".m",
                dir=str(cache_dir),
                delete=False,
            ) as sf:
                sf.write(_VISION_OCR_OBJC_SRC)
                tmp_src = Path(sf.name)
            tmp_bin = cache_dir / (
                f"skydive-vision-ocr-{digest}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            proc = subprocess.run(
                [
                    clang,
                    "-O2",
                    "-fobjc-arc",
                    "-framework",
                    "Foundation",
                    "-framework",
                    "Vision",
                    str(tmp_src),
                    "-o",
                    str(tmp_bin),
                ],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            if proc.returncode != 0 or not tmp_bin.is_file():
                logger.warning(
                    "Failed to compile macOS Vision OCR helper (rc=%d): %s",
                    proc.returncode,
                    (proc.stderr or "").strip()[:240],
                )
                _VISION_HELPER_FAILED = True
                return None
            os.chmod(tmp_bin, 0o755)
            os.replace(tmp_bin, target_bin)
            tmp_bin = None
            _VISION_HELPER_PATH = target_bin
            return target_bin
        except Exception as exc:
            logger.warning(
                "macOS Vision OCR helper build error: %s: %s",
                type(exc).__name__,
                exc,
            )
            _VISION_HELPER_FAILED = True
            return None
        finally:
            for p in (tmp_src, tmp_bin):
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass


def _ocr_png_bytes_pyobjc(
    png_bytes: bytes,
    *,
    languages: tuple[str, ...] = ("en-US",),
    use_language_correction: bool = False,
) -> list[tuple[str, float]] | None:
    if sys.platform != "darwin":
        return None
    try:
        import Vision  # type: ignore
        from Foundation import NSData  # type: ignore
    except ImportError:
        return None
    try:
        ns_data = NSData.dataWithBytes_length_(png_bytes, len(png_bytes))
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(bool(use_language_correction))
        req.setRecognitionLanguages_(list(languages))
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
            ns_data, {}
        )
        ok, err = handler.performRequests_error_([req], None)
        if not ok or err is not None:
            return None
        results: list[tuple[str, float]] = []
        for obs in req.results() or ():
            cands = obs.topCandidates_(1)
            if cands:
                top = cands[0]
                results.append((str(top.string()), float(top.confidence())))
        return results
    except Exception:
        return None


def _ocr_pil_image_macos_vision(
    pil_img: Any,
    *,
    languages: tuple[str, ...] = ("en-US",),
) -> list[tuple[str, float]] | None:
    if sys.platform != "darwin":
        return None
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    want_zh = any(lang.lower().startswith("zh") for lang in languages)
    pyobjc_res = _ocr_png_bytes_pyobjc(
        png_bytes,
        languages=languages,
        use_language_correction=want_zh,
    )
    if pyobjc_res is not None:
        return pyobjc_res

    helper = _ensure_macos_vision_helper()
    if helper is None:
        return None
    cmd = [str(helper), "--zh"] if want_zh else [str(helper)]
    try:
        proc = subprocess.run(
            cmd,
            input=png_bytes,
            capture_output=True,
            timeout=5.0,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    results: list[tuple[str, float]] = []
    for raw_line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        if "\t" not in raw_line:
            continue
        conf_s, text = raw_line.split("\t", 1)
        try:
            conf = float(conf_s)
        except ValueError:
            continue
        results.append((text.strip(), conf))
    return results


def extract_bg_lobby_rating(
    frame_bytes: bytes,
    geometry: BoardGeometry | None = None,
    *,
    screen: str | None = None,
    min_confidence: float = 0.5,
    ocr_fn: Callable[[Any], list[tuple[str, float]] | None] | None = None,
) -> int | None:
    if not frame_bytes:
        return None
    norm_screen = screen.strip().upper() if isinstance(screen, str) else None
    if norm_screen != "BG_LOBBY":
        if detect_bg_lobby_play_button(frame_bytes, geometry) is None:
            return None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(frame_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w < 64 or h < 36:
                return None
            nx0, ny0, nx1, ny1 = project_bg_lobby_rating_box(geometry)
            x0 = max(0, int(math.floor(nx0 * w)))
            x1 = min(w, int(math.ceil(nx1 * w)))
            y0 = max(0, int(math.floor(ny0 * h)))
            y1 = min(h, int(math.ceil(ny1 * h)))
            if x1 <= x0 + 4 or y1 <= y0 + 4:
                return None
            crop = rgb.crop((x0, y0, x1, y1))
            if crop.height < 64:
                scale = max(2, int(math.ceil(72.0 / float(crop.height))))
                resampling = getattr(Image, "Resampling", Image).BICUBIC
                crop = crop.resize(
                    (crop.width * scale, crop.height * scale),
                    resample=resampling,
                )
    except Exception:
        return None

    runner = ocr_fn if ocr_fn is not None else _ocr_pil_image_macos_vision
    try:
        ocr_items = runner(crop)
    except Exception:
        return None
    if not ocr_items:
        return None

    candidates: list[tuple[float, int, int]] = []
    for raw_text, conf in ocr_items:
        if conf < min_confidence:
            continue
        parsed = parse_rating_int(raw_text)
        if parsed is not None:
            candidates.append((float(conf), len(str(parsed)), parsed))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


_MAIN_MENU_DIRECT_TOKENS: tuple[str, ...] = (
    "酒馆战棋",
    "battlegrounds",
)

_MAIN_MENU_CATEGORY_TOKENS: dict[str, tuple[str, ...]] = {
    "traditional": ("传统", "对战", "炉石传说", "hearthstone", "traditional"),
    "battlegrounds": ("酒馆", "战棋", "馆战", "battlegrounds"),
    "arena": ("竞技", "技模式", "arena"),
    "modes": ("其他模式", "其他", "modes", "mercenaries"),
}


def _detect_main_menu_geometry(
    rgb: Any,
    geometry: BoardGeometry | None = None,
) -> bool:
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    if w < 64 or h < 36:
        return False

    def _mean_rgb(rx0: float, ry0: float, rx1: float, ry1: float) -> np.ndarray | None:
        x0, y0 = project_reference_coords(rx0, ry0, geometry)
        x1, y1 = project_reference_coords(rx1, ry1, geometry)
        ix0 = max(0, min(w - 1, int(math.floor(min(x0, x1) * w))))
        ix1 = max(ix0 + 1, min(w, int(math.ceil(max(x0, x1) * w))))
        iy0 = max(0, min(h - 1, int(math.floor(min(y0, y1) * h))))
        iy1 = max(iy0 + 1, min(h, int(math.ceil(max(y0, y1) * h))))
        patch = arr[iy0:iy1, ix0:ix1]
        if patch.size == 0:
            return None
        return patch.mean(axis=(0, 1))

    btn_lums: list[float] = []
    for by in (0.305, 0.376, 0.448, 0.520):
        m = _mean_rgb(0.43, by - 0.014, 0.57, by + 0.014)
        if m is None:
            return False
        btn_lums.append(float(m.mean()))

    gap_lums: list[float] = []
    for gy in (0.340, 0.412, 0.484):
        m = _mean_rgb(0.43, gy - 0.008, 0.57, gy + 0.008)
        if m is None:
            return False
        gap_lums.append(float(m.mean()))

    if min(btn_lums) < 130.0 or (min(btn_lums) - max(gap_lums)) < 25.0:
        return False

    wood_l = _mean_rgb(0.24, 0.25, 0.32, 0.65)
    wood_r = _mean_rgb(0.68, 0.25, 0.76, 0.65)
    if wood_l is None or wood_r is None:
        return False
    for wood in (wood_l, wood_r):
        r, g, b = float(wood[0]), float(wood[1]), float(wood[2])
        if not (r > g > b and (r - b) >= 40.0):
            return False

    bg_l = arr[int(0.20 * h) : int(0.70 * h), int(0.02 * w) : int(0.13 * w)]
    bg_r = arr[int(0.20 * h) : int(0.70 * h), int(0.87 * w) : int(0.98 * w)]
    if bg_l.size == 0 or bg_r.size == 0:
        return False
    for bg in (bg_l.mean(axis=(0, 1)), bg_r.mean(axis=(0, 1))):
        r, b = float(bg[0]), float(bg[2])
        if not (b > r + 15.0 and r <= 70.0):
            return False

    return True


def detect_main_menu_button(
    frame_bytes: bytes,
    geometry: BoardGeometry | None = None,
    *,
    min_confidence: float = 0.25,
    ocr_fn: Callable[[Any], list[tuple[str, float]] | None] | None = None,
) -> tuple[float, float] | None:
    if not frame_bytes:
        return None
    try:
        from PIL import Image, ImageEnhance

        with Image.open(io.BytesIO(frame_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w < 64 or h < 36:
                return None
            if ocr_fn is None and _detect_main_menu_geometry(rgb, geometry):
                return project_reference_coords(*BATTLEGROUNDS_MENU_COORDS, geometry)
            nx0, ny0, nx1, ny1 = project_main_menu_box(geometry)
            x0 = max(0, int(math.floor(nx0 * w)))
            x1 = min(w, int(math.ceil(nx1 * w)))
            y0 = max(0, int(math.floor(ny0 * h)))
            y1 = min(h, int(math.ceil(ny1 * h)))
            if x1 <= x0 + 8 or y1 <= y0 + 8:
                return None
            crop = rgb.crop((x0, y0, x1, y1))
            scale = max(2, int(math.ceil(180.0 / float(max(1, crop.height)))))
            scale = min(scale, 4)
            resampling = getattr(Image, "Resampling", Image).BICUBIC
            crop = crop.resize(
                (crop.width * scale, crop.height * scale),
                resample=resampling,
            )
            crop = ImageEnhance.Contrast(crop).enhance(1.6)
    except Exception:
        return None

    try:
        if ocr_fn is not None:
            ocr_items = ocr_fn(crop)
        else:
            ocr_items = _ocr_pil_image_macos_vision(
                crop, languages=("zh-Hans", "en-US")
            )
    except Exception:
        return None
    if not ocr_items:
        return None

    matched_categories: set[str] = set()
    for raw_text, conf in ocr_items:
        if conf < min_confidence:
            continue
        cleaned = re.sub(r"\s+", "", str(raw_text)).lower()
        if not cleaned:
            continue
        if any(tok in cleaned for tok in _MAIN_MENU_DIRECT_TOKENS):
            return project_reference_coords(*BATTLEGROUNDS_MENU_COORDS, geometry)
        for cat, toks in _MAIN_MENU_CATEGORY_TOKENS.items():
            if any(tok in cleaned for tok in toks):
                matched_categories.add(cat)
    if len(matched_categories) >= 2:
        return project_reference_coords(*BATTLEGROUNDS_MENU_COORDS, geometry)
    return None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _decode_downsampled_rgb(
    frame_bytes: bytes, size: tuple[int, int] = (64, 36)
) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(frame_bytes)) as img:
        small = img.convert("RGB").resize(size)
        return np.asarray(small, dtype=np.float32) / 255.0


@dataclass(frozen=True)
class FrameDiffResult:
    diff: float
    accepted: bool
    scene_cut: bool
    reason: Literal["initial", "scene_cut", "motion", "max_idle", "static"]
    timestamp: float


class FrameDiffGate:
    def __init__(
        self,
        *,
        threshold: float = 0.025,
        scene_cut_threshold: float = 0.12,
        max_idle_interval_s: float = 4.0,
        downsample_size: tuple[int, int] = (64, 36),
        grayscale: bool = False,
    ):
        self.threshold = max(0.0, float(threshold))
        self.scene_cut_threshold = max(self.threshold, float(scene_cut_threshold))
        self.max_idle_interval_s = max(0.0, float(max_idle_interval_s))
        self.downsample_size = downsample_size
        self.grayscale = bool(grayscale)
        self._last_accepted: np.ndarray | None = None
        self._last_accepted_ts: float | None = None

    def reset(self) -> None:
        self._last_accepted = None
        self._last_accepted_ts = None

    def _extract_array(self, frame_bytes: bytes) -> np.ndarray:
        arr = _decode_downsampled_rgb(frame_bytes, self.downsample_size)
        if self.grayscale:
            return arr.mean(axis=-1)
        return arr

    def evaluate(
        self, frame_bytes: bytes, *, timestamp: float | None = None
    ) -> FrameDiffResult:
        now = time.monotonic() if timestamp is None else float(timestamp)
        arr = self._extract_array(frame_bytes)
        if self._last_accepted is None or self._last_accepted_ts is None:
            self._last_accepted = arr
            self._last_accepted_ts = now
            return FrameDiffResult(
                diff=1.0,
                accepted=True,
                scene_cut=False,
                reason="initial",
                timestamp=now,
            )

        diff = float(np.abs(arr - self._last_accepted).mean())
        elapsed = now - self._last_accepted_ts

        if diff >= self.scene_cut_threshold:
            self._last_accepted = arr
            self._last_accepted_ts = now
            return FrameDiffResult(
                diff=diff,
                accepted=True,
                scene_cut=True,
                reason="scene_cut",
                timestamp=now,
            )

        if diff >= self.threshold:
            self._last_accepted = arr
            self._last_accepted_ts = now
            return FrameDiffResult(
                diff=diff,
                accepted=True,
                scene_cut=False,
                reason="motion",
                timestamp=now,
            )

        if elapsed >= self.max_idle_interval_s:
            self._last_accepted = arr
            self._last_accepted_ts = now
            return FrameDiffResult(
                diff=diff,
                accepted=True,
                scene_cut=False,
                reason="max_idle",
                timestamp=now,
            )

        return FrameDiffResult(
            diff=diff,
            accepted=False,
            scene_cut=False,
            reason="static",
            timestamp=now,
        )


@dataclass(frozen=True)
class BufferedFrame:
    frame: CapturedFrame
    diff: float
    scene_cut: bool
    timestamp: float
    seq: int


class RollingFrameBuffer:
    def __init__(self, max_frames: int = 2):
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        self.max_frames = int(max_frames)
        self._buf: deque[BufferedFrame] = deque(maxlen=self.max_frames)
        self._seq = 0

    def push(
        self,
        frame: CapturedFrame,
        *,
        diff: float,
        scene_cut: bool = False,
        timestamp: float | None = None,
    ) -> BufferedFrame:
        self._seq += 1
        item = BufferedFrame(
            frame=frame,
            diff=float(diff),
            scene_cut=bool(scene_cut),
            timestamp=frame.timestamp if timestamp is None else float(timestamp),
            seq=self._seq,
        )
        self._buf.append(item)
        return item

    def latest(self) -> BufferedFrame | None:
        return self._buf[-1] if self._buf else None

    def frames(self) -> list[BufferedFrame]:
        return list(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    def __len__(self) -> int:
        return len(self._buf)


@dataclass(frozen=True)
class ParsedUIAction:
    kind: Literal["click", "drag", "wait"] | None
    x1: float | None = None
    y1: float | None = None
    x2: float | None = None
    y2: float | None = None
    think_text: str = ""
    valid: bool = False
    raw_action: str = ""
    error: str | None = None
    screen: str | None = None
    guardrail_applied: bool = False
    label_override: str | None = None
    rating: int | None = None

    @property
    def label(self) -> str:
        if self.label_override:
            return self.label_override
        if not self.valid or self.kind is None:
            return "UI_INVALID"
        if self.kind == "wait":
            return "UI WAIT"
        if self.kind == "click":
            return f"UI CLICK ({self.x1:.2f}, {self.y1:.2f})"
        return (
            f"UI DRAG ({self.x1:.2f}, {self.y1:.2f}) -> "
            f"({self.x2:.2f}, {self.y2:.2f})"
        )


def _parse_unit_float(token: str) -> float | None:
    try:
        value = float(token)
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        return None
    return round(value, 4)


def _parse_screen_tag(text: str) -> str | None:
    matches = _SCREEN_RE.findall(text)
    if not matches:
        return None
    raw = re.sub(r"[\s\-]+", "_", matches[-1].strip().upper())
    if not raw:
        return None
    if raw in VALID_UI_SCREENS:
        return raw
    return _SCREEN_ALIASES.get(raw, raw)


def _extract_ui_think(
    text: str,
    *,
    fallback_label: str,
    screen: str | None = None,
) -> str:
    think_match = _THINK_RE.search(text)
    if think_match:
        think_body = think_match.group(1).strip()
        if think_body:
            return think_body

    first_tag = _FIRST_UI_TAG_RE.search(text)
    pre_text = text[: first_tag.start()] if first_tag else text
    pre_text = _THINK_TAG_RE.sub("", pre_text).strip()
    if pre_text:
        return pre_text[:400]

    action_start = _UI_ACTION_START_RE.search(text)
    if action_start is not None:
        between = _SCREEN_RE.sub("", text[: action_start.start()])
        between = _RATING_RE.sub("", between)
        between = _THINK_TAG_RE.sub("", between).strip()
        if between:
            return between[:400]

    screen_suffix = f" [{screen}]" if screen else ""
    return (
        f"Selected action: {fallback_label}{screen_suffix} "
        "(direct model output without <think> tag)"
    )


def parse_ui_action(response_text: str) -> ParsedUIAction:
    text = response_text or ""
    screen = _parse_screen_tag(text)
    rating = extract_rating_from_text(text)

    matches = _UI_ACTION_RE.findall(text)
    if not matches:
        think_text = _extract_ui_think(
            text,
            fallback_label="UI_INVALID (missing <ui_action> tag)",
            screen=screen,
        )
        return ParsedUIAction(
            kind=None,
            think_text=think_text,
            valid=False,
            error="Missing <ui_action>...</ui_action> tag",
            screen=screen,
            rating=rating,
        )

    raw = matches[-1].strip()
    tokens = [tok for tok in _NUM_SEP_RE.split(raw) if tok]
    if not tokens:
        think_text = _extract_ui_think(
            text,
            fallback_label="UI_INVALID (empty <ui_action>)",
            screen=screen,
        )
        return ParsedUIAction(
            kind=None,
            think_text=think_text,
            valid=False,
            raw_action=raw,
            error="Empty <ui_action> body",
            screen=screen,
            rating=rating,
        )

    verb = tokens[0].upper()
    if verb == "WAIT":
        if len(tokens) != 1:
            think_text = _extract_ui_think(
                text,
                fallback_label="UI_INVALID (WAIT args)",
                screen=screen,
            )
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="WAIT takes no arguments",
                screen=screen,
                rating=rating,
            )
        think_text = _extract_ui_think(text, fallback_label="UI WAIT", screen=screen)
        return ParsedUIAction(
            kind="wait",
            think_text=think_text,
            valid=True,
            raw_action=raw,
            screen=screen,
            rating=rating,
        )

    if verb == "CLICK":
        if len(tokens) != 3:
            think_text = _extract_ui_think(
                text,
                fallback_label="UI_INVALID (CLICK args)",
                screen=screen,
            )
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="CLICK requires exactly 2 normalized coordinates (x y)",
                screen=screen,
                rating=rating,
            )
        x1 = _parse_unit_float(tokens[1])
        y1 = _parse_unit_float(tokens[2])
        if x1 is None or y1 is None:
            think_text = _extract_ui_think(
                text,
                fallback_label="UI_INVALID (CLICK out-of-range)",
                screen=screen,
            )
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="CLICK coordinates must be finite floats in [0.0, 1.0]",
                screen=screen,
                rating=rating,
            )
        think_text = _extract_ui_think(
            text,
            fallback_label=f"UI CLICK ({x1:.2f}, {y1:.2f})",
            screen=screen,
        )
        return ParsedUIAction(
            kind="click",
            x1=x1,
            y1=y1,
            x2=x1,
            y2=y1,
            think_text=think_text,
            valid=True,
            raw_action=raw,
            screen=screen,
            rating=rating,
        )

    if verb == "DRAG":
        if len(tokens) != 5:
            think_text = _extract_ui_think(
                text,
                fallback_label="UI_INVALID (DRAG args)",
                screen=screen,
            )
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="DRAG requires exactly 4 normalized coordinates (x1 y1 x2 y2)",
                screen=screen,
                rating=rating,
            )
        coords = [_parse_unit_float(tok) for tok in tokens[1:5]]
        if any(c is None for c in coords):
            think_text = _extract_ui_think(
                text,
                fallback_label="UI_INVALID (DRAG out-of-range)",
                screen=screen,
            )
            return ParsedUIAction(
                kind=None,
                think_text=think_text,
                valid=False,
                raw_action=raw,
                error="DRAG coordinates must be finite floats in [0.0, 1.0]",
                screen=screen,
                rating=rating,
            )
        x1, y1, x2, y2 = coords
        assert x1 is not None and y1 is not None and x2 is not None and y2 is not None
        think_text = _extract_ui_think(
            text,
            fallback_label=f"UI DRAG ({x1:.2f}, {y1:.2f}) -> ({x2:.2f}, {y2:.2f})",
            screen=screen,
        )
        return ParsedUIAction(
            kind="drag",
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            think_text=think_text,
            valid=True,
            raw_action=raw,
            screen=screen,
            rating=rating,
        )

    think_text = _extract_ui_think(
        text,
        fallback_label=f"UI_INVALID ({verb})",
        screen=screen,
    )
    return ParsedUIAction(
        kind=None,
        think_text=think_text,
        valid=False,
        raw_action=raw,
        error=f"Unsupported UI action verb: {verb!r}",
        screen=screen,
        rating=rating,
    )


def detect_bg_lobby_play_button(
    frame_bytes: bytes,
    geometry: BoardGeometry | None = None,
) -> tuple[float, float] | None:
    if not frame_bytes:
        return None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(frame_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if w < 64 or h < 36:
                return None
            arr = np.asarray(rgb, dtype=np.float32)
    except Exception:
        return None

    r = arr[:, :, 0]
    b = arr[:, :, 2]
    blue_mask = (b > 145.0) & ((b - r) > 50.0) & ((b - 0.35 * r) > 105.0)

    global_blue_frac = float(blue_mask.mean())
    if global_blue_frac <= 0.001 or global_blue_frac > 0.14:
        return None

    ex, ey = project_reference_coords(*BG_LOBBY_PLAY_COORDS, geometry)
    aspect = (
        geometry.aspect_ratio
        if geometry is not None and geometry.height > 0.0
        else (16.0 / 9.0)
    )
    rx = max(0.055, min(0.11, 0.135 / max(1.0, aspect)))
    ry = 0.115

    x0 = max(0, int(math.floor((ex - rx) * w)))
    x1 = min(w, int(math.ceil((ex + rx) * w)))
    y0 = max(0, int(math.floor((ey - ry) * h)))
    y1 = min(h, int(math.ceil((ey + ry) * h)))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None

    roi_blue = blue_mask[y0:y1, x0:x1]
    roi_frac = float(roi_blue.mean())
    if roi_frac < 0.07:
        return None

    ys, xs = np.where(roi_blue)
    if len(xs) < 40:
        return None

    left_margin_blue = float(
        blue_mask[int(h * 0.2) : int(h * 0.8), : int(w * 0.12)].mean()
    )
    if left_margin_blue > 0.06:
        return None

    span_x = float(xs.max() - xs.min()) / float(w)
    span_y = float(ys.max() - ys.min()) / float(h)
    if span_x < 0.030 or span_y < 0.070:
        return None

    cx = (float(xs.mean()) + x0) / float(w)
    cy = (float(ys.mean()) + y0) / float(h)
    if abs(cx - ex) > rx * 0.75 or abs(cy - ey) > 0.075:
        return None

    return (round(clamp01(cx), 4), round(clamp01(cy), 4))


def is_danger_zone(
    x: float,
    y: float,
    *,
    screen: str | None = None,
) -> bool:
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    norm_screen = screen.strip().upper() if isinstance(screen, str) else None
    if norm_screen in ("BG_INTRO", "BG_LOBBY"):
        return False
    if norm_screen == "HERO_SELECT" and 0.35 <= x <= 0.65 and y <= 0.84:
        return False
    return y >= DANGER_ZONE_MIN_Y


def _project_fallback(
    coords: tuple[float, float],
    geometry: BoardGeometry | None,
) -> tuple[float, float]:
    if geometry is None:
        return coords
    return project_reference_coords(coords[0], coords[1], geometry)


def _is_safe_bg_lobby_play_click(x: float, y: float) -> bool:
    return 0.58 <= x <= 0.90 and 0.65 <= y <= 0.89


def apply_lobby_safety_guardrail(
    action: ParsedUIAction,
    *,
    phase: str,
    geometry: BoardGeometry | None = None,
) -> ParsedUIAction:
    if not action.valid or action.kind is None:
        return action

    base_think = action.think_text.strip()

    if action.screen == "TUTORIAL_POPUP":
        tx, ty = _project_fallback(TUTORIAL_OK_COORDS, geometry)
        note = (
            f"[Guardrail] TUTORIAL_POPUP -> deterministic OK (好！) "
            f"target ({tx:.2f}, {ty:.2f})."
        )
        think_text = f"{base_think} | {note}" if base_think else note
        return ParsedUIAction(
            kind="click",
            x1=tx,
            y1=ty,
            x2=tx,
            y2=ty,
            think_text=think_text,
            valid=True,
            raw_action=f"CLICK {tx:.2f} {ty:.2f}",
            error=None,
            screen="TUTORIAL_POPUP",
            guardrail_applied=True,
            label_override="DISMISS TUTORIAL_POPUP -> OK (好！)",
        )

    if action.screen == "DISCONNECT_POPUP":
        note = (
            "[Guardrail] DISCONNECT_POPUP detected (关闭/游戏连接中断/Disconnected) "
            "-> pausing click for Hearthstone relaunch."
        )
        think_text = f"{base_think} | {note}" if base_think else note
        return ParsedUIAction(
            kind="wait",
            think_text=think_text,
            valid=True,
            raw_action="WAIT",
            error=None,
            screen="DISCONNECT_POPUP",
            guardrail_applied=True,
            label_override="DISCONNECT_POPUP -> Relaunch Hearthstone",
        )

    if action.screen == "POPUP" and action.kind == "wait":
        tx, ty = _project_fallback(POPUP_DISMISS_COORDS, geometry)
        note = (
            f"[Guardrail] POPUP WAIT -> safe dismiss click at "
            f"({tx:.2f}, {ty:.2f})."
        )
        think_text = f"{base_think} | {note}" if base_think else note
        return ParsedUIAction(
            kind="click",
            x1=tx,
            y1=ty,
            x2=tx,
            y2=ty,
            think_text=think_text,
            valid=True,
            raw_action=f"CLICK {tx:.2f} {ty:.2f}",
            error=None,
            screen="POPUP",
            guardrail_applied=True,
            label_override="DISMISS POPUP -> Safe top area",
        )

    if phase not in ("lobby", "game_over"):
        return action

    if action.screen == "GAME_OVER":
        tx, ty = _project_fallback(GAME_OVER_CONTINUE_COORDS, geometry)
        note = (
            f"[Guardrail] GAME_OVER -> Click to Continue (点击继续) "
            f"target ({tx:.2f}, {ty:.2f})."
        )
        think_text = f"{base_think} | {note}" if base_think else note
        return ParsedUIAction(
            kind="click",
            x1=tx,
            y1=ty,
            x2=tx,
            y2=ty,
            think_text=think_text,
            valid=True,
            raw_action=f"CLICK {tx:.2f} {ty:.2f}",
            error=None,
            screen="GAME_OVER",
            guardrail_applied=True,
            label_override="DISMISS GAME_OVER -> Click to Continue (点击继续)",
        )

    if action.screen == "MAIN_MENU":
        if (
            action.kind == "click"
            and action.x1 is not None
            and action.y1 is not None
            and 0.38 <= action.x1 <= 0.62
            and 0.36 <= action.y1 <= 0.42
        ):
            return action
        tx, ty = _project_fallback(BATTLEGROUNDS_MENU_COORDS, geometry)
        note = (
            f"[Guardrail] MAIN_MENU -> deterministic Battlegrounds (酒馆战棋) "
            f"target ({tx:.2f}, {ty:.3f})."
        )
        think_text = f"{base_think} | {note}" if base_think else note
        return ParsedUIAction(
            kind="click",
            x1=tx,
            y1=ty,
            x2=tx,
            y2=ty,
            think_text=think_text,
            valid=True,
            raw_action=f"CLICK {tx:.2f} {ty:.3f}",
            error=None,
            screen="MAIN_MENU",
            guardrail_applied=True,
            label_override="NAV MAIN_MENU -> Battlegrounds (酒馆战棋)",
        )

    if action.screen == "BG_INTRO":
        if "开始" in base_think and "出发" not in base_think:
            if (
                action.kind == "click"
                and action.x1 is not None
                and action.y1 is not None
                and _is_safe_bg_lobby_play_click(action.x1, action.y1)
            ):
                vx, vy = action.x1, action.y1
                note = (
                    f"[Guardrail] BG_INTRO mentioned 开始 -> re-tagged BG_LOBBY, "
                    f"keeping VLM target ({vx:.3f}, {vy:.3f})."
                )
                think_text = f"{base_think} | {note}" if base_think else note
                return ParsedUIAction(
                    kind="click",
                    x1=vx,
                    y1=vy,
                    x2=vx,
                    y2=vy,
                    think_text=think_text,
                    valid=True,
                    raw_action=f"CLICK {vx:.3f} {vy:.3f}",
                    error=None,
                    screen="BG_LOBBY",
                    guardrail_applied=True,
                    label_override="NAV BG_LOBBY -> Play (开始)",
                )
            tx, ty = _project_fallback(BG_LOBBY_PLAY_COORDS, geometry)
            note = (
                f"[Guardrail] BG_INTRO mentioned 开始 -> Play (开始) "
                f"fallback ({tx:.3f}, {ty:.3f})."
            )
            think_text = f"{base_think} | {note}" if base_think else note
            return ParsedUIAction(
                kind="click",
                x1=tx,
                y1=ty,
                x2=tx,
                y2=ty,
                think_text=think_text,
                valid=True,
                raw_action=f"CLICK {tx:.3f} {ty:.3f}",
                error=None,
                screen="BG_LOBBY",
                guardrail_applied=True,
                label_override="NAV BG_LOBBY -> Play (开始)",
            )
        tx, ty = _project_fallback(BG_INTRO_GO_COORDS, geometry)
        note = (
            f"[Guardrail] BG_INTRO -> deterministic Let's Go (出发！) "
            f"target ({tx:.2f}, {ty:.2f})."
        )
        think_text = f"{base_think} | {note}" if base_think else note
        return ParsedUIAction(
            kind="click",
            x1=tx,
            y1=ty,
            x2=tx,
            y2=ty,
            think_text=think_text,
            valid=True,
            raw_action=f"CLICK {tx:.2f} {ty:.2f}",
            error=None,
            screen="BG_INTRO",
            guardrail_applied=True,
            label_override="NAV BG_INTRO -> Let's Go (出发！)",
        )

    if action.screen == "COLLECTION_OR_OTHER":
        tx, ty = _project_fallback(SAFE_BACK_COORDS, geometry)
        note = (
            f"[Guardrail] COLLECTION_OR_OTHER -> safe escape Back/返回 "
            f"at ({tx:.2f}, {ty:.2f})."
        )
        think_text = f"{base_think} | {note}" if base_think else note
        return ParsedUIAction(
            kind="click",
            x1=tx,
            y1=ty,
            x2=tx,
            y2=ty,
            think_text=think_text,
            valid=True,
            raw_action=f"CLICK {tx:.2f} {ty:.2f}",
            error=None,
            screen="COLLECTION_OR_OTHER",
            guardrail_applied=True,
            label_override="SAFE ESCAPE -> Back from Collection/Other",
        )

    low_think = base_think.lower()
    if (
        action.screen is None
        and action.kind == "click"
        and action.x1 is not None
        and action.y1 is not None
        and _is_safe_bg_lobby_play_click(action.x1, action.y1)
        and (
            "battlegrounds lobby" in low_think
            or ("开始" in base_think and "出发" not in base_think)
        )
    ):
        vx, vy = action.x1, action.y1
        note = (
            f"[Guardrail] Inferred BG_LOBBY Play (开始) -> "
            f"keeping VLM target ({vx:.3f}, {vy:.3f})."
        )
        think_text = f"{base_think} | {note}" if base_think else note
        return ParsedUIAction(
            kind="click",
            x1=vx,
            y1=vy,
            x2=vx,
            y2=vy,
            think_text=think_text,
            valid=True,
            raw_action=f"CLICK {vx:.3f} {vy:.3f}",
            error=None,
            screen="BG_LOBBY",
            guardrail_applied=True,
            label_override="NAV BG_LOBBY -> Play (开始)",
        )

    blocked_coords: tuple[float, float] | None = None
    if (
        action.kind == "click"
        and action.x1 is not None
        and action.y1 is not None
        and is_danger_zone(action.x1, action.y1, screen=action.screen)
    ):
        blocked_coords = (action.x1, action.y1)
    elif (
        action.kind == "drag"
        and action.x1 is not None
        and action.y1 is not None
        and action.x2 is not None
        and action.y2 is not None
    ):
        if is_danger_zone(action.x1, action.y1, screen=action.screen):
            blocked_coords = (action.x1, action.y1)
        elif is_danger_zone(action.x2, action.y2, screen=action.screen):
            blocked_coords = (action.x2, action.y2)

    if blocked_coords is not None:
        if phase == "game_over" and action.screen == "POPUP":
            tx, ty = _project_fallback(GAME_OVER_CONTINUE_COORDS, geometry)
            note = (
                f"[Guardrail] Post-game POPUP bottom click redirected to safe "
                f"Click to Continue ({tx:.2f}, {ty:.2f})."
            )
            think_text = f"{base_think} | {note}" if base_think else note
            return ParsedUIAction(
                kind="click",
                x1=tx,
                y1=ty,
                x2=tx,
                y2=ty,
                think_text=think_text,
                valid=True,
                raw_action=f"CLICK {tx:.2f} {ty:.2f}",
                error=None,
                screen="GAME_OVER",
                guardrail_applied=True,
                label_override="DISMISS GAME_OVER -> Click to Continue (点击继续)",
            )
        if action.screen == "POPUP":
            tx, ty = _project_fallback(POPUP_DISMISS_COORDS, geometry)
            bx, by = blocked_coords
            note = (
                f"[Guardrail] POPUP danger-zone {action.kind.upper()} at "
                f"({bx:.2f}, {by:.2f}) redirected to safe dismiss click "
                f"({tx:.2f}, {ty:.2f})."
            )
            think_text = f"{base_think} | {note}" if base_think else note
            return ParsedUIAction(
                kind="click",
                x1=tx,
                y1=ty,
                x2=tx,
                y2=ty,
                think_text=think_text,
                valid=True,
                raw_action=f"CLICK {tx:.2f} {ty:.2f}",
                error=None,
                screen="POPUP",
                guardrail_applied=True,
                label_override="DISMISS POPUP -> Safe top area",
            )
        bx, by = blocked_coords
        screen_name = action.screen or "UNKNOWN"
        note = (
            f"[Guardrail] Blocked danger-zone {action.kind.upper()} at "
            f"({bx:.2f}, {by:.2f}) (y >= {DANGER_ZONE_MIN_Y:.2f}, "
            f"screen={screen_name}); converted to WAIT."
        )
        think_text = f"{base_think} | {note}" if base_think else note
        return ParsedUIAction(
            kind="wait",
            x1=None,
            y1=None,
            x2=None,
            y2=None,
            think_text=think_text,
            valid=True,
            raw_action="WAIT",
            error=None,
            screen=action.screen,
            guardrail_applied=True,
            label_override="GUARDRAIL BLOCKED (danger zone) -> WAIT",
        )

    return action


def build_hybrid_multimodal_prompt(
    text_messages: list[dict[str, Any]],
    frame_data_url: str,
) -> list[dict[str, Any]]:
    if not text_messages:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": frame_data_url}},
                    {"type": "text", "text": ""},
                ],
            }
        ]
    result = [dict(msg) for msg in text_messages]
    last = dict(result[-1])
    content = last.get("content", "")
    if isinstance(content, str):
        last["content"] = [
            {"type": "image_url", "image_url": {"url": frame_data_url}},
            {"type": "text", "text": content},
        ]
    elif isinstance(content, list):
        text_blocks = [
            block
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        last["content"] = [
            {"type": "image_url", "image_url": {"url": frame_data_url}},
            *text_blocks,
        ]
    result[-1] = last
    return result


def build_visual_ui_prompt(
    frame_data_url: str,
    *,
    phase: str = "lobby",
    context_hint: str = "",
) -> list[dict[str, Any]]:
    hint = f" Context: {context_hint.strip()}" if context_hint.strip() else ""
    user_text = (
        f"Current UI phase: {phase}.{hint}\n"
        "Output <think>, <screen> (BG_LOBBY|BG_INTRO|MAIN_MENU|HERO_SELECT|"
        "GAME_OVER|TUTORIAL_POPUP|POPUP|COLLECTION_OR_OTHER|IN_MATCH), "
        "and <ui_action> (CLICK x y / DRAG / WAIT)."
    )
    return [
        {"role": "system", "content": VISUAL_UI_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": frame_data_url}},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def ui_action_to_overlay(
    action: ParsedUIAction,
    *,
    label: str = "",
    interrupted: bool = False,
    timestamp: str | None = None,
) -> dict[str, Any] | None:
    if not action.valid or action.kind not in ("click", "drag"):
        return None
    x1 = round(clamp01(action.x1 or 0.0), 4)
    y1 = round(clamp01(action.y1 or 0.0), 4)
    x2 = round(clamp01(action.x2 if action.x2 is not None else x1), 4)
    y2 = round(clamp01(action.y2 if action.y2 is not None else y1), 4)
    bw = 0.10 if action.kind == "drag" else 0.08
    bh = 0.18 if action.kind == "drag" else 0.10
    bx = round(clamp01(x1 - bw / 2.0), 4)
    by = round(clamp01(y1 - bh / 2.0), 4)
    bw = round(clamp01(min(bw, 1.0 - bx)), 4)
    bh = round(clamp01(min(bh, 1.0 - by)), 4)
    return {
        "kind": action.kind,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "box": [bx, by, bw, bh],
        "label": label or action.label,
        "interrupted": bool(interrupted),
        "screen": action.screen,
        "guardrail_applied": bool(action.guardrail_applied),
        "timestamp": timestamp or _utc_now(),
    }


_BILIBILI_ROOM_RE = re.compile(r"^[0-9]+$")


def validate_bilibili_room_id(room_id: str | int | None) -> str | None:
    if room_id is None:
        return None
    if isinstance(room_id, bool):
        raise ValueError("Bilibili room ID must be numeric digits, not bool")
    cleaned = str(room_id).strip()
    if not cleaned or not _BILIBILI_ROOM_RE.fullmatch(cleaned) or int(cleaned) <= 0:
        raise ValueError(
            f"Invalid Bilibili room ID {room_id!r}: must contain strictly positive "
            "numeric digits (e.g. '22637261')"
        )
    return cleaned


def build_stream_telemetry(
    *,
    bilibili_room_id: str | int | None = None,
    youtube_video_id: str | None = None,
    live_mjpeg_url: str | None = None,
    provider: Literal["bilibili", "youtube", "mjpeg"] | None = None,
) -> dict[str, Any] | None:
    clean_bili = validate_bilibili_room_id(bilibili_room_id)
    clean_yt = (
        str(youtube_video_id).strip() or None
        if youtube_video_id is not None
        else None
    )
    clean_live = validate_live_stream_url(live_mjpeg_url)
    if clean_bili is None and clean_yt is None and clean_live is None:
        return None
    if provider is not None:
        if provider not in ("bilibili", "youtube", "mjpeg"):
            raise ValueError(
                f"Unsupported stream provider {provider!r}; "
                "expected 'bilibili', 'youtube', or 'mjpeg'"
            )
        resolved_provider: Literal["bilibili", "youtube", "mjpeg"] = provider
    elif clean_bili is not None:
        resolved_provider = "bilibili"
    elif clean_yt is not None:
        resolved_provider = "youtube"
    else:
        resolved_provider = "mjpeg"
    payload: dict[str, Any] = {
        "provider": resolved_provider,
        "bilibili_room_id": clean_bili,
        "youtube_video_id": clean_yt,
    }
    if clean_live is not None:
        payload["live_mjpeg_url"] = clean_live
    return payload


def build_duplex_telemetry(
    *,
    enabled: bool = True,
    capture_hz: float = 2.5,
    vision_latency_ms: float = 0.0,
    frame_diff: float = 0.0,
    interrupts: int = 0,
    multimodal_train: bool = False,
    visual_mode: Literal["hybrid", "visual", "text"] = "hybrid",
    overlay: dict[str, Any] | None = None,
    last_think: str = "",
    stream: dict[str, Any] | None = None,
) -> dict[str, Any]:
    clean_overlay: dict[str, Any] | None = None
    if isinstance(overlay, dict):
        x1 = round(clamp01(float(overlay.get("x1", 0.0))), 4)
        y1 = round(clamp01(float(overlay.get("y1", 0.0))), 4)
        x2 = round(clamp01(float(overlay.get("x2", x1))), 4)
        y2 = round(clamp01(float(overlay.get("y2", y1))), 4)
        raw_box = overlay.get("box")
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            box = [round(clamp01(float(v)), 4) for v in raw_box]
        else:
            box = [
                round(clamp01(x1 - 0.04), 4),
                round(clamp01(y1 - 0.05), 4),
                0.08,
                0.10,
            ]
        raw_screen = overlay.get("screen")
        clean_overlay = {
            "kind": str(overlay.get("kind", "click")),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "box": box,
            "label": str(overlay.get("label", "")),
            "interrupted": bool(overlay.get("interrupted", False)),
            "screen": str(raw_screen) if raw_screen is not None else None,
            "guardrail_applied": bool(overlay.get("guardrail_applied", False)),
            "timestamp": str(overlay.get("timestamp") or _utc_now()),
        }
    clean_stream: dict[str, Any] | None = None
    if isinstance(stream, dict):
        clean_stream = build_stream_telemetry(
            bilibili_room_id=stream.get("bilibili_room_id"),
            youtube_video_id=stream.get("youtube_video_id"),
            live_mjpeg_url=stream.get("live_mjpeg_url"),
            provider=stream.get("provider"),
        )
    payload: dict[str, Any] = {
        "enabled": bool(enabled),
        "capture_hz": round(float(capture_hz), 2),
        "vision_latency_ms": max(0, int(round(float(vision_latency_ms)))),
        "frame_diff": round(max(0.0, float(frame_diff)), 4),
        "interrupts": max(0, int(interrupts)),
        "multimodal_train": bool(multimodal_train),
        "visual_mode": visual_mode,
        "overlay": clean_overlay,
        "last_think": str(last_think or "").strip(),
    }
    if clean_stream is not None:
        payload["stream"] = clean_stream
    return payload


@dataclass
class InterruptEvent:
    reason: str
    frame_diff: float
    timestamp: float
    phase: str | None = None


class DuplexStreamController:
    def __init__(
        self,
        executor: BaseExecutor,
        *,
        tailer: PowerLogTailer | None = None,
        capture_hz: float = 2.5,
        frame_width: int = 640,
        frame_height: int = 360,
        jpeg_quality: int = 70,
        diff_gate: FrameDiffGate | None = None,
        frame_buffer: RollingFrameBuffer | None = None,
        on_decision: Callable[[BufferedFrame | None], Awaitable[None]] | None = None,
        stuck_click_threshold: int = 3,
        stuck_coord_tol: float = 0.03,
        stuck_frame_diff_threshold: float = 0.05,
        stuck_force_restart_threshold: int = 5,
    ):
        if capture_hz <= 0:
            raise ValueError("capture_hz must be > 0")
        self.executor = executor
        self.tailer = tailer
        self.capture_hz = float(capture_hz)
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.jpeg_quality = int(jpeg_quality)
        self.diff_gate = diff_gate or FrameDiffGate()
        self.frame_buffer = frame_buffer or RollingFrameBuffer(max_frames=2)
        self.on_decision = on_decision
        self.stuck_click_threshold = max(2, int(stuck_click_threshold))
        self.stuck_coord_tol = max(0.0, float(stuck_coord_tol))
        self.stuck_frame_diff_threshold = max(0.0, float(stuck_frame_diff_threshold))
        self.stuck_force_restart_threshold = max(1, int(stuck_force_restart_threshold))

        self._stop_event = asyncio.Event()
        self._decision_signal = asyncio.Event()
        self._perception_task: asyncio.Task[None] | None = None
        self._action_task: asyncio.Task[None] | None = None

        self._action_in_flight = False
        self._last_action_interrupted = False
        self._last_phase: str | None = (
            tailer.state.phase if tailer is not None else None
        )
        self._last_discover_count: int = (
            len(tailer.state.discover_options) if tailer is not None else 0
        )
        self._last_ui_click_coords: tuple[float, float] | None = None
        self._stuck_click_count: int = 0
        self._stuck_recovery_idx: int = 0
        self.consecutive_stuck_recoveries: int = 0
        self._stuck_recovery_anchor_rgb: np.ndarray | None = None

        self.frames_captured = 0
        self.frames_accepted = 0
        self.frames_skipped = 0
        self.consecutive_frame_failures = 0
        self.interrupt_count = 0
        self.last_frame_diff = 0.0
        self.last_vision_latency_ms = 0.0
        self.last_overlay: dict[str, Any] | None = None
        self.last_think: str = ""
        self.interrupt_events: list[InterruptEvent] = []

    @property
    def action_in_flight(self) -> bool:
        return self._action_in_flight

    @property
    def running(self) -> bool:
        return self._perception_task is not None and not self._perception_task.done()

    async def start(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self._perception_task = asyncio.create_task(
            self._perception_loop(), name="duplex-perception"
        )
        self._action_task = asyncio.create_task(
            self._action_loop(), name="duplex-action"
        )

    async def stop(self) -> None:
        self._stop_event.set()
        self._decision_signal.set()
        tasks = [
            t
            for t in (self._perception_task, self._action_task)
            if t is not None and not t.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._perception_task = None
        self._action_task = None

    async def __aenter__(self) -> DuplexStreamController:
        await self.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.stop()

    @contextlib.asynccontextmanager
    async def action_guard(self):
        self._action_in_flight = True
        self._last_action_interrupted = False
        try:
            yield
        finally:
            self._action_in_flight = False

    async def trigger_barge_in(
        self, reason: str, *, frame_diff: float, phase: str | None = None
    ) -> dict[str, Any]:
        self.interrupt_count += 1
        self._last_action_interrupted = True
        self.interrupt_events.append(
            InterruptEvent(
                reason=reason,
                frame_diff=frame_diff,
                timestamp=time.monotonic(),
                phase=phase,
            )
        )
        return await self.executor.interrupt()

    async def perceive_once(self) -> BufferedFrame | None:
        phase_barge_reason: str | None = None
        current_phase: str | None = None
        if self.tailer is not None:
            self.tailer.poll_once()
            state = self.tailer.state
            current_phase = state.phase
            discover_count = len(state.discover_options)
            if self._last_phase is not None and current_phase != self._last_phase:
                if current_phase in ("combat", "game_over"):
                    phase_barge_reason = (
                        f"phase_transition:{self._last_phase}->{current_phase}"
                    )
            if discover_count > 0 and self._last_discover_count == 0:
                phase_barge_reason = "discover_popup"
            self._last_phase = current_phase
            self._last_discover_count = discover_count

        try:
            frame = await self.executor.capture_frame(
                width=self.frame_width,
                height=self.frame_height,
                quality=self.jpeg_quality,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.consecutive_frame_failures += 1
            if self.consecutive_frame_failures in (1, 5, 20) or (
                self.consecutive_frame_failures % 50 == 0
            ):
                logger.warning(
                    "Frame capture failed in perceive_once (#%d): %s: %s",
                    self.consecutive_frame_failures,
                    type(exc).__name__,
                    exc,
                )
            frame = None

        if frame is None:
            if phase_barge_reason and self._action_in_flight:
                await self.trigger_barge_in(
                    phase_barge_reason,
                    frame_diff=self.last_frame_diff,
                    phase=current_phase,
                )
            return None

        self.consecutive_frame_failures = 0
        self.frames_captured += 1
        self.last_vision_latency_ms = float(frame.latency_ms)
        diff_res = self.diff_gate.evaluate(frame.jpeg_bytes)
        self.last_frame_diff = diff_res.diff

        barge_reason: str | None = None
        if diff_res.scene_cut:
            barge_reason = "scene_cut"
        elif phase_barge_reason is not None:
            barge_reason = phase_barge_reason

        if barge_reason is not None and self._action_in_flight:
            await self.trigger_barge_in(
                barge_reason,
                frame_diff=diff_res.diff,
                phase=current_phase,
            )

        if diff_res.accepted:
            self.frames_accepted += 1
            if self.frames_captured > 1 and self._has_genuine_screen_transition(
                frame_diff=diff_res.diff,
                frame_bytes=frame.jpeg_bytes,
            ):
                self._stuck_recovery_idx = 0
                self.consecutive_stuck_recoveries = 0
                self._stuck_recovery_anchor_rgb = None
            buffered = self.frame_buffer.push(
                frame,
                diff=diff_res.diff,
                scene_cut=diff_res.scene_cut,
            )
            self._decision_signal.set()
            return buffered

        self.frames_skipped += 1
        return None

    async def _perception_loop(self) -> None:
        interval = 1.0 / self.capture_hz
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                await self.perceive_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            elapsed = time.monotonic() - t0
            sleep_for = max(0.005, interval - elapsed)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_for)
            except asyncio.TimeoutError:
                pass

    async def _action_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._decision_signal.wait(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            self._decision_signal.clear()
            if self._stop_event.is_set():
                break
            if self.on_decision is not None:
                latest = self.frame_buffer.latest()
                try:
                    await self.on_decision(latest)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass

    async def ensure_latest_frame(self, *, force: bool = False) -> BufferedFrame | None:
        if force:
            try:
                frame = await self.executor.capture_frame(
                    width=self.frame_width,
                    height=self.frame_height,
                    quality=self.jpeg_quality,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.consecutive_frame_failures += 1
                logger.warning(
                    "Forced frame capture failed (#%d): %s: %s",
                    self.consecutive_frame_failures,
                    type(exc).__name__,
                    exc,
                )
                frame = None
            if frame is not None:
                self.consecutive_frame_failures = 0
                self.frames_captured += 1
                self.frames_accepted += 1
                self.last_vision_latency_ms = float(frame.latency_ms)
                return self.frame_buffer.push(
                    frame,
                    diff=self.last_frame_diff,
                    scene_cut=False,
                )
        latest = self.frame_buffer.latest()
        if latest is not None:
            return latest
        try:
            return await self.perceive_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.consecutive_frame_failures += 1
            logger.warning(
                "ensure_latest_frame perceive_once failed (#%d): %s: %s",
                self.consecutive_frame_failures,
                type(exc).__name__,
                exc,
            )
            return None

    async def execute_ui_action(self, action: ParsedUIAction) -> ExecutionResult:
        if not action.valid or action.kind == "wait" or action.kind is None:
            return ExecutionResult(
                ok=True,
                mode=self.executor.mode,
                latency_ms=0.0,
                detail={
                    "ui_action": "wait",
                    "screen": action.screen,
                    "guardrail_applied": bool(action.guardrail_applied),
                },
            )
        geom = self.executor.geometry
        if action.kind == "click":
            assert action.x1 is not None and action.y1 is not None
            pt = normalized_to_pixel(action.x1, action.y1, geom)
            async with self.action_guard():
                res = await self.executor.click(pt.x, pt.y)
            interrupted = bool(res.interrupted or self._last_action_interrupted)
            overlay = normalize_overlay_coords(
                "click",
                pt.x,
                pt.y,
                pt.x,
                pt.y,
                geom,
                label=action.label,
                interrupted=interrupted,
            )
            overlay["screen"] = action.screen
            overlay["guardrail_applied"] = bool(action.guardrail_applied)
            res.detail["normalized_overlay"] = overlay
            res.interrupted = interrupted
            self.last_overlay = overlay
            return res

        assert (
            action.x1 is not None
            and action.y1 is not None
            and action.x2 is not None
            and action.y2 is not None
        )
        p1 = normalized_to_pixel(action.x1, action.y1, geom)
        p2 = normalized_to_pixel(action.x2, action.y2, geom)
        async with self.action_guard():
            res = await self.executor.drag(p1.x, p1.y, p2.x, p2.y)
        interrupted = bool(res.interrupted or self._last_action_interrupted)
        overlay = normalize_overlay_coords(
            "drag",
            p1.x,
            p1.y,
            p2.x,
            p2.y,
            geom,
            label=action.label,
            interrupted=interrupted,
        )
        overlay["screen"] = action.screen
        overlay["guardrail_applied"] = bool(action.guardrail_applied)
        res.detail["normalized_overlay"] = overlay
        res.interrupted = interrupted
        self.last_overlay = overlay
        return res

    def reset_stuck_state(self) -> None:
        self._last_ui_click_coords = None
        self._stuck_click_count = 0
        self._stuck_recovery_idx = 0
        self.consecutive_stuck_recoveries = 0
        self._stuck_recovery_anchor_rgb = None

    def _has_genuine_screen_transition(
        self,
        *,
        frame_diff: float,
        frame_bytes: bytes | None = None,
    ) -> bool:
        if frame_diff < self.stuck_frame_diff_threshold:
            return False
        if self._stuck_recovery_anchor_rgb is not None and frame_bytes:
            cur_rgb = _decode_downsampled_rgb(frame_bytes)
            if (
                cur_rgb is not None
                and cur_rgb.shape == self._stuck_recovery_anchor_rgb.shape
            ):
                anchor_diff = float(
                    np.mean(np.abs(cur_rgb - self._stuck_recovery_anchor_rgb))
                )
                transition_thresh = max(
                    self.stuck_frame_diff_threshold,
                    float(self.diff_gate.scene_cut_threshold),
                )
                return anchor_diff >= transition_thresh
        return True

    def _apply_stuck_click_safeguard(
        self,
        action: ParsedUIAction,
        *,
        frame_diff: float,
        frame_bytes: bytes | None = None,
    ) -> tuple[ParsedUIAction, bool]:
        genuine_transition = self._has_genuine_screen_transition(
            frame_diff=frame_diff,
            frame_bytes=frame_bytes,
        )
        if (
            not action.valid
            or action.kind != "click"
            or action.x1 is None
            or action.y1 is None
        ):
            self._last_ui_click_coords = None
            self._stuck_click_count = 0
            if genuine_transition or action.screen == "IN_MATCH":
                self._stuck_recovery_idx = 0
                self.consecutive_stuck_recoveries = 0
                self._stuck_recovery_anchor_rgb = None
            return action, False

        coords = (action.x1, action.y1)
        same_spot = (
            self._last_ui_click_coords is not None
            and abs(coords[0] - self._last_ui_click_coords[0]) <= self.stuck_coord_tol
            and abs(coords[1] - self._last_ui_click_coords[1]) <= self.stuck_coord_tol
        )
        if same_spot and not genuine_transition:
            self._stuck_click_count += 1
        else:
            self._last_ui_click_coords = coords
            self._stuck_click_count = 1
            if genuine_transition:
                self._stuck_recovery_idx = 0
                self.consecutive_stuck_recoveries = 0
                self._stuck_recovery_anchor_rgb = None
            return action, False

        if self._stuck_click_count < self.stuck_click_threshold:
            return action, False

        if self._stuck_recovery_anchor_rgb is None and frame_bytes:
            self._stuck_recovery_anchor_rgb = _decode_downsampled_rgb(frame_bytes)

        geom = self.executor.geometry
        detected_play = (
            detect_bg_lobby_play_button(frame_bytes, geom)
            if frame_bytes
            else None
        )
        play_target = (
            detected_play
            if detected_play is not None
            else project_reference_coords(*BG_LOBBY_PLAY_COORDS, geom)
        )
        intro_target = project_reference_coords(*BG_INTRO_GO_COORDS, geom)
        menu_target = project_reference_coords(*BATTLEGROUNDS_MENU_COORDS, geom)
        tutorial_target = project_reference_coords(*TUTORIAL_OK_COORDS, geom)
        popup_target = project_reference_coords(*POPUP_DISMISS_COORDS, geom)
        back_target = project_reference_coords(*SAFE_BACK_COORDS, geom)
        hero_confirm_target = project_reference_coords(*HERO_CONFIRM_COORDS, geom)

        screen = action.screen
        candidates: list[tuple[tuple[float, float] | None, str, str | None]]
        if screen == "BG_LOBBY":
            candidates = [
                (
                    play_target,
                    "STUCK RECOVERY -> BG_LOBBY Play (开始)",
                    "BG_LOBBY",
                ),
                (
                    intro_target,
                    "STUCK RECOVERY -> BG_INTRO Let's Go (出发！)",
                    "BG_INTRO",
                ),
                (
                    tutorial_target,
                    "STUCK RECOVERY -> Dismiss Popup (好！)",
                    "TUTORIAL_POPUP",
                ),
            ]
        elif screen == "BG_INTRO":
            candidates = [
                (
                    play_target,
                    "STUCK RECOVERY -> BG_LOBBY Play (开始)",
                    "BG_LOBBY",
                ),
                (
                    tutorial_target,
                    "STUCK RECOVERY -> Dismiss Popup (好！)",
                    "TUTORIAL_POPUP",
                ),
                (None, "STUCK RECOVERY -> WAIT", screen),
            ]
        elif screen in ("GAME_OVER", "POPUP", "TUTORIAL_POPUP"):
            candidates = [
                (
                    play_target,
                    "STUCK RECOVERY -> BG_LOBBY Play (开始)",
                    "BG_LOBBY",
                ),
                (
                    menu_target,
                    "STUCK RECOVERY -> MAIN_MENU Battlegrounds (酒馆战棋)",
                    "MAIN_MENU",
                ),
                (
                    tutorial_target,
                    "STUCK RECOVERY -> Dismiss Popup (好！)",
                    "TUTORIAL_POPUP",
                ),
                (
                    popup_target,
                    "STUCK RECOVERY -> Top Dismiss (POPUP)",
                    "POPUP",
                ),
                (
                    back_target,
                    "STUCK RECOVERY -> Back (返回)",
                    "COLLECTION_OR_OTHER",
                ),
            ]
        elif screen == "HERO_SELECT":
            candidates = [
                (
                    hero_confirm_target,
                    "STUCK RECOVERY -> Confirm Hero (确认)",
                    "HERO_SELECT",
                ),
                (
                    tutorial_target,
                    "STUCK RECOVERY -> Dismiss Popup (好！)",
                    "TUTORIAL_POPUP",
                ),
                (None, "STUCK RECOVERY -> WAIT", screen),
            ]
        else:
            candidates = [
                (
                    tutorial_target,
                    "STUCK RECOVERY -> Dismiss Popup (好！)",
                    "TUTORIAL_POPUP",
                ),
                (None, "STUCK RECOVERY -> WAIT", screen),
            ]

        picked: tuple[tuple[float, float] | None, str, str | None] | None = None
        for offset in range(len(candidates)):
            cand = candidates[(self._stuck_recovery_idx + offset) % len(candidates)]
            cand_coords = cand[0]
            if cand_coords is None or (
                abs(cand_coords[0] - coords[0]) > self.stuck_coord_tol
                or abs(cand_coords[1] - coords[1]) > self.stuck_coord_tol
            ):
                picked = cand
                self._stuck_recovery_idx = (
                    self._stuck_recovery_idx + offset + 1
                ) % len(candidates)
                break
        if picked is None:
            picked = (None, "STUCK RECOVERY -> WAIT", screen)

        self._stuck_click_count = 0
        self.consecutive_stuck_recoveries += 1
        fb_coords, fb_label, fb_screen = picked
        base_think = action.think_text.strip()
        logger.warning(
            "Visual UI stuck-loop detected (%d clicks near (%.2f, %.2f), "
            "diff=%.4f, screen=%s, recovery=%d/%d); applying %s",
            self.stuck_click_threshold,
            coords[0],
            coords[1],
            frame_diff,
            screen,
            self.consecutive_stuck_recoveries,
            self.stuck_force_restart_threshold,
            fb_label,
        )
        if fb_coords is None:
            self._last_ui_click_coords = None
            note = (
                f"[StuckGuard] Repeated click near ({coords[0]:.2f}, {coords[1]:.2f}) "
                f"with low frame diff ({frame_diff:.4f}); switching to WAIT."
            )
            return (
                ParsedUIAction(
                    kind="wait",
                    x1=None,
                    y1=None,
                    x2=None,
                    y2=None,
                    think_text=f"{base_think} | {note}" if base_think else note,
                    valid=True,
                    raw_action="WAIT",
                    error=None,
                    screen=fb_screen,
                    guardrail_applied=True,
                    label_override=fb_label,
                ),
                True,
            )

        fx, fy = fb_coords
        self._last_ui_click_coords = (fx, fy)
        note = (
            f"[StuckGuard] Repeated click near ({coords[0]:.2f}, {coords[1]:.2f}) "
            f"with low frame diff ({frame_diff:.4f}); trying fallback "
            f"({fx:.2f}, {fy:.2f}) [{fb_label}]."
        )
        return (
            ParsedUIAction(
                kind="click",
                x1=fx,
                y1=fy,
                x2=fx,
                y2=fy,
                think_text=f"{base_think} | {note}" if base_think else note,
                valid=True,
                raw_action=f"CLICK {fx:.2f} {fy:.2f}",
                error=None,
                screen=fb_screen,
                guardrail_applied=True,
                label_override=fb_label,
            ),
            True,
        )

    async def step_visual_ui_grounding(
        self,
        client: Any,
        model_name: str,
        *,
        max_tokens: int = 120,
        phase: str = "lobby",
        context_hint: str = "",
        allow_screens: tuple[str, ...] | None = None,
        temperature: float = 0.15,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        force: bool = False,
        execute: bool = True,
        skip_rl_record: bool = True,
        use_base_model: bool = True,
    ) -> dict[str, Any]:
        try:
            buffered = await self.ensure_latest_frame(force=force)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err_msg = f"Frame capture error: {type(exc).__name__}: {exc}"
            logger.warning(
                "Visual UI grounding frame capture failed (phase=%s): %s",
                phase,
                err_msg,
            )
            return {
                "ok": False,
                "error": err_msg,
                "frame_error": True,
                "parsed": None,
                "execution": None,
                "overlay": None,
                "think_text": self.last_think,
                "screen": None,
                "rating": None,
                "guardrail_applied": False,
                "stuck_recovery": False,
                "needs_force_restart": False,
                "consecutive_stuck_recoveries": self.consecutive_stuck_recoveries,
                "latency_ms": 0.0,
                "visual_mode": "visual",
            }
        if buffered is None:
            return {
                "ok": False,
                "error": "No frame available for visual UI grounding",
                "frame_error": True,
                "rating": None,
                "needs_force_restart": False,
                "consecutive_stuck_recoveries": self.consecutive_stuck_recoveries,
            }
        messages = build_visual_ui_prompt(
            buffered.frame.data_url,
            phase=phase,
            context_hint=context_hint,
        )
        t0 = time.monotonic()
        create_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        extra_body = sampling_extra_body(repetition_penalty)
        if extra_body is not None:
            create_kwargs["extra_body"] = extra_body
        extra_headers = archon_headers(
            base_model=use_base_model, record=not skip_rl_record
        )
        if extra_headers:
            create_kwargs["extra_headers"] = extra_headers
        try:
            response = await client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            latency_ms = (time.monotonic() - t0) * 1000.0
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Visual UI grounding inference error (phase=%s): %s",
                phase,
                err_msg,
            )
            self.last_think = f"[Visual UI error] {err_msg[:240]}"
            is_timeout = (
                isinstance(exc, (TimeoutError, asyncio.TimeoutError))
                or "timeout" in type(exc).__name__.lower()
                or "timed out" in str(exc).lower()
            )
            return {
                "ok": False,
                "error": err_msg,
                "timeout_error": is_timeout,
                "parsed": None,
                "execution": None,
                "overlay": None,
                "think_text": self.last_think,
                "screen": None,
                "rating": None,
                "guardrail_applied": False,
                "stuck_recovery": False,
                "needs_force_restart": False,
                "consecutive_stuck_recoveries": self.consecutive_stuck_recoveries,
                "latency_ms": latency_ms,
                "visual_mode": "visual",
            }
        latency_ms = (time.monotonic() - t0) * 1000.0
        content = response.choices[0].message.content or ""
        geom = self.executor.geometry
        raw_parsed = parse_ui_action(content)
        vlm_rating = raw_parsed.rating
        parsed = apply_lobby_safety_guardrail(
            raw_parsed, phase=phase, geometry=geom
        )
        if (
            phase in ("lobby", "game_over")
            and allow_screens is None
            and parsed.screen
            in ("GAME_OVER", "BG_INTRO", "POPUP", "COLLECTION_OR_OTHER", None)
        ):
            detected_play = (
                detect_bg_lobby_play_button(buffered.frame.jpeg_bytes, geom)
                if parsed.screen in ("GAME_OVER", "BG_INTRO", "POPUP", None)
                else None
            )
            if detected_play is not None:
                px, py = detected_play
                base_think = parsed.think_text.strip()
                note = (
                    f"[VisualGuard] Glowing blue 开始 button detected at "
                    f"({px:.3f}, {py:.3f}); overriding misclassified "
                    f"{parsed.screen or 'UNKNOWN'} -> BG_LOBBY."
                )
                parsed = ParsedUIAction(
                    kind="click",
                    x1=px,
                    y1=py,
                    x2=px,
                    y2=py,
                    think_text=f"{base_think} | {note}" if base_think else note,
                    valid=True,
                    raw_action=f"CLICK {px:.3f} {py:.3f}",
                    error=None,
                    screen="BG_LOBBY",
                    guardrail_applied=True,
                    label_override="VISUAL GUARD BG_LOBBY -> Play (开始)",
                    rating=vlm_rating,
                )
            else:
                detected_menu = await asyncio.to_thread(
                    detect_main_menu_button,
                    buffered.frame.jpeg_bytes,
                    geom,
                )
                if detected_menu is not None:
                    mx, my = detected_menu
                    base_think = parsed.think_text.strip()
                    note = (
                        "[VisualGuard] MAIN_MENU detected; overriding misclassified "
                        f"{parsed.screen or 'UNKNOWN'} -> MAIN_MENU Battlegrounds "
                        f"(酒馆战棋) at ({mx:.3f}, {my:.3f})."
                    )
                    parsed = ParsedUIAction(
                        kind="click",
                        x1=mx,
                        y1=my,
                        x2=mx,
                        y2=my,
                        think_text=f"{base_think} | {note}" if base_think else note,
                        valid=True,
                        raw_action=f"CLICK {mx:.3f} {my:.3f}",
                        error=None,
                        screen="MAIN_MENU",
                        guardrail_applied=True,
                        label_override=(
                            "VISUAL GUARD MAIN_MENU -> Battlegrounds (酒馆战棋)"
                        ),
                        rating=None,
                    )

        rating: int | None = None
        if parsed.screen == "BG_LOBBY":
            rating = await asyncio.to_thread(
                extract_bg_lobby_rating,
                buffered.frame.jpeg_bytes,
                geom,
                screen=parsed.screen,
            )
            if rating is None:
                rating = vlm_rating

        stuck_recovery = False
        needs_force_restart = False
        if not execute:
            self.last_think = parsed.think_text
            overlay = ui_action_to_overlay(parsed)
            return {
                "ok": True,
                "response_id": response.id,
                "parsed": parsed,
                "execution": None,
                "overlay": overlay,
                "think_text": parsed.think_text,
                "screen": parsed.screen,
                "rating": rating,
                "guardrail_applied": parsed.guardrail_applied,
                "stuck_recovery": False,
                "needs_force_restart": False,
                "consecutive_stuck_recoveries": self.consecutive_stuck_recoveries,
                "latency_ms": latency_ms,
                "visual_mode": "visual",
            }

        if allow_screens is not None and parsed.screen not in allow_screens:
            parsed = ParsedUIAction(
                kind="wait",
                x1=None,
                y1=None,
                x2=None,
                y2=None,
                think_text=parsed.think_text,
                valid=True,
                raw_action="WAIT",
                error=None,
                screen=parsed.screen,
                guardrail_applied=parsed.guardrail_applied,
                label_override=parsed.label_override,
            )
        else:
            parsed, stuck_recovery = self._apply_stuck_click_safeguard(
                parsed,
                frame_diff=buffered.diff,
                frame_bytes=buffered.frame.jpeg_bytes,
            )
            if (
                self.consecutive_stuck_recoveries
                >= self.stuck_force_restart_threshold
            ):
                needs_force_restart = True
                logger.warning(
                    "Visual UI stuck-recovery exhausted (%d/%d consecutive "
                    "recoveries without screen transition, diff=%.4f, screen=%s); "
                    "requesting Hearthstone force_restart",
                    self.consecutive_stuck_recoveries,
                    self.stuck_force_restart_threshold,
                    buffered.diff,
                    parsed.screen,
                )

        self.last_think = parsed.think_text
        exec_result = await self.execute_ui_action(parsed)
        overlay = exec_result.detail.get("normalized_overlay") or ui_action_to_overlay(
            parsed, interrupted=exec_result.interrupted
        )
        if overlay is not None:
            self.last_overlay = overlay
        return {
            "ok": True,
            "response_id": response.id,
            "parsed": parsed,
            "execution": exec_result,
            "overlay": overlay,
            "think_text": parsed.think_text,
            "screen": parsed.screen,
            "rating": rating,
            "guardrail_applied": parsed.guardrail_applied,
            "stuck_recovery": stuck_recovery,
            "needs_force_restart": needs_force_restart,
            "consecutive_stuck_recoveries": self.consecutive_stuck_recoveries,
            "latency_ms": latency_ms,
            "visual_mode": "visual",
        }

    def telemetry_dict(
        self,
        *,
        multimodal_train: bool = False,
        visual_mode: Literal["hybrid", "visual", "text"] = "hybrid",
        overlay: dict[str, Any] | None = None,
        last_think: str | None = None,
        stream: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return build_duplex_telemetry(
            enabled=True,
            capture_hz=self.capture_hz,
            vision_latency_ms=self.last_vision_latency_ms,
            frame_diff=self.last_frame_diff,
            interrupts=self.interrupt_count,
            multimodal_train=multimodal_train,
            visual_mode=visual_mode,
            overlay=overlay if overlay is not None else self.last_overlay,
            last_think=self.last_think if last_think is None else last_think,
            stream=stream,
        )
