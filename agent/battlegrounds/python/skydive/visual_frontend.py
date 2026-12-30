from __future__ import annotations

import atexit
import base64
import hashlib
import io
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from skydive.duplex import (
    _ocr_pil_image_macos_vision,
    detect_bg_lobby_play_button,
    extract_bg_lobby_rating,
    extract_placement_from_text,
)
from skydive.executor import (
    BoardGeometry,
    ExecutionResult,
    ExecutorCommand,
    clamp01,
    normalized_to_pixel,
)
from skydive.plugin import (
    PRIMITIVE_VISUAL_OPS,
    EpisodeOutcome,
    StepFeedback,
    TrajectoryStep,
    VisualAction,
    VisualObservation,
    ground_primitive_action,
)
from skydive.reward import (
    BLUNDER_PENALTY_MIN,
    COMBAT_DELTA_MAX,
    COMBAT_DELTA_MIN,
    PROCESS_REWARD_MAX,
    PROCESS_REWARD_MIN,
    TEMPO_BONUS_MAX,
    TIMELY_UPGRADE_MAX_TURN,
    TOTAL_REWARD_MAX,
    TOTAL_REWARD_MIN,
    combat_survival_shaping,
    placement_reward,
)
from skydive.vision_policy import ground_vision_action

VISUAL_FRONTEND_WIDTH: int = 960
VISUAL_FRONTEND_HEIGHT: int = 540
VISUAL_STATE_DIM: int = 64

VISUAL_PHASES: tuple[str, ...] = (
    "HERO_SELECT",
    "RECRUIT",
    "DISCOVER",
    "COMBAT",
    "GAME_OVER",
    "BG_LOBBY",
)

SOM_COLORS: dict[str, tuple[int, int, int]] = {
    "shop": (0, 230, 255),
    "board": (80, 255, 110),
    "hand": (255, 185, 30),
    "discover": (255, 90, 230),
    "hero": (100, 195, 255),
    "button": (255, 240, 140),
}

FIXED_BUTTON_BOXES: dict[str, tuple[float, float, float, float, float, float]] = {
    "UPGRADE": (0.398, 0.180, 0.368, 0.112, 0.428, 0.248),
    "ROLL": (0.594, 0.180, 0.566, 0.118, 0.622, 0.242),
    "FREEZE": (0.660, 0.165, 0.634, 0.105, 0.686, 0.228),
    "HERO_POWER": (0.604, 0.765, 0.568, 0.695, 0.640, 0.835),
    "END_TURN": (0.840, 0.460, 0.796, 0.420, 0.884, 0.500),
    "CONFIRM_HERO": (0.500, 0.785, 0.454, 0.745, 0.546, 0.825),
}

DUAL_VISION_SYSTEM_PROMPT = (
    "You are an autonomous pure-vision Hearthstone Battlegrounds AI agent. "
    "The 960x540 screenshot has Set-of-Mark (SoM) tags overlaid on every detected "
    "interactive slot: [S0]..[S6] for tavern shop offers, [B0]..[B6] for your "
    "board minions, [H0]..[H9] for cards in hand, [D0]..[D2] for Discover picks, "
    "[C0]..[C3] for Hero choices, and [UPG]/[ROLL]/[FRZ]/[HP]/[END] for controls. "
    "Strategy: level up regularly on curve, spend coins efficiently, play "
    "minions from hand onto the board when coins are low or empty, and never "
    "BUY when 0 coins remain. "
    "Choose the single best visual action referencing only visible SoM indices. "
    "Allowed actions inside <action>...</action>:\n"
    "- PICK_HERO(i): pick hero [Ci] during hero selection\n"
    "- BUY(i): buy shop card [Si]\n"
    "- PLAY(h) or PLAY(h, b): play hand card [Hh] (optionally onto/near [Bb])\n"
    "- SELL(b): sell board minion [Bb]\n"
    "- SWAP(b1, b2) / REORDER(b1, b2): swap board minions [Bb1] and [Bb2]\n"
    "- DISCOVER(i): pick discover choice [Di]\n"
    "- UPGRADE / REFRESH / FREEZE / HERO_POWER / END_TURN\n"
    "- CLICK(x, y) / DRAG(x1, y1, x2, y2) / WAIT\n"
    "Always include brief visual reasoning in <think>...</think> before "
    "<action>OP</action>. Respond strictly in this format:\n"
    "<think>concise visual reasoning (1-2 sentences)</think>\n"
    "<action>OP</action>\n\n"
    "Example:\n"
    "<think>3 coins visible with [S0]..[S2] in the tavern and empty board; "
    "buying [S0] builds strong early tempo.</think>\n"
    "<action>BUY(0)</action>"
)

_GOLD_SLASH_RE = re.compile(r"(\d{1,2})\s*[/|\\:Il;.,-]\s*(\d{1,2})")
_INT_TOKEN_RE = re.compile(r"\d{1,2}")
_WOOD_RGB = np.array([196.0, 140.0, 94.0], dtype=np.float32)
_GOLD_COIN_X0 = 0.713
_GOLD_COIN_DX = 0.0167
_GOLD_COIN_Y = 0.928

_STREAM_OCR_OBJC_SRC = (
    r"""
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <stdio.h>
#import <stdlib.h>

int main(int argc, const char * argv[]) {
    setvbuf(stdout, NULL, _IONBF, 0);
    VNRecognizeTextRequest *req = [[VNRecognizeTextRequest alloc] init];
    req.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
    req.usesLanguageCorrection = NO;
    req.recognitionLanguages = @[@"en-US"];
    req.minimumTextHeight = 0.02f;

    unsigned int len = 0;
    while (fread(&len, sizeof(unsigned int), 1, stdin) == 1) {
        if (len == 0 || len > 32 * 1024 * 1024) break;
        void *buf = malloc(len);
        if (!buf || fread(buf, 1, len, stdin) != len) {
            free(buf);
            break;
        }
        @autoreleasepool {
            NSData *data = [NSData dataWithBytesNoCopy:buf length:len freeWhenDone:YES];
            NSError *err = nil;
            VNImageRequestHandler *handler =
                [[VNImageRequestHandler alloc] initWithData:data options:@{}];
            BOOL ok = [handler performRequests:@[req] error:&err];
            if (!ok || err) {
                printf("0\n");
            } else {
                NSArray *res = req.results;
                printf("%lu\n", (unsigned long)res.count);
                for (VNRecognizedTextObservation *obs in res) {
                    NSArray<VNRecognizedText *> *cands = [obs topCandidates:1];
                    if (cands.count > 0) {
                        VNRecognizedText *top = cands[0];
                        CGRect bb = obs.boundingBox;
                        double y_top = 1.0 - (bb.origin.y + bb.size.height * 0.5);
                        double x_mid = bb.origin.x + bb.size.width * 0.5;
                        NSString *s1 =
                            [top.string stringByReplacingOccurrencesOfString:@"\n"
                                                                  withString:@" "];
                        NSString *clean =
                            [s1 stringByReplacingOccurrencesOfString:@"\t"
                                                          withString:@" "];
                        printf("%.4f\t%.4f\t%.4f\t%s\n",
                               y_top, x_mid, top.confidence, [clean UTF8String]);
                    } else {
                        printf("0.0000\t0.0000\t0.0000\t\n");
                    }
                }
            }
        }
    }
    return 0;
}
""".strip()
    + "\n"
)

_STREAM_OCR_LOCK = threading.Lock()
_STREAM_OCR_BIN: Path | None = None
_STREAM_OCR_PROC: subprocess.Popen[bytes] | None = None
_STREAM_OCR_FAILED: bool = False
_COMPOSITE_FONT: Any | None = None


def _close_stream_ocr_proc() -> None:
    global _STREAM_OCR_PROC
    proc = _STREAM_OCR_PROC
    _STREAM_OCR_PROC = None
    if proc is not None:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


atexit.register(_close_stream_ocr_proc)


def _ensure_stream_ocr_binary() -> Path | None:
    global _STREAM_OCR_BIN, _STREAM_OCR_FAILED
    if sys.platform != "darwin":
        return None
    if _STREAM_OCR_BIN is not None and _STREAM_OCR_BIN.is_file():
        return _STREAM_OCR_BIN
    if _STREAM_OCR_FAILED:
        return None
    digest = hashlib.sha256(_STREAM_OCR_OBJC_SRC.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path.home() / ".cache" / "nano-areal"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache_dir = Path(tempfile.gettempdir())
    target = cache_dir / f"skydive-vision-ocr-stream-{digest}"
    if target.is_file() and os.access(target, os.X_OK):
        _STREAM_OCR_BIN = target
        return target
    clang = shutil.which("clang")
    if not clang:
        _STREAM_OCR_FAILED = True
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
            sf.write(_STREAM_OCR_OBJC_SRC)
            tmp_src = Path(sf.name)
        tmp_bin = cache_dir / f"skydive-vision-ocr-stream-{digest}.{os.getpid()}.tmp"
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
            _STREAM_OCR_FAILED = True
            return None
        os.chmod(tmp_bin, 0o755)
        os.replace(tmp_bin, target)
        tmp_bin = None
        _STREAM_OCR_BIN = target
        return target
    except Exception:
        _STREAM_OCR_FAILED = True
        return None
    finally:
        for p in (tmp_src, tmp_bin):
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass


def _run_stream_vision_ocr(
    pil_img: Image.Image,
) -> list[tuple[float, float, float, str]] | None:
    global _STREAM_OCR_PROC
    if sys.platform != "darwin":
        return None
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=1)
    data = buf.getvalue()
    with _STREAM_OCR_LOCK:
        binary = _ensure_stream_ocr_binary()
        if binary is None:
            return None
        for _attempt in range(2):
            if _STREAM_OCR_PROC is None or _STREAM_OCR_PROC.poll() is not None:
                try:
                    _STREAM_OCR_PROC = subprocess.Popen(
                        [str(binary)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                    )
                except OSError:
                    _STREAM_OCR_PROC = None
                    return None
            proc = _STREAM_OCR_PROC
            if proc.stdin is None or proc.stdout is None:
                _close_stream_ocr_proc()
                continue
            try:
                proc.stdin.write(struct.pack("<I", len(data)))
                proc.stdin.write(data)
                proc.stdin.flush()
                count_line = proc.stdout.readline()
                if not count_line:
                    _close_stream_ocr_proc()
                    continue
                n = int(count_line.decode("utf-8", errors="replace").strip())
                items: list[tuple[float, float, float, str]] = []
                for _ in range(max(0, n)):
                    raw_line = proc.stdout.readline().decode("utf-8", errors="replace")
                    parts = raw_line.rstrip("\r\n").split("\t")
                    if len(parts) >= 4:
                        items.append(
                            (
                                float(parts[0]),
                                float(parts[1]),
                                float(parts[2]),
                                parts[3].strip(),
                            )
                        )
                return items
            except Exception:
                _close_stream_ocr_proc()
                continue
    return None


def _get_composite_font() -> Any:
    global _COMPOSITE_FONT
    if _COMPOSITE_FONT is not None:
        return _COMPOSITE_FONT
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
    ):
        if os.path.isfile(path):
            try:
                _COMPOSITE_FONT = ImageFont.truetype(path, 34)
                return _COMPOSITE_FONT
            except Exception:
                pass
    _COMPOSITE_FONT = ImageFont.load_default()
    return _COMPOSITE_FONT


@dataclass(frozen=True)
class SomSlot:
    tag: str
    category: str
    index: int
    cx: float
    cy: float
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "category": self.category,
            "index": self.index,
            "cx": round(float(self.cx), 4),
            "cy": round(float(self.cy), 4),
            "bbox": [
                round(float(self.x1), 4),
                round(float(self.y1), 4),
                round(float(self.x2), 4),
                round(float(self.y2), 4),
            ],
            "confidence": round(float(self.confidence), 4),
        }


@dataclass(frozen=True)
class SomDetectionResult:
    width: int
    height: int
    slots: tuple[SomSlot, ...]
    shop: tuple[SomSlot, ...]
    board: tuple[SomSlot, ...]
    hand: tuple[SomSlot, ...]
    discover: tuple[SomSlot, ...]
    hero_choices: tuple[SomSlot, ...]
    buttons: dict[str, SomSlot]
    latency_ms: float

    def by_tag(self, tag: str) -> SomSlot | None:
        key = str(tag or "").strip().upper()
        if key in self.buttons:
            return self.buttons[key]
        for s in self.slots:
            if s.tag.upper() == key:
                return s
        return None

    def summary_text(self) -> str:
        parts: list[str] = []
        if self.hero_choices:
            parts.append("Heroes:" + ",".join(s.tag for s in self.hero_choices))
        if self.discover:
            parts.append("Discover:" + ",".join(s.tag for s in self.discover))
        if self.shop:
            parts.append("Offers:" + ",".join(s.tag for s in self.shop))
        if self.board:
            parts.append("Slots:" + ",".join(s.tag for s in self.board))
        if self.hand:
            parts.append("Cards:" + ",".join(s.tag for s in self.hand))
        return (
            " | ".join(parts)
            if parts
            else "Controls:UPGRADE,ROLL,FREEZE,HERO_POWER,END_TURN"
        )

    def to_feature_vector(self) -> list[float]:
        vec: list[float] = [
            len(self.shop) / 7.0,
            len(self.board) / 7.0,
            len(self.hand) / 10.0,
            len(self.discover) / 4.0,
            len(self.hero_choices) / 4.0,
        ]
        for group, cap in ((self.shop, 7), (self.board, 7), (self.hand, 6)):
            for i in range(cap):
                if i < len(group):
                    s = group[i]
                    vec.extend([float(s.cx), float(s.cy)])
                else:
                    vec.extend([0.0, 0.0])
        return vec

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "shop": [s.to_dict() for s in self.shop],
            "board": [s.to_dict() for s in self.board],
            "hand": [s.to_dict() for s in self.hand],
            "discover": [s.to_dict() for s in self.discover],
            "hero_choices": [s.to_dict() for s in self.hero_choices],
            "buttons": {k: v.to_dict() for k, v in self.buttons.items()},
            "latency_ms": round(float(self.latency_ms), 3),
        }


@dataclass(frozen=True)
class VisualHudState:
    phase: str
    gold_cur: int | None = None
    gold_max: int | None = None
    hp_cur: int | None = None
    armor_cur: int | None = None
    tavern_tier: int | None = None
    upgrade_cost: int | None = None
    shop_count: int = 0
    board_count: int = 0
    hand_count: int = 0
    discover_count: int = 0
    hero_choice_count: int = 0
    timer_rope_active: bool = False
    placement: int | None = None
    mmr: int | None = None
    leaderboard_rank: int | None = None
    latency_ms: float = 0.0

    def effective_hp(self) -> int | None:
        if self.hp_cur is None:
            return None
        return max(0, int(self.hp_cur) + max(0, int(self.armor_cur or 0)))

    def to_feature_vector(self) -> list[float]:
        phase_one_hot = [1.0 if self.phase == ph else 0.0 for ph in VISUAL_PHASES]
        g_cur = float(self.gold_cur) / 10.0 if self.gold_cur is not None else 0.0
        g_max = float(self.gold_max) / 10.0 if self.gold_max is not None else 0.0
        hp = float(self.hp_cur) / 40.0 if self.hp_cur is not None else 0.0
        arm = float(self.armor_cur) / 25.0 if self.armor_cur is not None else 0.0
        tier = float(self.tavern_tier) / 6.0 if self.tavern_tier is not None else 0.0
        upg = float(self.upgrade_cost) / 12.0 if self.upgrade_cost is not None else 0.0
        rope = 1.0 if self.timer_rope_active else 0.0
        rank_val = (
            self.placement if self.placement is not None else self.leaderboard_rank
        )
        place = (9.0 - float(rank_val)) / 8.0 if rank_val is not None else 0.0
        mmr = float(self.mmr) / 10000.0 if self.mmr is not None else 0.0
        counts = [
            float(self.shop_count) / 7.0,
            float(self.board_count) / 7.0,
            float(self.hand_count) / 10.0,
            float(self.discover_count) / 4.0,
        ]
        return (
            phase_one_hot
            + [g_cur, g_max, hp, arm, tier, upg, rope, place, mmr]
            + counts
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "gold_cur": self.gold_cur,
            "gold_max": self.gold_max,
            "hp_cur": self.hp_cur,
            "armor_cur": self.armor_cur,
            "tavern_tier": self.tavern_tier,
            "upgrade_cost": self.upgrade_cost,
            "shop_count": self.shop_count,
            "board_count": self.board_count,
            "hand_count": self.hand_count,
            "discover_count": self.discover_count,
            "hero_choice_count": self.hero_choice_count,
            "timer_rope_active": self.timer_rope_active,
            "placement": self.placement,
            "mmr": self.mmr,
            "leaderboard_rank": self.leaderboard_rank,
            "latency_ms": round(float(self.latency_ms), 3),
        }


@dataclass(frozen=True)
class VisualFrontendOutput:
    frame_rgb: np.ndarray
    annotated_rgb: np.ndarray
    annotated_jpeg: bytes
    som: SomDetectionResult
    hud: VisualHudState
    feature_vector: tuple[float, ...]

    @property
    def data_url(self) -> str:
        encoded = base64.b64encode(self.annotated_jpeg).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"


def decode_rgb_frame(
    image_or_bytes: Any,
    *,
    target_size: tuple[int, int] | None = None,
) -> np.ndarray:
    if isinstance(image_or_bytes, np.ndarray):
        arr = image_or_bytes
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if target_size is not None and (arr.shape[1], arr.shape[0]) != target_size:
            im = Image.fromarray(arr, mode="RGB").resize(
                target_size, Image.Resampling.BILINEAR
            )
            return np.asarray(im, dtype=np.uint8)
        return np.ascontiguousarray(arr)

    if isinstance(image_or_bytes, Image.Image):
        im = image_or_bytes.convert("RGB")
        if target_size is not None and im.size != target_size:
            im = im.resize(target_size, Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)

    if isinstance(image_or_bytes, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(image_or_bytes))) as img:
            im = img.convert("RGB")
            if target_size is not None and im.size != target_size:
                im = im.resize(target_size, Image.Resampling.BILINEAR)
            return np.asarray(im, dtype=np.uint8)

    raise TypeError(f"Unsupported image input type: {type(image_or_bytes).__name__}")


def _encode_jpeg(rgb: np.ndarray, *, quality: int = 82) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(
        buf, format="JPEG", quality=max(30, min(95, int(quality)))
    )
    return buf.getvalue()


def _roi_slice(
    arr: np.ndarray, x0: float, y0: float, x1: float, y1: float
) -> np.ndarray:
    h, w = arr.shape[:2]
    ix0 = max(0, min(w - 1, int(round(x0 * w))))
    ix1 = max(ix0 + 1, min(w, int(round(x1 * w))))
    iy0 = max(0, min(h - 1, int(round(y0 * h))))
    iy1 = max(iy0 + 1, min(h, int(round(y1 * h))))
    return arr[iy0:iy1, ix0:ix1]


def _is_wood_board_visible(arr_f: np.ndarray) -> bool:
    left_wood = _roi_slice(arr_f, 0.19, 0.44, 0.28, 0.52)
    right_wood = _roi_slice(arr_f, 0.72, 0.44, 0.80, 0.52)
    r_m = 0.5 * (float(left_wood[..., 0].mean()) + float(right_wood[..., 0].mean()))
    g_m = 0.5 * (float(left_wood[..., 1].mean()) + float(right_wood[..., 1].mean()))
    b_m = 0.5 * (float(left_wood[..., 2].mean()) + float(right_wood[..., 2].mean()))
    return r_m > 125.0 and g_m > 80.0 and (r_m - b_m) > 45.0 and r_m > g_m > b_m


def _is_hero_select_visual(arr_f: np.ndarray) -> bool:
    if _is_wood_board_visible(arr_f):
        return False
    banner = _roi_slice(arr_f, 0.34, 0.08, 0.66, 0.24)
    purple_frac = float(
        (
            (banner[..., 0] > 70.0)
            & (banner[..., 2] > 80.0)
            & (banner[..., 1] < banner[..., 2] * 0.85)
        ).mean()
    )
    gold_oval = float(_roi_slice(arr_f, 0.64, 0.905, 0.70, 0.95).mean())
    dark_bg = float(_roi_slice(arr_f, 0.18, 0.62, 0.40, 0.72).mean())
    return purple_frac > 0.22 and gold_oval < 55.0 and dark_bg < 75.0


def _is_discover_visual(arr_f: np.ndarray) -> bool:
    if _is_hero_select_visual(arr_f):
        return False
    center_cards = _roi_slice(arr_f, 0.22, 0.32, 0.78, 0.66)
    center_std = float(center_cards.std())
    if _is_wood_board_visible(arr_f):
        mid_row = _roi_slice(arr_f, 0.26, 0.445, 0.74, 0.485)
        r, g, b = mid_row[..., 0], mid_row[..., 1], mid_row[..., 2]
        wood_hue = (r > 108.0) & (r > g + 16.0) & (g > b + 16.0)
        wood_frac = float(wood_hue.mean())
        return wood_frac < 0.20 and center_std > 50.0
    gold_oval = float(_roi_slice(arr_f, 0.64, 0.905, 0.70, 0.95).mean())
    side = _roi_slice(arr_f, 0.075, 0.20, 0.145, 0.80)
    blue_bar = float(
        ((side[..., 2] > 115.0) & (side[..., 2] > side[..., 0] + 25.0)).mean()
    )
    return gold_oval >= 55.0 and blue_bar >= 0.06 and center_std > 35.0


def _is_combat_visual(arr_f: np.ndarray) -> bool:
    if not _is_wood_board_visible(arr_f):
        return False
    upg = _roi_slice(arr_f, 0.37, 0.13, 0.43, 0.23)
    upg_purple = float(
        (
            (upg[..., 0] > 75.0)
            & (upg[..., 2] > 75.0)
            & (upg[..., 1] < upg[..., 0] * 0.78)
        ).mean()
    )
    roll = _roi_slice(arr_f, 0.57, 0.14, 0.62, 0.23)
    roll_purple = float(
        (
            (roll[..., 0] > 75.0)
            & (roll[..., 2] > 75.0)
            & (roll[..., 1] < roll[..., 0] * 0.78)
        ).mean()
    )
    gold_oval = _roi_slice(arr_f, 0.64, 0.905, 0.70, 0.95)
    gold_mean = float(gold_oval.mean())
    return upg_purple < 0.08 and roll_purple < 0.08 and gold_mean < 85.0


def _is_bg_lobby_visual(arr_f: np.ndarray, raw_bytes: bytes | None = None) -> bool:
    if raw_bytes is not None:
        if detect_bg_lobby_play_button(raw_bytes) is not None:
            return True
    play_btn = _roi_slice(arr_f, 0.71, 0.73, 0.81, 0.86)
    blue_glow = float(
        (
            (play_btn[..., 2] > 140.0)
            & (play_btn[..., 2] > play_btn[..., 0] + 35.0)
            & (play_btn[..., 1] > 85.0)
        ).mean()
    )
    return blue_glow > 0.24 and not _is_wood_board_visible(arr_f)


def _is_game_over_visual(arr_f: np.ndarray) -> bool:
    if _is_wood_board_visible(arr_f) or _is_hero_select_visual(arr_f):
        return False
    outer = _roi_slice(arr_f, 0.06, 0.15, 0.20, 0.75)
    center = _roi_slice(arr_f, 0.35, 0.25, 0.65, 0.70)
    outer_sat = float((outer.max(axis=-1) - outer.min(axis=-1)).mean())
    center_sat = float((center.max(axis=-1) - center.min(axis=-1)).mean())
    outer_lum = float(outer.mean())
    return outer_lum < 95.0 and outer_sat < 26.0 and center_sat > outer_sat + 8.0


def classify_visual_phase(
    arr_f: np.ndarray,
    *,
    raw_bytes: bytes | None = None,
) -> str:
    if _is_bg_lobby_visual(arr_f, raw_bytes=raw_bytes):
        return "BG_LOBBY"
    if _is_hero_select_visual(arr_f):
        return "HERO_SELECT"
    if _is_wood_board_visible(arr_f):
        if _is_discover_visual(arr_f):
            return "DISCOVER"
        if _is_combat_visual(arr_f):
            return "COMBAT"
        return "RECRUIT"
    if _is_discover_visual(arr_f):
        return "DISCOVER"
    if _is_game_over_visual(arr_f):
        return "GAME_OVER"
    return "UNKNOWN"


def _row_foreground_profile(
    arr_f: np.ndarray,
    *,
    y0: float,
    y1: float,
    x0: float = 0.218,
    x1: float = 0.782,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    strip = _roi_slice(arr_f, x0, y0, x1, y1)
    r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
    is_wood_hue = (
        (r > 106.0)
        & (r < 244.0)
        & (g > 70.0)
        & (g < 200.0)
        & (b > 36.0)
        & (b < 150.0)
        & ((r - g) > 15.0)
        & ((r - g) < 82.0)
        & ((g - b) > 15.0)
        & ((g - b) < 76.0)
    )
    gx = np.abs(np.diff(strip, axis=1, prepend=strip[:, :1, :])).mean(axis=-1)
    gy = np.abs(np.diff(strip, axis=0, prepend=strip[:1, :, :])).mean(axis=-1)
    edge = gx + gy
    fg = ((~is_wood_hue) | (edge > 25.0)).astype(np.float32)

    sh = strip.shape[0]
    bot = strip[int(sh * 0.65) :, :, :]
    br, bg, bb = bot[..., 0], bot[..., 1], bot[..., 2]
    red_gem = (br > 135.0) & (br > bg + 40.0) & (br > bb + 40.0)
    gold_gem = (br > 165.0) & (bg > 120.0) & (bb < 85.0) & ((br - bb) > 70.0)
    dark_rim = (br < 55.0) & (bg < 55.0) & (bb < 65.0)
    anchor = (red_gem | gold_gem | dark_rim).astype(np.float32).mean(axis=0)
    return fg.mean(axis=0), anchor, x0, x1


def _centered_row_slots(
    profile: np.ndarray,
    anchor: np.ndarray,
    *,
    x0: float,
    x1: float,
    y_center: float,
    half_h: float,
    max_n: int,
    spacing_small: float,
    spacing_large: float,
    card_half_w: float,
    prefix: str,
    category: str,
    min_occ: float = 0.27,
) -> list[SomSlot]:
    n_cols = len(profile)
    if n_cols < 8:
        return []
    span = x1 - x0

    def _window_mean(arr: np.ndarray, cx: float, hw: float) -> float:
        i0 = max(0, int(((cx - hw) - x0) / span * n_cols))
        i1 = min(n_cols, int(((cx + hw) - x0) / span * n_cols))
        if i1 <= i0:
            return 0.0
        return float(arr[i0:i1].mean())

    def _centers_for(count: int) -> list[float]:
        if count <= 0:
            return []
        if count == 1:
            return [0.50]
        sp = spacing_small if count <= 6 else spacing_large
        start = 0.50 - 0.5 * (count - 1) * sp
        return [start + i * sp for i in range(count)]

    empty_score = float(np.maximum(0.0, 0.24 - profile).mean()) + 0.04
    best_n = 0
    best_score = empty_score
    best_centers: list[float] = []
    best_confs: list[float] = []

    xs = x0 + (np.arange(n_cols, dtype=np.float32) + 0.5) / float(n_cols) * span
    fg_bin = (profile >= min_occ).astype(np.float32)

    for cand_n in range(1, max_n + 1):
        centers = _centers_for(cand_n)
        occs = [_window_mean(profile, c, card_half_w * 0.82) for c in centers]
        if min(occs) < min_occ * 0.80 or (sum(occs) / cand_n) < min_occ:
            continue
        ancs = [_window_mean(anchor, c, card_half_w * 0.90) for c in centers]
        if max(ancs) < 0.025 and (sum(occs) / cand_n) < 0.55:
            continue

        mask = np.zeros(n_cols, dtype=np.float32)
        for c in centers:
            mask[(xs >= c - card_half_w) & (xs <= c + card_half_w)] = 1.0
        inside_hit = float((profile * mask).sum() / max(1.0, float(mask.sum())))
        outside_fp = float(
            (fg_bin * (1.0 - mask)).sum() / max(1.0, float((1.0 - mask).sum()))
        )
        iou = float((fg_bin * mask).sum()) / max(
            1.0, float(np.maximum(fg_bin, mask).sum())
        )
        anchor_bonus = min(0.12, 0.40 * (sum(ancs) / cand_n))
        valley_bonus = 0.0
        if cand_n >= 2:
            gaps = [
                _window_mean(profile, 0.5 * (centers[i] + centers[i + 1]), 0.008)
                for i in range(cand_n - 1)
            ]
            dip = max(0.0, (sum(occs) / cand_n) - (sum(gaps) / len(gaps)))
            valley_bonus = min(0.10, 0.25 * dip)

        score = (
            0.52 * iou
            + 0.40 * inside_hit
            + anchor_bonus
            + valley_bonus
            - 0.38 * outside_fp
        )
        if score > best_score:
            best_score = score
            best_n = cand_n
            best_centers = centers
            best_confs = occs

    if best_n == 0:
        return []

    slots: list[SomSlot] = []
    for idx, (cx, conf) in enumerate(zip(best_centers, best_confs)):
        i0 = max(0, int(((cx - card_half_w) - x0) / span * n_cols))
        i1 = min(n_cols, int(((cx + card_half_w) - x0) / span * n_cols))
        seg = profile[i0:i1]
        if len(seg) >= 3 and float(seg.sum()) > 1e-4:
            seg_xs = xs[i0:i1]
            refined_cx = float((seg * seg_xs).sum() / seg.sum())
            cx = float(0.65 * cx + 0.35 * refined_cx)
        slots.append(
            SomSlot(
                tag=f"{prefix}{idx}",
                category=category,
                index=idx,
                cx=clamp01(cx),
                cy=clamp01(y_center),
                x1=clamp01(cx - card_half_w),
                y1=clamp01(y_center - half_h),
                x2=clamp01(cx + card_half_w),
                y2=clamp01(y_center + half_h),
                confidence=min(1.0, max(0.0, conf)),
            )
        )
    return slots


def _detect_hand_slots(arr_f: np.ndarray) -> list[SomSlot]:
    x0, x1 = 0.295, 0.635
    y0, y1 = 0.890, 0.995
    strip = _roi_slice(arr_f, x0, y0, x1, y1)
    r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
    is_wood_border = (
        (r > 70.0) & (r < 175.0) & (r > g + 8.0) & (g > b + 4.0) & ((r - b) < 70.0)
    )
    is_dark_bg = (r < 75.0) & (g < 80.0) & (b < 95.0)
    green_glow = (g > 135.0) & (g > r + 35.0)
    gx = np.abs(np.diff(strip, axis=1, prepend=strip[:, :1, :])).mean(axis=-1)
    gy = np.abs(np.diff(strip, axis=0, prepend=strip[:1, :, :])).mean(axis=-1)
    textured = (gx + gy) > 20.0
    fg = (
        (~is_wood_border) & (~is_dark_bg) & (textured | (strip.max(axis=-1) > 130.0))
    ) | green_glow
    profile = fg.mean(axis=0)
    n_cols = len(profile)
    if n_cols < 8:
        return []
    active = np.where(profile > 0.24)[0]
    if len(active) < max(3, int(n_cols * 0.08)):
        return []

    span_px = int(active[-1] - active[0] + 1)
    span_norm = (span_px / float(n_cols)) * (x1 - x0)
    if span_norm < 0.050:
        return []

    if span_norm <= 0.115:
        est_n = 1
    elif span_norm <= 0.185:
        est_n = 2
    elif span_norm <= 0.255:
        est_n = 3
    elif span_norm <= 0.305:
        est_n = 4
    else:
        est_n = max(4, min(10, int(round(span_norm / 0.062))))
    left_norm = x0 + (float(active[0]) / float(n_cols)) * (x1 - x0)
    right_norm = x0 + (float(active[-1]) / float(n_cols)) * (x1 - x0)
    card_hw = min(0.042, max(0.022, (right_norm - left_norm) / max(2.0, est_n * 2.0)))

    slots: list[SomSlot] = []
    if est_n == 1:
        centers = [0.5 * (left_norm + right_norm)]
    else:
        inner_l = left_norm + card_hw * 0.85
        inner_r = right_norm - card_hw * 0.85
        if inner_r <= inner_l:
            inner_l, inner_r = left_norm, right_norm
        centers = [
            inner_l + (inner_r - inner_l) * (i / float(est_n - 1)) for i in range(est_n)
        ]

    for idx, cx in enumerate(centers):
        i0 = max(0, int(((cx - card_hw) - x0) / (x1 - x0) * n_cols))
        i1 = min(n_cols, int(((cx + card_hw) - x0) / (x1 - x0) * n_cols))
        conf = float(profile[i0:i1].mean()) if i1 > i0 else 0.5
        slots.append(
            SomSlot(
                tag=f"H{idx}",
                category="hand",
                index=idx,
                cx=clamp01(cx),
                cy=0.935,
                x1=clamp01(cx - card_hw),
                y1=0.880,
                x2=clamp01(cx + card_hw),
                y2=0.992,
                confidence=min(1.0, max(0.0, conf)),
            )
        )
    return slots


def _detect_hero_choice_slots(arr_f: np.ndarray) -> list[SomSlot]:
    four_xs = (0.205, 0.405, 0.605, 0.805)
    two_xs = (0.400, 0.600)

    def _portrait_energy(cx: float) -> float:
        p = _roi_slice(arr_f, cx - 0.055, 0.34, cx + 0.055, 0.54)
        return float(p.std())

    outer_e = 0.5 * (_portrait_energy(four_xs[0]) + _portrait_energy(four_xs[3]))
    inner_e = 0.5 * (_portrait_energy(four_xs[1]) + _portrait_energy(four_xs[2]))
    xs = four_xs if outer_e > max(22.0, inner_e * 0.45) else two_xs

    slots: list[SomSlot] = []
    for idx, cx in enumerate(xs):
        e = _portrait_energy(cx)
        slots.append(
            SomSlot(
                tag=f"C{idx}",
                category="hero",
                index=idx,
                cx=cx,
                cy=0.450,
                x1=clamp01(cx - 0.075),
                y1=0.295,
                x2=clamp01(cx + 0.075),
                y2=0.615,
                confidence=min(1.0, e / 60.0),
            )
        )
    return slots


def _detect_discover_slots(arr_f: np.ndarray) -> list[SomSlot]:
    three_xs = (0.290, 0.500, 0.710)
    slots: list[SomSlot] = []
    for idx, cx in enumerate(three_xs):
        patch = _roi_slice(arr_f, cx - 0.075, 0.34, cx + 0.075, 0.64)
        conf = min(1.0, float(patch.std()) / 55.0)
        if conf >= 0.30:
            slots.append(
                SomSlot(
                    tag=f"D{idx}",
                    category="discover",
                    index=idx,
                    cx=cx,
                    cy=0.500,
                    x1=clamp01(cx - 0.088),
                    y1=0.300,
                    x2=clamp01(cx + 0.088),
                    y2=0.680,
                    confidence=conf,
                )
            )
    return slots


def _build_fixed_buttons() -> dict[str, SomSlot]:
    out: dict[str, SomSlot] = {}
    for idx, (name, (cx, cy, x1, y1, x2, y2)) in enumerate(FIXED_BUTTON_BOXES.items()):
        out[name] = SomSlot(
            tag=name,
            category="button",
            index=idx,
            cx=cx,
            cy=cy,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            confidence=1.0,
        )
    return out


def detect_som_slots(
    image_rgb: np.ndarray | bytes,
    *,
    phase_hint: str | None = None,
) -> SomDetectionResult:
    t0 = time.perf_counter()
    raw_bytes = image_rgb if isinstance(image_rgb, (bytes, bytearray)) else None
    arr = decode_rgb_frame(image_rgb)
    h, w = arr.shape[:2]
    work = arr
    if w > 640 or h > 360:
        step_x = max(1, w // 480)
        step_y = max(1, h // 270)
        work = arr[::step_y, ::step_x]
    arr_f = work.astype(np.float32)

    phase = (
        phase_hint.strip().upper()
        if isinstance(phase_hint, str) and phase_hint.strip()
        else classify_visual_phase(
            arr_f, raw_bytes=bytes(raw_bytes) if raw_bytes else None
        )
    )

    shop: list[SomSlot] = []
    board: list[SomSlot] = []
    hand: list[SomSlot] = []
    discover: list[SomSlot] = []
    hero_choices: list[SomSlot] = []

    if phase == "HERO_SELECT":
        hero_choices = _detect_hero_choice_slots(arr_f)
    elif phase == "DISCOVER":
        discover = _detect_discover_slots(arr_f)
    elif phase in ("RECRUIT", "COMBAT") and _is_wood_board_visible(arr_f):
        if phase == "RECRUIT":
            shop_prof, shop_anc, sx0, sx1 = _row_foreground_profile(
                arr_f, y0=0.285, y1=0.435, x0=0.218, x1=0.782
            )
            shop = _centered_row_slots(
                shop_prof,
                shop_anc,
                x0=sx0,
                x1=sx1,
                y_center=0.362,
                half_h=0.078,
                max_n=7,
                spacing_small=0.0815,
                spacing_large=0.0735,
                card_half_w=0.035,
                prefix="S",
                category="shop",
                min_occ=0.28,
            )
            hand = _detect_hand_slots(arr_f)
        board_prof, board_anc, bx0, bx1 = _row_foreground_profile(
            arr_f, y0=0.485, y1=0.635, x0=0.218, x1=0.782
        )
        board = _centered_row_slots(
            board_prof,
            board_anc,
            x0=bx0,
            x1=bx1,
            y_center=0.555,
            half_h=0.078,
            max_n=7,
            spacing_small=0.0785,
            spacing_large=0.0725,
            card_half_w=0.035,
            prefix="B",
            category="board",
            min_occ=0.27,
        )

    buttons = _build_fixed_buttons()
    all_slots = tuple(hero_choices + discover + shop + board + hand)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return SomDetectionResult(
        width=w,
        height=h,
        slots=all_slots,
        shop=tuple(shop),
        board=tuple(board),
        hand=tuple(hand),
        discover=tuple(discover),
        hero_choices=tuple(hero_choices),
        buttons=buttons,
        latency_ms=dt_ms,
    )


def _draw_som_badge(
    draw: ImageDraw.ImageDraw,
    font: Any,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    label = f"[{text}]"
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = max(12, bbox[2] - bbox[0])
    th = max(10, bbox[3] - bbox[1])
    pad_x, pad_y = 4, 2
    rx0 = max(2, x - tw // 2 - pad_x)
    ry0 = max(2, y - th // 2 - pad_y)
    rx1 = rx0 + tw + 2 * pad_x
    ry1 = ry0 + th + 2 * pad_y
    draw.rounded_rectangle(
        [rx0, ry0, rx1, ry1],
        radius=4,
        fill=(12, 14, 20),
        outline=color,
        width=2,
    )
    draw.text((rx0 + pad_x, ry0 + pad_y - 1), label, fill=color, font=font)


def render_som_overlay(
    image_rgb: np.ndarray | bytes,
    som: SomDetectionResult,
    *,
    target_size: tuple[int, int] = (VISUAL_FRONTEND_WIDTH, VISUAL_FRONTEND_HEIGHT),
    draw_buttons: bool = True,
) -> np.ndarray:
    arr = decode_rgb_frame(image_rgb, target_size=target_size)
    im = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    font = ImageFont.load_default()

    for slot in som.slots:
        color = SOM_COLORS.get(slot.category, (255, 255, 255))
        x1 = int(round(slot.x1 * w))
        y1 = int(round(slot.y1 * h))
        x2 = int(round(slot.x2 * w))
        y2 = int(round(slot.y2 * h))
        cx = int(round(slot.cx * w))
        badge_y = max(12, y1 + 10) if slot.category != "hand" else max(12, y1 - 6)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        _draw_som_badge(draw, font, slot.tag, cx, badge_y, color)

    if draw_buttons and not som.hero_choices:
        short_names = {
            "UPGRADE": "UPG",
            "ROLL": "ROLL",
            "FREEZE": "FRZ",
            "HERO_POWER": "HP",
            "END_TURN": "END",
        }
        btn_color = SOM_COLORS["button"]
        for key, short in short_names.items():
            btn = som.buttons.get(key)
            if btn is None:
                continue
            bx = int(round(btn.cx * w))
            by = int(round(btn.y1 * h)) + 8
            _draw_som_badge(draw, font, short, bx, by, btn_color)

    return np.asarray(im, dtype=np.uint8)


def resolve_som_action(
    action: VisualAction,
    som: SomDetectionResult,
    geometry: BoardGeometry | None = None,
) -> list[ExecutorCommand]:
    geom = geometry or BoardGeometry()
    op = action.op.upper()
    if op == "ROLL":
        op = "REFRESH"
    if op == "SWAP":
        op = "REORDER"
    label = action.label or action.canonical_str()

    if op in PRIMITIVE_VISUAL_OPS:
        return ground_primitive_action(action, geom)

    def _pt(slot: SomSlot) -> tuple[float, float]:
        p = normalized_to_pixel(slot.cx, slot.cy, geom)
        return (p.x, p.y)

    if op == "PICK_HERO" and action.args:
        idx = int(action.args[0])
        slot = som.by_tag(f"C{idx}")
        confirm = som.buttons.get("CONFIRM_HERO")
        if slot is not None and confirm is not None:
            sx, sy = _pt(slot)
            cx, cy = _pt(confirm)
            return [
                ExecutorCommand("click", sx, sy, description=label),
                ExecutorCommand("click", cx, cy, description="Confirm hero"),
            ]

    if op == "DISCOVER" and action.args:
        idx = int(action.args[0])
        slot = som.by_tag(f"D{idx}")
        if slot is not None:
            sx, sy = _pt(slot)
            return [ExecutorCommand("click", sx, sy, description=label)]

    if op == "BUY" and action.args:
        idx = int(action.args[0])
        slot = som.by_tag(f"S{idx}")
        if slot is not None:
            sx, sy = _pt(slot)
            dst = geom.hand_buy_drop_zone()
            return [ExecutorCommand("drag", sx, sy, dst.x, dst.y, 380, label)]

    if op == "PLAY" and action.args:
        h_idx = int(action.args[0])
        h_slot = som.by_tag(f"H{h_idx}")
        if h_slot is not None:
            hx, hy = _pt(h_slot)
            if len(action.args) >= 2:
                b_slot = som.by_tag(f"B{int(action.args[1])}")
                if b_slot is not None:
                    bx, by = _pt(b_slot)
                    return [ExecutorCommand("drag", hx, hy, bx, by, 380, label)]
            dst = geom.board_drop_slot(1, len(som.board))
            return [ExecutorCommand("drag", hx, hy, dst.x, dst.y, 380, label)]

    if op == "SELL" and action.args:
        b_idx = int(action.args[0])
        b_slot = som.by_tag(f"B{b_idx}")
        if b_slot is not None:
            bx, by = _pt(b_slot)
            dst = geom.bob_sell_zone()
            return [ExecutorCommand("drag", bx, by, dst.x, dst.y, 380, label)]

    if op == "REORDER" and len(action.args) == 2:
        s1 = som.by_tag(f"B{int(action.args[0])}")
        s2 = som.by_tag(f"B{int(action.args[1])}")
        if s1 is not None and s2 is not None:
            x1, y1 = _pt(s1)
            x2, y2 = _pt(s2)
            return [ExecutorCommand("drag", x1, y1, x2, y2, 380, label)]

    btn_key = "ROLL" if op == "REFRESH" else op
    if btn_key in som.buttons:
        bx, by = _pt(som.buttons[btn_key])
        return [ExecutorCommand("click", bx, by, description=label)]

    return ground_vision_action(
        VisualAction(op=op, args=action.args, label=label, raw=action.raw),
        geom,
        shop_count=max(1, len(som.shop)) if som.shop else 5,
        hand_count=max(1, len(som.hand)) if som.hand else 4,
        board_count=max(1, len(som.board)) if som.board else 4,
        discover_count=max(1, len(som.discover)) if som.discover else 3,
        hero_count=max(2, len(som.hero_choices)) if som.hero_choices else 4,
    )


def _extract_gold_from_coins(arr_f: np.ndarray) -> tuple[int | None, int | None]:
    h, w = arr_f.shape[:2]
    cy = int(round(_GOLD_COIN_Y * h))
    if cy < 3 or cy >= h - 3:
        return None, None
    ry = max(2, int(round(0.007 * h)))
    rx = max(2, int(round(0.004 * w)))
    lit = 0
    total = 0
    blue_orbs = 0
    for i in range(10):
        cx = int(round((_GOLD_COIN_X0 + i * _GOLD_COIN_DX) * w))
        if cx < rx or cx + rx >= w:
            break
        patch = arr_f[cy - ry : cy + ry + 1, cx - rx : cx + rx + 1]
        r = float(patch[..., 0].mean())
        g = float(patch[..., 1].mean())
        b = float(patch[..., 2].mean())
        if r > 142.0 and g > 96.0 and (r - b) > 72.0:
            lit += 1
            total += 1
        elif b < 58.0 and (r - b) > 36.0 and r < 145.0:
            total += 1
        elif b > r + 8.0 and b > 70.0:
            blue_orbs += 1
    if blue_orbs > 0 and total == 0:
        return blue_orbs, blue_orbs
    if total == 0:
        oval = _roi_slice(arr_f, 0.645, 0.905, 0.705, 0.950)
        if float(oval.mean()) < 65.0:
            return None, None
        return 0, 0
    return lit, total


def _extract_tavern_tier_from_stars(arr_f: np.ndarray) -> int | None:
    patch = _roi_slice(arr_f, 0.438, 0.180, 0.468, 0.249)
    purple = (
        (patch[..., 0] > 65.0)
        & (patch[..., 2] > 55.0)
        & (patch[..., 1] < patch[..., 0] * 0.78)
    )
    if float(purple.mean()) < 0.10:
        return None
    yellow = (
        (patch[..., 0] > 150.0)
        & (patch[..., 1] > 110.0)
        & (patch[..., 2] < 105.0)
        & ((patch[..., 0] - patch[..., 2]) > 65.0)
    )
    h, w = yellow.shape
    vis = np.zeros((h, w), dtype=bool)
    comps = 0
    ys, xs = np.where(yellow)
    for y_i, x_i in zip(ys, xs):
        yi, xi = int(y_i), int(x_i)
        if vis[yi, xi]:
            continue
        stack = [(yi, xi)]
        vis[yi, xi] = True
        sz = 0
        while stack:
            cy, cx = stack.pop()
            sz += 1
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and yellow[ny, nx] and not vis[ny, nx]:
                    vis[ny, nx] = True
                    stack.append((ny, nx))
        if sz >= 1:
            comps += 1
    y_frac = float(yellow.mean())
    if 1 <= comps <= 6:
        if comps == 1 and y_frac > 0.045:
            return min(6, max(2, int(round(y_frac / 0.018))))
        return comps
    if y_frac < 0.008:
        return 1
    return max(1, min(6, int(round(y_frac / 0.016))))


def _detect_timer_rope(arr_f: np.ndarray) -> bool:
    pill = _roi_slice(arr_f, 0.805, 0.432, 0.875, 0.484)
    red_text = float(
        ((pill[..., 0] > 170.0) & (pill[..., 1] < 95.0) & (pill[..., 2] < 95.0)).mean()
    )
    fuse = _roi_slice(arr_f, 0.24, 0.450, 0.78, 0.474)
    spark = float(
        (
            (fuse[..., 0] > 210.0) & (fuse[..., 1] > 155.0) & (fuse[..., 2] < 110.0)
        ).mean()
    )
    return red_text > 0.035 or spark > 0.045


def _has_armor_shield(arr_f: np.ndarray) -> bool:
    patch = _roi_slice(arr_f, 0.520, 0.742, 0.566, 0.798)
    silver = (
        (patch[..., 0] > 125.0)
        & (patch[..., 1] > 125.0)
        & (patch[..., 2] > 125.0)
        & ((patch.max(axis=-1) - patch.min(axis=-1)) < 32.0)
    )
    return float(silver.mean()) > 0.16


def _smooth_digit_patch(
    rgb: np.ndarray,
    box: tuple[float, float, float, float],
    kind: Literal["white", "hp", "upg"],
) -> Image.Image:
    patch = _roi_slice(rgb, *box)
    im_raw = Image.fromarray(patch, mode="RGB")
    scale = max(3, int(round(68.0 / max(1, im_raw.height))))
    up = im_raw.resize(
        (im_raw.width * scale, im_raw.height * scale), Image.Resampling.BICUBIC
    )
    arr = np.asarray(up, dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    white = np.clip((lum - 140.0) / 80.0, 0.0, 1.0) * np.clip(
        (0.48 - sat) / 0.25, 0.0, 1.0
    )
    if kind == "hp":
        red = (
            np.clip((r - 140.0) / 75.0, 0.0, 1.0)
            * np.clip((105.0 - g) / 60.0, 0.0, 1.0)
            * np.clip((105.0 - b) / 60.0, 0.0, 1.0)
        )
        score = np.maximum(white, red)
    elif kind == "upg":
        green = (
            np.clip((g - 150.0) / 75.0, 0.0, 1.0)
            * np.clip((g - r - 20.0) / 50.0, 0.0, 1.0)
            * np.clip((g - b - 35.0) / 60.0, 0.0, 1.0)
        )
        score = np.maximum(white, green)
    else:
        score = white
    gray = np.clip(255.0 * (1.0 - score), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(gray, mode="L").convert("RGB")


def build_hud_composite_strip(
    rgb: np.ndarray,
    *,
    include_armor: bool = True,
    include_upgrade: bool = True,
) -> tuple[Image.Image, list[str]]:
    specs: list[
        tuple[str, tuple[float, float, float, float], Literal["white", "hp", "upg"]]
    ] = [
        ("GOLD", (0.646, 0.908, 0.703, 0.949), "white"),
        ("HP", (0.524, 0.802, 0.562, 0.854), "hp"),
    ]
    if include_armor:
        specs.append(("ARM", (0.524, 0.742, 0.562, 0.796), "white"))
    if include_upgrade:
        specs.append(("UPG", (0.384, 0.114, 0.417, 0.160), "upg"))

    row_h = 80
    canvas = Image.new("RGB", (390, row_h * len(specs) + 16), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _get_composite_font()
    keys: list[str] = []
    for i, (tag, box, kind) in enumerate(specs):
        keys.append(tag)
        patch = _smooth_digit_patch(rgb, box, kind)
        scale = min(210.0 / max(1, patch.width), 62.0 / max(1, patch.height))
        pw = max(1, int(round(patch.width * scale)))
        ph = max(1, int(round(patch.height * scale)))
        patch = patch.resize((pw, ph), Image.Resampling.BICUBIC)
        y_off = 8 + i * row_h
        draw.text((12, y_off + 20), f"{tag}:", fill=(10, 10, 10), font=font)
        canvas.paste(patch, (148, y_off + (row_h - ph) // 2))
    return canvas, keys


def _clean_ocr_digits(text: str) -> str:
    return (
        text.replace("O", "0")
        .replace("o", "0")
        .replace("l", "1")
        .replace("I", "1")
        .replace("S", "5")
        .replace("B", "8")
    )


def _parse_int_candidate(text: str, *, lo: int, hi: int) -> int | None:
    cleaned = _clean_ocr_digits(text)
    m = _INT_TOKEN_RE.search(cleaned)
    if not m:
        return None
    val = int(m.group(0))
    return val if lo <= val <= hi else None


def _parse_gold_candidate(text: str) -> tuple[int | None, int | None]:
    cleaned = _clean_ocr_digits(text)
    m = _GOLD_SLASH_RE.search(cleaned)
    if m:
        c, mx = int(m.group(1)), int(m.group(2))
        if 0 <= c <= 30 and 1 <= mx <= 30 and c <= mx + 10:
            return c, mx
    digits = re.sub(r"\D+", "", cleaned)
    if len(digits) == 2:
        c, mx = int(digits[0]), int(digits[1])
        if 0 <= c <= mx and 1 <= mx <= 9:
            return c, mx
    if len(digits) == 4 and digits.endswith("10"):
        c = int(digits[:2])
        if 0 <= c <= 20:
            return c, 10
    if len(digits) == 3 and digits.endswith("10"):
        c = int(digits[0])
        if 0 <= c <= 10:
            return c, 10
    return None, None


def _ocr_int_from_results(
    results: list[tuple[str, float]] | None,
    *,
    lo: int,
    hi: int,
) -> int | None:
    if not results:
        return None
    for text, conf in sorted(results, key=lambda x: x[1], reverse=True):
        if conf < 0.25:
            continue
        val = _parse_int_candidate(text, lo=lo, hi=hi)
        if val is not None:
            return val
    return None


def _ocr_gold_from_results(
    results: list[tuple[str, float]] | None,
) -> tuple[int | None, int | None]:
    if not results:
        return None, None
    for text, conf in sorted(results, key=lambda x: x[1], reverse=True):
        if conf < 0.25:
            continue
        c, mx = _parse_gold_candidate(text)
        if c is not None and mx is not None:
            return c, mx
    return None, None


def extract_leaderboard_rank(image_rgb: np.ndarray | bytes) -> int | None:
    arr = decode_rgb_frame(image_rgb)
    arr_f = arr.astype(np.float32)
    h, w, _ = arr_f.shape
    if h < 120 or w < 200:
        return None
    strip = arr_f[:, int(0.088 * w) : int(0.145 * w), :]
    if strip.size == 0:
        return None
    r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
    blue_bezel = (b > 82.0) & (g > 52.0) & (r < 72.0) & ((b - r) > 36.0)
    red_bezel = (r > 115.0) & (g < 72.0) & (b < 72.0) & ((r - b) > 55.0)
    y_centers = [0.205 + i * 0.0875 for i in range(8)]
    scores: list[tuple[float, int, float, float]] = []
    red_slots = 0
    for idx, yc in enumerate(y_centers, start=1):
        y0 = max(0, int((yc - 0.030) * h))
        y1 = min(h, int((yc + 0.030) * h))
        if y1 - y0 < 6:
            return None
        tb = blue_bezel[y0:y1, :].copy()
        rb = red_bezel[y0:y1, :].copy()
        ph, pw = tb.shape
        tb[int(ph * 0.18) : int(ph * 0.82), int(pw * 0.22) : int(pw * 0.78)] = False
        rb[int(ph * 0.18) : int(ph * 0.82), int(pw * 0.22) : int(pw * 0.78)] = False
        t_v = float(tb.mean())
        r_v = float(rb.mean())
        if r_v >= 0.020:
            red_slots += 1
        scores.append((t_v - 0.65 * r_v, idx, t_v, r_v))
    if red_slots < 3:
        return None
    scores.sort(reverse=True)
    best_s, best_rank, best_t, _best_r = scores[0]
    sec_s = scores[1][0]
    if best_t >= 0.015 and best_s > 0.005 and (best_s - sec_s) >= 0.010:
        return best_rank
    return None


def extract_visual_hud(
    image_rgb: np.ndarray | bytes,
    *,
    som: SomDetectionResult | None = None,
    ocr_fn: Callable[[Any], list[tuple[str, float]] | None] | None = None,
    enable_ocr: bool = True,
) -> VisualHudState:
    t0 = time.perf_counter()
    raw_bytes = bytes(image_rgb) if isinstance(image_rgb, (bytes, bytearray)) else None
    arr = decode_rgb_frame(image_rgb)
    arr_f = arr.astype(np.float32)

    phase = classify_visual_phase(arr_f, raw_bytes=raw_bytes)
    det = som if som is not None else detect_som_slots(arr, phase_hint=phase)

    gold_cur: int | None = None
    gold_max: int | None = None
    hp_cur: int | None = None
    armor_cur: int | None = None
    tavern_tier: int | None = None
    upgrade_cost: int | None = None
    placement: int | None = None
    mmr: int | None = None
    leaderboard_rank: int | None = None
    timer_rope_active = False

    if phase in ("RECRUIT", "COMBAT", "DISCOVER", "GAME_OVER"):
        leaderboard_rank = extract_leaderboard_rank(arr)

    if phase in ("RECRUIT", "COMBAT", "DISCOVER"):
        gold_cur, gold_max = _extract_gold_from_coins(arr_f)
        tavern_tier = _extract_tavern_tier_from_stars(arr_f)
        timer_rope_active = _detect_timer_rope(arr_f)
        has_arm = _has_armor_shield(arr_f)
        if not has_arm:
            armor_cur = 0

        if enable_ocr and _is_wood_board_visible(arr_f):
            if ocr_fn is not None:
                if gold_cur is None or (gold_max is not None and gold_max >= 10):
                    g_img = _smooth_digit_patch(
                        arr, (0.646, 0.908, 0.703, 0.949), "white"
                    )
                    oc, om = _ocr_gold_from_results(ocr_fn(g_img))
                    if oc is not None and om is not None:
                        gold_cur, gold_max = oc, om
                hp_img = _smooth_digit_patch(arr, (0.524, 0.802, 0.562, 0.854), "hp")
                hp_cur = _ocr_int_from_results(ocr_fn(hp_img), lo=0, hi=99)
                if has_arm:
                    arm_img = _smooth_digit_patch(
                        arr, (0.524, 0.742, 0.562, 0.796), "white"
                    )
                    armor_cur = _ocr_int_from_results(ocr_fn(arm_img), lo=0, hi=99)
                if phase == "RECRUIT":
                    upg_img = _smooth_digit_patch(
                        arr, (0.384, 0.114, 0.417, 0.160), "upg"
                    )
                    upgrade_cost = _ocr_int_from_results(ocr_fn(upg_img), lo=0, hi=15)
            else:
                comp_img, keys = build_hud_composite_strip(
                    arr,
                    include_armor=has_arm,
                    include_upgrade=(phase == "RECRUIT"),
                )
                rows_res = _run_stream_vision_ocr(comp_img)
                if rows_res:
                    n_rows = len(keys)
                    by_key: dict[str, list[tuple[float, str]]] = {k: [] for k in keys}
                    for y_top, x_mid, conf, txt in rows_res:
                        if x_mid < 0.30 or conf < 0.20:
                            continue
                        row_idx = min(
                            n_rows - 1, max(0, int(math.floor(y_top * n_rows)))
                        )
                        by_key[keys[row_idx]].append((conf, txt))
                    for conf_txt in sorted(by_key.get("GOLD", []), reverse=True):
                        oc, om = _parse_gold_candidate(conf_txt[1])
                        if oc is not None and om is not None:
                            gold_cur, gold_max = oc, om
                            break
                    for conf_txt in sorted(by_key.get("HP", []), reverse=True):
                        val = _parse_int_candidate(conf_txt[1], lo=0, hi=99)
                        if val is not None:
                            hp_cur = val
                            break
                    if has_arm:
                        for conf_txt in sorted(by_key.get("ARM", []), reverse=True):
                            val = _parse_int_candidate(conf_txt[1], lo=0, hi=99)
                            if val is not None:
                                armor_cur = val
                                break
                    if phase == "RECRUIT":
                        for conf_txt in sorted(by_key.get("UPG", []), reverse=True):
                            val = _parse_int_candidate(conf_txt[1], lo=0, hi=15)
                            if val is not None:
                                upgrade_cost = val
                                break

    elif phase == "GAME_OVER" and enable_ocr:
        raw_center = Image.fromarray(
            _roi_slice(arr, 0.24, 0.14, 0.76, 0.68), mode="RGB"
        )
        center = raw_center.resize(
            (raw_center.width * 2, raw_center.height * 2),
            Image.Resampling.BICUBIC,
        )
        if ocr_fn is not None:
            res = ocr_fn(center)
            if res:
                placement = extract_placement_from_text(" ".join(t for t, _ in res))
        else:
            stream_res = _run_stream_vision_ocr(center)
            if stream_res:
                placement = extract_placement_from_text(
                    " ".join(t for _, _, _, t in stream_res)
                )
            if placement is None:
                res = _ocr_pil_image_macos_vision(center)
                if res:
                    placement = extract_placement_from_text(" ".join(t for t, _ in res))
        if placement is None and leaderboard_rank is not None:
            placement = leaderboard_rank
    elif phase == "GAME_OVER" and leaderboard_rank is not None:
        placement = leaderboard_rank

    elif phase == "BG_LOBBY" and enable_ocr:
        jpeg = raw_bytes if raw_bytes is not None else _encode_jpeg(arr)
        if ocr_fn is not None:
            mmr = extract_bg_lobby_rating(jpeg, screen="BG_LOBBY", ocr_fn=ocr_fn)
        else:

            def _stream_adapter(crop: Any) -> list[tuple[str, float]] | None:
                sr = _run_stream_vision_ocr(crop)
                if sr is None:
                    return _ocr_pil_image_macos_vision(crop)
                return [(t, c) for _, _, c, t in sr]

            mmr = extract_bg_lobby_rating(
                jpeg, screen="BG_LOBBY", ocr_fn=_stream_adapter
            )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return VisualHudState(
        phase=phase,
        gold_cur=gold_cur,
        gold_max=gold_max,
        hp_cur=hp_cur,
        armor_cur=armor_cur,
        tavern_tier=tavern_tier,
        upgrade_cost=upgrade_cost,
        shop_count=len(det.shop),
        board_count=len(det.board),
        hand_count=len(det.hand),
        discover_count=len(det.discover),
        hero_choice_count=len(det.hero_choices),
        timer_rope_active=timer_rope_active,
        placement=placement,
        mmr=mmr,
        leaderboard_rank=leaderboard_rank,
        latency_ms=dt_ms,
    )


def build_visual_feature_vector(
    som: SomDetectionResult,
    hud: VisualHudState,
) -> tuple[float, ...]:
    raw = hud.to_feature_vector() + som.to_feature_vector()
    if len(raw) < VISUAL_STATE_DIM:
        raw.extend([0.0] * (VISUAL_STATE_DIM - len(raw)))
    return tuple(round(float(v), 5) for v in raw[:VISUAL_STATE_DIM])


def build_dual_vision_prompt(
    frame_ref: str,
    *,
    som: SomDetectionResult | None = None,
    hud: VisualHudState | None = None,
    action_history: Sequence[str] = (),
    frame_changed: bool | None = None,
    history_window: int = 6,
    system_prompt: str = DUAL_VISION_SYSTEM_PROMPT,
    image_format: Literal["openai", "dataset"] = "openai",
) -> list[dict[str, Any]]:
    limit = max(0, int(history_window))
    recent = [str(a).strip() for a in action_history if str(a).strip()]
    recent = recent[-limit:] if limit > 0 else []
    lines = ["Recent actions: " + (" -> ".join(recent) if recent else "none")]
    if frame_changed is not None:
        lines.append(f"Previous frame changed: {'yes' if frame_changed else 'no'}")
    if hud is not None:
        hud_parts = [f"phase={hud.phase}"]
        if hud.gold_cur is not None or hud.gold_max is not None:
            g_c = "?" if hud.gold_cur is None else str(hud.gold_cur)
            g_m = "?" if hud.gold_max is None else str(hud.gold_max)
            hud_parts.append(f"coins={g_c}/{g_m}")
        if hud.hp_cur is not None:
            arm_s = f"+{hud.armor_cur}" if hud.armor_cur else ""
            hud_parts.append(f"health={hud.hp_cur}{arm_s}")
        if hud.tavern_tier is not None:
            hud_parts.append(f"level={hud.tavern_tier}")
        if hud.upgrade_cost is not None:
            hud_parts.append(f"level_cost={hud.upgrade_cost}")
        if hud.leaderboard_rank is not None:
            hud_parts.append(f"rank=#{hud.leaderboard_rank}")
        lines.append("Visual HUD: " + " | ".join(hud_parts))
        if hud.gold_cur == 0 and hud.phase == "RECRUIT":
            if hud.hand_count > 0:
                lines.append(
                    "Affordability: 0 coins left; BUY/REFRESH/UPGRADE will fail. "
                    "Play cards from hand ([H0]..) or END_TURN."
                )
            else:
                lines.append(
                    "Affordability: 0 coins left; BUY/REFRESH/UPGRADE will fail. "
                    "Use HERO_POWER, FREEZE, REORDER, or END_TURN."
                )
    if som is not None:
        lines.append(f"Detected marks: {som.summary_text()}")
    lines.append(
        "Inspect the SoM-annotated screenshot, explain your reasoning briefly in "
        "<think>...</think>, and output <action>OP</action>."
    )
    user_text = "\n".join(lines)
    if image_format == "dataset":
        img_block: dict[str, Any] = {"type": "image", "image": frame_ref}
    else:
        img_block = {"type": "image_url", "image_url": {"url": frame_ref}}
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [img_block, {"type": "text", "text": user_text}]},
    ]


class VisualFrontend:
    def __init__(
        self,
        *,
        width: int = VISUAL_FRONTEND_WIDTH,
        height: int = VISUAL_FRONTEND_HEIGHT,
        jpeg_quality: int = 82,
        ocr_fn: Callable[[Any], list[tuple[str, float]] | None] | None = None,
        enable_ocr: bool = True,
    ):
        self.width = max(160, int(width))
        self.height = max(90, int(height))
        self.jpeg_quality = max(30, min(95, int(jpeg_quality)))
        self.ocr_fn = ocr_fn
        self.enable_ocr = bool(enable_ocr)

    def process_frame(
        self,
        image_or_bytes: Any,
        *,
        enable_ocr: bool | None = None,
        render_overlay: bool = True,
        phase_hint: str | None = None,
    ) -> VisualFrontendOutput:
        frame_rgb = decode_rgb_frame(
            image_or_bytes, target_size=(self.width, self.height)
        )
        som = detect_som_slots(frame_rgb, phase_hint=phase_hint)
        use_ocr = self.enable_ocr if enable_ocr is None else bool(enable_ocr)
        hud = extract_visual_hud(
            frame_rgb,
            som=som,
            ocr_fn=self.ocr_fn,
            enable_ocr=use_ocr,
        )
        annotated_rgb = (
            render_som_overlay(frame_rgb, som, target_size=(self.width, self.height))
            if render_overlay
            else frame_rgb
        )
        annotated_jpeg = _encode_jpeg(annotated_rgb, quality=self.jpeg_quality)
        feat = build_visual_feature_vector(som, hud)
        return VisualFrontendOutput(
            frame_rgb=frame_rgb,
            annotated_rgb=annotated_rgb,
            annotated_jpeg=annotated_jpeg,
            som=som,
            hud=hud,
            feature_vector=feat,
        )


@dataclass
class _VisualStepRecord:
    response_id: str
    turn: int
    step_idx: int
    op: str
    valid: bool
    state_changed: bool
    hud: VisualHudState


class VisualRewardOracle:
    def __init__(
        self,
        *,
        gamma: float = 0.95,
        process_reward_weight: float = 0.35,
        ocr_fn: Callable[[Any], list[tuple[str, float]] | None] | None = None,
        enable_ocr: bool = True,
    ):
        self.gamma = float(gamma)
        self.process_reward_weight = float(process_reward_weight)
        self.ocr_fn = ocr_fn
        self.enable_ocr = bool(enable_ocr)
        self._turn = 1
        self._prev_hud: VisualHudState | None = None
        self._records: list[_VisualStepRecord] = []
        self._placement: int | None = None
        self._mmr: int | None = None

    def reset(self) -> None:
        self._turn = 1
        self._prev_hud = None
        self._records.clear()
        self._placement = None
        self._mmr = None

    def _hud_for_obs(self, obs: VisualObservation) -> VisualHudState:
        if isinstance(obs.privileged_context, VisualHudState):
            return obs.privileged_context
        if isinstance(obs.privileged_context, dict):
            vh = obs.privileged_context.get("visual_hud")
            if isinstance(vh, VisualHudState):
                return vh
        return extract_visual_hud(
            obs.frame_jpeg,
            ocr_fn=self.ocr_fn,
            enable_ocr=self.enable_ocr,
        )

    def _advance_turn_if_needed(self, hud: VisualHudState) -> None:
        prev = self._prev_hud
        if prev is None:
            return
        if prev.phase == "COMBAT" and hud.phase == "RECRUIT":
            self._turn += 1
        elif (
            prev.phase == "RECRUIT"
            and hud.phase == "RECRUIT"
            and prev.gold_max is not None
            and hud.gold_max is not None
            and hud.gold_max > prev.gold_max
        ):
            self._turn += 1

    def on_step(
        self,
        obs: VisualObservation,
        action: VisualAction,
        exec_result: ExecutionResult,
    ) -> StepFeedback:
        hud = self._hud_for_obs(obs)
        self._advance_turn_if_needed(hud)
        if hud.placement is not None:
            self._placement = hud.placement
        if hud.mmr is not None:
            self._mmr = hud.mmr

        state_changed = bool(obs.frame_changed)
        if self._prev_hud is not None and not state_changed:
            if (
                hud.gold_cur != self._prev_hud.gold_cur
                or hud.board_count != self._prev_hud.board_count
                or hud.hand_count != self._prev_hud.hand_count
                or hud.shop_count != self._prev_hud.shop_count
                or hud.tavern_tier != self._prev_hud.tavern_tier
                or hud.phase != self._prev_hud.phase
            ):
                state_changed = True

        self._prev_hud = hud
        done = hud.phase in ("GAME_OVER", "BG_LOBBY")
        info: dict[str, float] = {
            "shop_count": float(hud.shop_count),
            "board_count": float(hud.board_count),
            "hand_count": float(hud.hand_count),
        }
        if hud.gold_cur is not None:
            info["gold"] = float(hud.gold_cur)
        if hud.tavern_tier is not None:
            info["tavern_tier"] = float(hud.tavern_tier)
        eff_hp = hud.effective_hp()
        if eff_hp is not None:
            info["effective_hp"] = float(eff_hp)

        return StepFeedback(
            reward=0.0,
            done=done,
            state_changed=state_changed,
            action_valid=bool(exec_result.ok),
            turn=self._turn,
            info=info,
        )

    def compute_visual_rewards(
        self,
        huds: Sequence[VisualHudState],
        actions: Sequence[VisualAction],
        response_ids: Sequence[str],
        *,
        turns: Sequence[int] | None = None,
        state_changed: Sequence[bool] | None = None,
        action_valid: Sequence[bool] | None = None,
        placement: int | None = None,
    ) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        n = min(len(huds), len(actions), len(response_ids))
        if n == 0:
            return {}, {}

        resolved_turns = list(turns[:n]) if turns is not None else []
        if not resolved_turns:
            cur_t = 1
            for i in range(n):
                if i > 0:
                    prev, cur = huds[i - 1], huds[i]
                    if (prev.phase == "COMBAT" and cur.phase == "RECRUIT") or (
                        prev.gold_max is not None
                        and cur.gold_max is not None
                        and cur.gold_max > prev.gold_max
                    ):
                        cur_t += 1
                resolved_turns.append(cur_t)

        resolved_place = placement
        if resolved_place is None:
            for h in reversed(huds[:n]):
                if h.placement is not None:
                    resolved_place = h.placement
                    break

        terminal = placement_reward(resolved_place)
        turn_groups: dict[int, list[int]] = {}
        for i, t in enumerate(resolved_turns):
            turn_groups.setdefault(t, []).append(i)
        ordered_turns = sorted(turn_groups.keys())
        max_turn = ordered_turns[-1]

        turn_combat: dict[int, float] = {}
        for ti, t in enumerate(ordered_turns):
            idxs = turn_groups[t]
            hp_end = next(
                (
                    huds[i].effective_hp()
                    for i in reversed(idxs)
                    if huds[i].effective_hp() is not None
                ),
                None,
            )
            if ti + 1 < len(ordered_turns):
                next_idxs = turn_groups[ordered_turns[ti + 1]]
                hp_next = next(
                    (
                        huds[i].effective_hp()
                        for i in next_idxs
                        if huds[i].effective_hp() is not None
                    ),
                    None,
                )
                if hp_end is not None and hp_next is not None:
                    turn_combat[t] = combat_survival_shaping(
                        hp_next - hp_end, survived_turn=True
                    )
                else:
                    turn_combat[t] = 0.0
            else:
                turn_combat[t] = max(
                    COMBAT_DELTA_MIN,
                    min(
                        COMBAT_DELTA_MAX,
                        0.04
                        if (resolved_place is not None and resolved_place <= 4)
                        else 0.0,
                    ),
                )

        turn_tempo: dict[int, float] = {}
        awarded_tiers: set[int] = set()
        prev_board = 0
        prev_tier = 1
        for t in ordered_turns:
            idxs = turn_groups[t]
            tiers = [
                huds[i].tavern_tier for i in idxs if huds[i].tavern_tier is not None
            ]
            end_tier = max(tiers) if tiers else prev_tier
            tier_bonus = 0.0
            for tier in range(max(2, prev_tier + 1), min(6, end_tier) + 1):
                if tier not in awarded_tiers:
                    awarded_tiers.add(tier)
                    max_timely = TIMELY_UPGRADE_MAX_TURN.get(tier, 12)
                    tier_bonus += 0.12 if t <= max_timely else 0.05

            end_board = max(huds[i].board_count for i in idxs)
            board_gain = max(0, end_board - prev_board)
            board_bonus = min(0.08, 0.03 * float(board_gain))

            golds = [huds[i].gold_cur for i in idxs if huds[i].gold_cur is not None]
            max_golds = [huds[i].gold_max for i in idxs if huds[i].gold_max is not None]
            spend_bonus = 0.0
            if golds and max_golds and max(max_golds) >= 3:
                spent = max(0, max(golds) - golds[-1])
                spend_bonus = min(0.06, 0.06 * (spent / float(max(1, max(max_golds)))))

            turn_tempo[t] = max(
                0.0, min(TEMPO_BONUS_MAX, tier_bonus + board_bonus + spend_bonus)
            )
            prev_board = end_board
            prev_tier = max(prev_tier, end_tier)

        rewards: dict[str, float] = {}
        infos: dict[str, dict[str, float]] = {}
        for i in range(n):
            rid = response_ids[i]
            t = resolved_turns[i]
            op = actions[i].op.upper()
            hud = huds[i]
            valid = True if action_valid is None else bool(action_valid[i])
            changed = True if state_changed is None else bool(state_changed[i])

            term = terminal * (self.gamma ** max(0, max_turn - t))
            cd = turn_combat[t]
            tb = turn_tempo[t]

            bp = 0.0
            if not valid:
                bp -= 0.15
            if not changed and op not in ("END_TURN", "WAIT"):
                bp -= 0.08
            if op == "END_TURN" and t >= 2 and (hud.gold_cur or 0) >= 3:
                bp -= 0.12
            if op == "END_TURN" and hud.hand_count > 0 and hud.board_count < 7:
                bp -= 0.10
            if (
                len(turn_groups[t]) == 1
                and op in ("END_TURN", "WAIT")
                and t >= 2
                and (hud.gold_cur or 0) >= 3
            ):
                bp -= 0.10
            bp = max(BLUNDER_PENALTY_MIN, min(0.0, bp))

            proc = max(PROCESS_REWARD_MIN, min(PROCESS_REWARD_MAX, cd + tb + bp))
            total = max(
                TOTAL_REWARD_MIN,
                min(TOTAL_REWARD_MAX, term + self.process_reward_weight * proc),
            )
            rewards[rid] = round(float(total), 6)
            infos[rid] = {
                "terminal_reward": round(float(term), 6),
                "process_reward": round(float(proc), 6),
                "combat_delta": round(float(cd), 6),
                "tempo_bonus": round(float(tb), 6),
                "blunder_penalty": round(float(bp), 6),
            }
        return rewards, infos

    def on_episode_end(
        self,
        episode_id: str,
        trajectory: Sequence[TrajectoryStep],
    ) -> EpisodeOutcome:
        if not trajectory:
            return EpisodeOutcome(
                episode_id=episode_id,
                total_reward=0.0,
                metrics={"steps": 0, "pure_vision": True},
            )
        huds = [self._hud_for_obs(step.observation) for step in trajectory]
        actions = [step.action for step in trajectory]
        rids = [step.response_id for step in trajectory]
        turns = [step.turn for step in trajectory]
        changed = [step.feedback.state_changed for step in trajectory]
        valid = [
            bool(step.parsed.valid and step.feedback.action_valid)
            for step in trajectory
        ]

        step_rewards, step_info = self.compute_visual_rewards(
            huds,
            actions,
            rids,
            turns=turns,
            state_changed=changed,
            action_valid=valid,
            placement=self._placement,
        )
        total_reward = (
            placement_reward(self._placement)
            if self._placement is not None
            else (sum(step_rewards.values()) / max(1, len(step_rewards)))
        )
        outcome_tag = (
            f"top4:p{self._placement}"
            if self._placement is not None and self._placement <= 4
            else (
                f"bottom4:p{self._placement}" if self._placement is not None else None
            )
        )
        return EpisodeOutcome(
            episode_id=episode_id,
            total_reward=round(float(total_reward), 6),
            step_rewards=step_rewards,
            step_info=step_info,
            outcome_tag=outcome_tag,
            metrics={
                "placement": self._placement,
                "mmr": self._mmr,
                "steps": len(trajectory),
                "turns_played": max(turns) if turns else 0,
                "pure_vision": True,
            },
        )
