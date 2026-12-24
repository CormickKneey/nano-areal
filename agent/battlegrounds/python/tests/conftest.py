from __future__ import annotations

import json
import sys
import types

import httpx
import pytest


@pytest.fixture(autouse=True)
def _isolate_card_database_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("BG_CARDS_JSON", str(tmp_path / "__no_cards_cache__.json"))


def gs(body: str, src: str = "GameState.DebugPrintPower") -> str:
    return f"D 18:00:01.0000001 {src}() - {body}"


REALISTIC_POWER_LOG = (
    "\n".join(
        [
            gs("CREATE_GAME"),
            gs("    GameEntity EntityID=1"),
            gs("        tag=CARDTYPE value=GAME"),
            gs("        tag=TURN value=1"),
            gs("        tag=STEP value=MAIN_READY"),
            gs(
                "    Player EntityID=2 PlayerID=1 "
                "GameAccountId=[hi=144115193835963207 lo=99]"
            ),
            gs("        tag=CONTROLLER value=1"),
            gs("        tag=HERO_ENTITY value=64"),
            gs("        tag=RESOURCES value=3"),
            gs("        tag=RESOURCES_USED value=0"),
            gs("        tag=PLAYER_TECH_LEVEL value=1"),
            gs("    Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]"),
            gs("        tag=CONTROLLER value=2"),
            gs("        tag=BACON_DUMMY_PLAYER value=1"),
            gs("PlayerID=1, PlayerName=TestHero", "GameState.DebugPrintGame"),
            gs("PlayerID=2, PlayerName=Bartender Bob", "GameState.DebugPrintGame"),
            gs("CREATE_GAME", "PowerTaskList.DebugPrintPower"),
            gs("FULL_ENTITY - Creating ID=64 CardID=TB_BaconShop_HERO_22"),
            gs("    tag=CONTROLLER value=1"),
            gs("    tag=CARDTYPE value=HERO"),
            gs("    tag=HEALTH value=30"),
            gs("    tag=ARMOR value=10"),
            gs("    tag=ZONE value=PLAY"),
            gs("FULL_ENTITY - Creating ID=65 CardID=TB_BaconShop_HP_022"),
            gs("    tag=CONTROLLER value=1"),
            gs("    tag=CARDTYPE value=HERO_POWER"),
            gs("    tag=COST value=0"),
            gs("    tag=ZONE value=PLAY"),
            gs("FULL_ENTITY - Creating ID=66 CardID=TB_BaconShopTechUp02_Button"),
            gs("    tag=CONTROLLER value=2"),
            gs("    tag=CARDTYPE value=GAME_MODE_BUTTON"),
            gs("    tag=COST value=5"),
            gs("    tag=ZONE value=PLAY"),
            gs("FULL_ENTITY - Creating ID=71 CardID=CFM_315"),
            gs("    tag=CONTROLLER value=2"),
            gs("    tag=CARDTYPE value=MINION"),
            gs("    tag=ZONE value=PLAY"),
            gs("    tag=ZONE_POSITION value=1"),
            gs("    tag=ATK value=1"),
            gs("    tag=HEALTH value=1"),
            gs("    tag=COST value=3"),
            gs("    tag=CARDRACE value=20"),
            gs("    tag=TAUNT value=1"),
            gs("FULL_ENTITY - Creating ID=72 CardID=BGS_115"),
            gs("    tag=CONTROLLER value=2"),
            gs("    tag=CARDTYPE value=MINION"),
            gs("    tag=ZONE value=PLAY"),
            gs("    tag=ZONE_POSITION value=2"),
            gs("    tag=ATK value=2"),
            gs("    tag=HEALTH value=2"),
            gs("    tag=COST value=3"),
            gs("    tag=DIVINE_SHIELD value=1"),
            gs("    tag=FROZEN value=1"),
            gs("TAG_CHANGE Entity=GameEntity tag=STEP value=MAIN_ACTION"),
        ]
    )
    + "\n"
)

ALLEYCAT_PLAY = (
    "[entityName=Alleycat id=71 zone=PLAY zonePos=1 cardId=CFM_315 player=2]"
)
ALLEYCAT_HAND = (
    "[entityName=Alleycat id=71 zone=HAND zonePos=1 cardId=CFM_315 player=1]"
)
ALLEYCAT_UNKNOWN = (
    "[entityName=UNKNOWN ENTITY [cardType=INVALID] "
    "id=71 zone=HAND zonePos=1 cardId= player=1]"
)
SELLEMENTAL_PLAY = (
    "[entityName=Sellemental id=72 zone=PLAY zonePos=2 cardId=BGS_115 player=2]"
)
OPPONENT_HERO = (
    "[entityName=A. F. Kay id=90 zone=PLAY zonePos=0 "
    "cardId=TB_BaconShop_HERO_16 player=2]"
)
LOCAL_HERO = (
    "[entityName=The Lich King id=64 zone=PLAY zonePos=0 "
    "cardId=TB_BaconShop_HERO_22 player=1]"
)

REALISTIC_POWER_LOG_PHASE2 = (
    "\n".join(
        [
            gs(f"BLOCK_START BlockType=PLAY Entity={ALLEYCAT_PLAY}"),
            gs("    TAG_CHANGE Entity=TestHero tag=RESOURCES_USED value=3"),
            gs(f"    TAG_CHANGE Entity={ALLEYCAT_PLAY} tag=CONTROLLER value=1"),
            gs(f"    TAG_CHANGE Entity={ALLEYCAT_HAND} tag=ZONE value=HAND"),
            gs("BLOCK_END"),
            gs(f"SHOW_ENTITY - Updating Entity={ALLEYCAT_UNKNOWN} CardID=CFM_315"),
            gs("    tag=ZONE value=PLAY"),
            gs("    tag=ZONE_POSITION value=1"),
            gs("    tag=REBORN value=1"),
            gs(f"HIDE_ENTITY - Entity={SELLEMENTAL_PLAY} tag=ZONE value=SETASIDE"),
            gs("FULL_ENTITY - Creating ID=90 CardID=TB_BaconShop_HERO_16"),
            gs("    tag=CONTROLLER value=2"),
            gs("    tag=CARDTYPE value=HERO"),
            gs("    tag=HEALTH value=30"),
            gs("    tag=ZONE value=PLAY"),
            gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=1"),
            gs(f"TAG_CHANGE Entity={OPPONENT_HERO} tag=DAMAGE value=6"),
            gs(f"TAG_CHANGE Entity={LOCAL_HERO} tag=DAMAGE value=2"),
            gs("TAG_CHANGE Entity=TestHero tag=BACON_IN_COMBAT value=0"),
            gs("TAG_CHANGE Entity=TestHero tag=RESOURCES value=4"),
            gs("TAG_CHANGE Entity=TestHero tag=RESOURCES_USED value=0"),
            gs("TAG_CHANGE Entity=TestHero tag=PLAYER_TECH_LEVEL value=2"),
            gs("TAG_CHANGE Entity=TestHero tag=PLAYER_LEADERBOARD_PLACE value=2"),
            gs("TAG_CHANGE Entity=TestHero tag=PLAYSTATE value=LOST"),
        ]
    )
    + "\n"
)

FINISHED_TUTORIAL_GAME = (
    "\n".join(
        [
            gs("CREATE_GAME"),
            gs("    GameEntity EntityID=1"),
            gs("        tag=CARDTYPE value=GAME"),
            gs("    Player EntityID=2 PlayerID=1 GameAccountId=[hi=1 lo=1]"),
            gs("    Player EntityID=3 PlayerID=2 GameAccountId=[hi=0 lo=0]"),
            gs("PlayerID=1, PlayerName=OldTutorialPlayer", "GameState.DebugPrintGame"),
            gs("FULL_ENTITY - Creating ID=64 CardID=TUTR_HERO_Jaina"),
            gs("    tag=CONTROLLER value=1"),
            gs("    tag=CARDTYPE value=HERO"),
            gs("    tag=ZONE value=PLAY"),
            gs("TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE"),
        ]
    )
    + "\n"
)


CHOICES = "GameState.DebugPrintEntityChoices"


def discover_choice_lines():
    return [
        gs(
            "id=5 Player=TestHero TaskList=20 ChoiceType=GENERAL CountMin=1 CountMax=1",
            CHOICES,
        ),
        gs(
            "  Entities[0]=[entityName=Alleycat id=71 zone=SETASIDE "
            "zonePos=0 cardId=CFM_315 player=1]",
            CHOICES,
        ),
        gs(
            "  Entities[1]=[entityName=Sellemental id=72 zone=SETASIDE "
            "zonePos=0 cardId=BGS_115 player=1]",
            CHOICES,
        ),
    ]


class MockQuartz:
    kCGWindowListOptionAll = 0
    kCGWindowListOptionOnScreenOnly = 1
    kCGNullWindowID = 0
    kCGEventSourceStateCombinedSessionState = 0
    kCGAnyInputEventType = 0xFFFFFFFF
    kCGMouseButtonLeft = 0
    kCGHIDEventTap = 0
    kCGEventMouseMoved = 5
    kCGEventLeftMouseDown = 1
    kCGEventLeftMouseUp = 2
    kCGEventLeftMouseDragged = 6

    def __init__(self, windows=None, idle_s=12.5, all_windows=None):
        self.windows = list(windows or [])
        self.all_windows = all_windows
        self.idle_s = idle_s
        self.posted_events = []
        self.window_list_calls = []

    def CGWindowListCopyWindowInfo(self, options, window_id):  # noqa: N802
        assert options in (
            self.kCGWindowListOptionOnScreenOnly,
            self.kCGWindowListOptionAll,
        )
        assert window_id == self.kCGNullWindowID
        self.window_list_calls.append(options)
        if options == self.kCGWindowListOptionAll and self.all_windows is not None:
            return list(self.all_windows)
        return list(self.windows)

    def CGEventSourceSecondsSinceLastEventType(self, state_id, event_type):  # noqa: N802
        return self.idle_s

    def CGEventCreateMouseEvent(self, source, event_type, point, button):  # noqa: N802
        return (event_type, point)

    def CGEventPost(self, tap, event):  # noqa: N802
        self.posted_events.append(event)

    def events_of(self, event_type):
        return [pt for kind, pt in self.posted_events if kind == event_type]


def hs_window(x, y, width, height, *, owner="Hearthstone", layer=0, number=None):
    win = {
        "kCGWindowLayer": layer,
        "kCGWindowOwnerName": owner,
        "kCGWindowBounds": {"X": x, "Y": y, "Width": width, "Height": height},
    }
    if number is not None:
        win["kCGWindowNumber"] = number
    return win


class FakeAppKit:
    def __init__(self, frontmost=None):
        self.frontmost = frontmost
        outer = self

        class _App:
            def localizedName(self):  # noqa: N802
                return outer.frontmost

        class _Workspace:
            def frontmostApplication(self):  # noqa: N802
                return None if outer.frontmost is None else _App()

        class NSWorkspace:
            @staticmethod
            def sharedWorkspace():  # noqa: N802
                return _Workspace()

        self.NSWorkspace = NSWorkspace


class FakeAsyncProcess:
    def __init__(self, returncode=0):
        self.returncode = returncode

    async def wait(self):
        return self.returncode

    async def communicate(self):
        return (b"", b"")


class SubprocessRecorder:
    def __init__(self, returncodes=None, default=0, on_spawn=None):
        self.commands = []
        self.returncodes = dict(returncodes or {})
        self.default = default
        self.on_spawn = on_spawn

    async def __call__(self, *args, **_kwargs):
        cmd = tuple(str(a) for a in args)
        self.commands.append(cmd)
        if self.on_spawn is not None:
            rc = self.on_spawn(cmd)
            if rc is not None:
                return FakeAsyncProcess(rc)
        return FakeAsyncProcess(self.returncodes.get(cmd[0], self.default))


def image_bytes(rgb=(20, 120, 220), size=(64, 48), fmt="PNG"):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format=fmt)
    return buf.getvalue()


class JsonHTTPServer:
    def __init__(self, handler):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        outer = self
        self.requests = []
        self.handler = handler

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def _dispatch(self, method):
                import json

                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else None
                except ValueError:
                    body = raw
                request = {
                    "method": method,
                    "path": self.path.split("?", 1)[0],
                    "query": self.path.split("?", 1)[1] if "?" in self.path else "",
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
                outer.requests.append(request)
                status, payload = outer.handler(request)
                if isinstance(payload, bytes):
                    data = payload
                    ctype = "application/octet-stream"
                else:
                    data = b"" if payload is None else json.dumps(payload).encode()
                    ctype = "application/json"
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                self._dispatch("GET")

            def do_POST(self):  # noqa: N802
                self._dispatch("POST")

            def do_PATCH(self):  # noqa: N802
                self._dispatch("PATCH")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def paths(self):
        return [r["path"] for r in self.requests]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


def solid_jpeg(rgb, width=640, height=360):
    return image_bytes(rgb, (width, height), "JPEG")


def user_text_of(body):
    raw_content = body["messages"][-1]["content"]
    if isinstance(raw_content, list):
        return "\n".join(
            str(b.get("text", ""))
            for b in raw_content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(raw_content)


def image_urls_of(messages):
    return [
        block["image_url"]["url"]
        for msg in messages
        if isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "image_url"
    ]


def mock_decision_content(user_text):
    lines = user_text.splitlines()
    chosen_id = 0
    for marker in ("] PLAY ", "] BUY ", "] END_TURN"):
        hits = [ln for ln in lines if ln.startswith("[") and marker in ln]
        if hits:
            chosen_id = int(hits[0].split("]")[0][1:])
            break
    return (
        f"<think>Selecting action {chosen_id} for tempo.</think>\n"
        f"<action>{chosen_id}</action>"
    )


def chat_completion_payload(body, content, *, response_id=None):
    import time
    import uuid

    action = content.split("<action>", 1)[-1].split("</action>", 1)[0]
    token = action if action.isdigit() else "0"
    return {
        "id": response_id or f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.get("model", "default"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {
                            "token": token,
                            "logprob": -0.15,
                            "bytes": None,
                            "top_logprobs": [],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 64, "completion_tokens": 16, "total_tokens": 80},
    }


class MockOpenAI:
    def __init__(self, responder=None):
        self.responder = responder
        self.bodies = []
        self.headers = []
        self.http = JsonHTTPServer(self.handle)
        self.url = self.http.url + "/v1"

    def handle(self, request):
        if request["method"] != "POST" or request["path"] != "/v1/chat/completions":
            return 404, {"error": "not found"}
        body = request["body"]
        self.bodies.append(body)
        self.headers.append(request["headers"])
        if self.responder is not None:
            out = self.responder(body)
            if isinstance(out, tuple):
                return out
            content = out
        else:
            content = mock_decision_content(user_text_of(body))
        return 200, chat_completion_payload(body, content)

    def close(self):
        self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


class FakeArchon:
    def __init__(
        self,
        *,
        train_temperature=0.7,
        groups_per_step=1,
        api_key=None,
        responder=None,
        model_id="fake-bg-model",
        step_lag=0,
    ):
        import threading

        self.train_temperature = train_temperature
        self.groups_per_step = groups_per_step
        self.step_lag = step_lag
        self.api_key = api_key
        self.responder = responder
        self.model_id = model_id
        self.lock = threading.Lock()
        self.chat = []
        self.rejected = []
        self.auth_headers = []
        self.open = set()
        self.submissions = []
        self.discard_requests = []
        self.queued = []
        self.version = 0
        self.steps = 0
        self.last_step = None
        self.recorder = {
            "recorded": 0,
            "evicted": 0,
            "skipped_base": 0,
            "skipped_opt_out": 0,
            "skipped_temperature": 0,
        }
        self.submitted = {"groups": 0, "trajectories": 0, "missing": 0}
        self.http = JsonHTTPServer(self.handle)
        self.url = self.http.url

    def close(self):
        self.http.close()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def handle(self, request):
        path = request["path"]
        auth = request["headers"].get("authorization")
        with self.lock:
            self.auth_headers.append((path, auth))
        if (
            self.api_key is not None
            and path != "/health"
            and auth != f"Bearer {self.api_key}"
        ):
            return 401, {"error": {"message": "unauthorized"}}
        if request["method"] == "GET":
            if path == "/health":
                return 200, None
            if path == "/v1/models":
                return 200, {"object": "list", "data": [{"id": self.model_id}]}
            if path == "/v1/rl/status":
                return 200, self.status()
            return 404, {"error": "not found"}
        body = request["body"]
        if path == "/v1/chat/completions":
            return self.handle_chat(request["headers"], body)
        if path == "/v1/rl/groups":
            return self.handle_groups(body)
        if path == "/v1/rl/discard":
            return self.handle_discard(body)
        return 404, {"error": "not found"}

    def handle_chat(self, headers, body):
        adapter = headers.get("x-archon-adapter")
        record = headers.get("x-archon-record")
        error = None
        if adapter not in (None, "base", "policy"):
            error = f"x-archon-adapter: unknown value {adapter!r}"
        elif record not in (None, "0", "1", "false", "true"):
            error = f"x-archon-record: unknown value {record!r}"
        elif float(body.get("repetition_penalty", 1.0)) != 1.0:
            error = "repetition_penalty is not supported"
        elif float(body.get("presence_penalty", 0.0)) != 0.0:
            error = "presence_penalty is not supported"
        elif float(body.get("frequency_penalty", 0.0)) != 0.0:
            error = "frequency_penalty is not supported"
        if error is not None:
            with self.lock:
                self.rejected.append({"headers": headers, "body": body})
            return 400, {"error": {"message": error, "type": "invalid_request_error"}}
        if self.responder is not None:
            out = self.responder(body)
            if isinstance(out, tuple):
                return out
            content = out
        else:
            content = mock_decision_content(user_text_of(body))
        payload = chat_completion_payload(body, content)
        rid = payload["id"]
        temperature = float(body.get("temperature", 1.0))
        with self.lock:
            if adapter == "base":
                outcome = "skipped_base"
            elif record in ("0", "false"):
                outcome = "skipped_opt_out"
            elif abs(temperature - self.train_temperature) > 1e-6:
                outcome = "skipped_temperature"
            else:
                outcome = "recorded"
                self.open.add(rid)
            self.recorder[outcome] += 1
            self.chat.append(
                {"id": rid, "headers": headers, "body": body, "outcome": outcome}
            )
        return 200, payload

    def handle_groups(self, body):
        episodes = body.get("episodes") or []
        ids = [e["id"] for e in episodes]
        if len(set(ids)) != len(ids):
            return 400, {"error": "episode submitted twice"}
        with self.lock:
            self.submissions.append(body)
            group = []
            missing = []
            for e in episodes:
                if e["id"] in self.open:
                    self.open.discard(e["id"])
                    group.append(e)
                else:
                    missing.append(e["id"])
            self.submitted["trajectories"] += len(group)
            self.submitted["missing"] += len(missing)
            if group:
                self.submitted["groups"] += 1
                self.queued.append(group)
            if len(self.queued) >= self.groups_per_step + self.step_lag:
                self.take_step()
            return 200, {
                "trajectories": len(group),
                "missing": missing,
                "version": self.version,
            }

    def take_step(self):
        groups = self.queued[: self.groups_per_step]
        del self.queued[: self.groups_per_step]
        batch = [e for g in groups for e in g]
        rewards = [float(e["reward"]) for e in batch]
        mean = sum(rewards) / len(rewards)
        std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
        self.steps += 1
        self.version += 1
        self.last_step = {
            "step": self.steps,
            "version": self.version,
            "groups": len(groups),
            "discarded_groups": 0,
            "trajectories": len(batch),
            "reward_mean": mean,
            "reward_std": std,
            "truncated": 0,
            "completion_tokens_mean": 16.0,
            "wait_s": 0.25,
            "train_s": 1.0,
            "step_s": 1.25,
            "train": {
                "version": self.version,
                "loss": {"loss": -0.0123, "kl": 0.0042, "reward_mean": mean},
                "optim": {"grad_norm": 0.5, "clip_scale": 1.0, "step": self.steps},
            },
        }

    def handle_discard(self, body):
        ids = [str(i) for i in body.get("ids") or []]
        with self.lock:
            self.discard_requests.append(ids)
            n = 0
            for rid in ids:
                if rid in self.open:
                    self.open.discard(rid)
                    n += 1
        return 200, {"discarded": n}

    def status(self):
        with self.lock:
            return {
                "version": self.version,
                "steps": self.steps,
                "last_step": self.last_step,
                "queued": 0,
                "open_episodes": len(self.open),
                "recorder": dict(self.recorder),
                "submitted": dict(self.submitted),
            }

    def policy_requests(self):
        return [c for c in self.chat if c["headers"].get("x-archon-adapter") != "base"]

    def discarded_ids(self):
        return [rid for ids in self.discard_requests for rid in ids]


def assert_valid_duplex_block(duplex):
    assert isinstance(duplex["enabled"], bool)
    assert duplex["capture_hz"] > 0
    assert isinstance(duplex["vision_latency_ms"], int)
    assert duplex["vision_latency_ms"] >= 0
    assert duplex["frame_diff"] >= 0.0
    assert isinstance(duplex["interrupts"], int) and duplex["interrupts"] >= 0
    assert isinstance(duplex["multimodal_train"], bool)
    assert duplex["visual_mode"] in ("hybrid", "visual", "text")
    overlay = duplex.get("overlay")
    assert isinstance(overlay, dict)
    assert overlay["kind"] in ("click", "drag")
    for key in ("x1", "y1", "x2", "y2"):
        assert 0.0 <= float(overlay[key]) <= 1.0
    box = overlay["box"]
    assert isinstance(box, list) and len(box) == 4
    assert all(0.0 <= float(v) <= 1.0 for v in box)
    assert isinstance(overlay["label"], str)
    assert isinstance(overlay["interrupted"], bool)
    assert isinstance(overlay["timestamp"], str) and overlay["timestamp"]


class FakeVision:
    def __init__(self, items=()):
        self.items = list(items)
        self.calls = 0
        outer = self

        class _Text:
            def __init__(self, text, conf):
                self._text = text
                self._conf = conf

            def string(self):
                return self._text

            def confidence(self):
                return self._conf

        class _Observation:
            def __init__(self, text, conf):
                self._top = _Text(text, conf)

            def topCandidates_(self, _n):  # noqa: N802
                return [self._top]

        class _Request:
            def __init__(self):
                self._results = []

            def init(self):
                return self

            def setRecognitionLevel_(self, _level):  # noqa: N802
                return None

            def setUsesLanguageCorrection_(self, _flag):  # noqa: N802
                return None

            def setRecognitionLanguages_(self, _langs):  # noqa: N802
                return None

            def results(self):
                return self._results

        class _Handler:
            def initWithData_options_(self, _data, _options):  # noqa: N802
                return self

            def performRequests_error_(self, requests, _err):  # noqa: N802
                outer.calls += 1
                for req in requests:
                    req._results = [_Observation(t, c) for t, c in outer.items]
                return True, None

        class VNRecognizeTextRequest:
            @staticmethod
            def alloc():
                return _Request()

        class VNImageRequestHandler:
            @staticmethod
            def alloc():
                return _Handler()

        class NSData:
            @staticmethod
            def dataWithBytes_length_(data, _length):  # noqa: N802
                return data

        self.vision = types.SimpleNamespace(
            VNRecognizeTextRequest=VNRecognizeTextRequest,
            VNImageRequestHandler=VNImageRequestHandler,
            VNRequestTextRecognitionLevelAccurate=0,
        )
        self.foundation = types.SimpleNamespace(NSData=NSData)


@pytest.fixture
def vision_ocr(monkeypatch):
    fake = FakeVision()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "Vision", fake.vision)
    monkeypatch.setitem(sys.modules, "Foundation", fake.foundation)
    return fake


SUPABASE_URL = "https://example.supabase.co"


class SupabaseFake:
    def __init__(self, responder=None):
        self.requests = []
        self.responder = responder
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(self.handle))

    def handle(self, request):
        body = json.loads(request.content.decode()) if request.content else None
        self.requests.append(
            {
                "method": request.method,
                "table": request.url.path.rsplit("/", 1)[-1],
                "path": request.url.path,
                "query": request.url.query.decode() if request.url.query else "",
                "headers": request.headers,
                "body": body,
            }
        )
        if self.responder is not None:
            return self.responder(request)
        return httpx.Response(201)

    def bodies(self, table, method=None):
        return [
            r["body"]
            for r in self.requests
            if r["table"] == table and (method is None or r["method"] == method)
        ]

    def for_table(self, table):
        return [r for r in self.requests if r["table"] == table]


def make_client(tmp_path, fake, name="telemetry.sqlite3"):
    from skydive.telemetry import SupabaseTelemetryClient

    return SupabaseTelemetryClient(
        tmp_path / name,
        supabase_url=SUPABASE_URL + "/",
        service_role_key="test-key",
        http_client=fake.http,
    )
