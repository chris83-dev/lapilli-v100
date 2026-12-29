"""The HTTP server and its request handler: routes, authentication, CORS and streaming."""
from __future__ import annotations

import hmac
import json
import math
import os
import re
import socket
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from serve.api.logs import stream_logs
from serve.api.responses import error_body as responses_error_body
from serve import ROOT
from serve.api.documents import sources as document_sources
from serve.engine.settings import CHOICES
from serve.engine.errors import (ClientGone, EngineDied, EngineError, EngineStarting, EngineStuck, GpuBusy, ModelBusy,
                                 ModelUnavailable, QueueFull, QueueTimeout, ServerPaused, ServerStarting)
from serve.security import (frame_ancestors, host_allowed, host_names_for, key_matches, may_edit, origin_allowed, page_origin,
                            page_scripts, peer_of, remote_reason, url_host)
from serve.live import AnswerNowRefused
from serve.monitor import clear as clear_monitor, gather
from serve.prompt import ContextOverflow
from serve.router import POOL_PREFIX_CHARS, Router
from serve.startup import RETRY_AFTER_S
from serve.service_core import QUEUE_BEAT_S
from serve.service import Service
from serve.util.ui_state import UIState, stream_state
from contextlib import contextmanager
from pathlib import Path
from serve.api.lora import Adapters, LoraError, kept_mib
from serve.frontend import media_of
from serve.util import websocket
from serve.util.linger import linger
from serve.util.text import read_json
from serve.handler_body import BadBody, body_reading
from serve.handler_chat import ChatRoutes
from serve.handler_pages import CONTROL_BODY_MAX, page_routes
from serve.handler_raw import RawRoutes
from serve.api.openapi import docs_page, spec as openapi_spec
from serve.web_port import serves                          # (Lapilli) with --web-port: which port answers a route


# Routes that answer only a POST. A GET on one is a client that probed the address (a connectivity check from an
# editor or an HTTP tool) rather than a path that does not exist, so it is told the method, not "not found" (#1220).
POST_ONLY_PATHS = frozenset({
    "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses",
    "/tokenize", "/detokenize", "/api/v1/generate", "/api/extra/generate/stream", "/api/extra/tokencount",
    "/v1/audio/transcriptions", "/v1/audio/speech", "/v1/images/generations",
})
# OpenAI families this server has no route of at all: any path in one - the family or anything under it - is refused
# as not implemented (501), the same way, rather than as an unknown URL. A family it partly serves is not here
# (/v1/chat/completions, /v1/completions, /v1/responses, /v1/messages, /v1/models); their unserved subpaths, like
# stored chat completions, stay unknown URLs.
NOT_IMPLEMENTED_FAMILIES = (
    "/v1/assistants", "/v1/audio", "/v1/batches", "/v1/chatkit", "/v1/containers", "/v1/conversations",
    "/v1/embeddings", "/v1/evals", "/v1/files", "/v1/fine-tunes", "/v1/fine_tuning", "/v1/images",
    "/v1/moderations", "/v1/organization", "/v1/realtime", "/v1/skills", "/v1/threads", "/v1/uploads",
    "/v1/vector_stores", "/v1/videos", "/v1/webhooks",
)


_UNREAD_BACKOFF_S = 0.5                             # wait before re-peeking a socket that still holds unread bytes


def unimplemented_family(path: str) -> str | None:
    """The OpenAI family `path` belongs to that this server does not implement, or None.  Segment-wise: `/v1/files`
    answers for `/v1/files/file-1/content` and not for `/v1/filestore`."""
    return next((f for f in NOT_IMPLEMENTED_FAMILIES if path == f or path.startswith(f + "/")), None)
# The model's routes outside /v1/: like /v1/*, a foreign page's POST to one is refused when the server has no API key
MODEL_PATHS = frozenset({
    "/tokenize", "/detokenize", "/apply-template", "/api/v1/generate", "/api/extra/generate/stream",
    "/api/extra/tokencount",
})
# Routes that mutate server/model state: require JSON + same-origin (or trusted origin) before reading any body
OWN_PAGE_ROUTES = {
    "/api/monitor/clear": "the request monitor can be cleared",
    "/sleep": "the model can be put to sleep or woken",
    "/wake": "the model can be put to sleep or woken",
    "/pause": "the server can be paused and resumed",
    "/unload": "the model can be loaded or unloaded",
    "/load": "the model can be loaded or unloaded",
    "/v1/load": "the model can be loaded or unloaded",
    "/v1/unload": "the model can be loaded or unloaded",
    "/models/load": "the model can be loaded or unloaded",
    "/models/unload": "the model can be loaded or unloaded",
    "/api/pricing": "pricing can be changed",
    "/api/totals-reset": "totals can be reset",
    "/v1/vram": "the VRAM reserve can be changed",
    "/v1/trace": "a trace dump can be written",
    "/v1/cache/clear": "the conversation cache can be emptied",
    "/lora-adapters": "the adapters can be changed",            # (Lapilli) serve/api/lora.py
    "/v1/load_lora_adapter": "the adapters can be changed",
    "/v1/unload_lora_adapter": "the adapters can be changed",
    "/api/salty/propose": "a config change can be proposed",
    "/api/salty/save": "the config can be changed",
    "/api/config/read": "the config can be read",
    "/api/config/check": "a config can be checked",
    "/api/config/merge": "a config edit can be merged",
    "/api/config/save": "the config can be changed",
    # (Lapilli) the console's own pages: checked at the same early gate, before the body is read and under the
    # control body cap, as the late checks they replace. /api/voice/talk is not one of them: it is handled upstream
    # of the JSON body read, with its own origin check and its own body limit (serve/voice_http.py)
    "/api/models/install": "models can be downloaded",
    "/api/models/install/cancel": "models can be downloaded",
    "/api/models/install/clear": "models can be downloaded",
    "/api/models/remove": "models can be removed",
    "/api/update-check": "the look for new versions can be changed",
    "/api/voice": "the voice can be set",
    "/api/voice/sample": "the voice can be set",
    "/api/voice/install": "the voice can be set",
    "/api/voice/install/cancel": "the voice can be set",
    "/api/voice/remove": "the voice can be set",
    "/api/voice/people": "the voice can be set",
    "/api/voice/people/sound": "the voice can be set",
    "/api/voice/people/remove": "the voice can be set",
    "/api/images/install": "models can be installed",
    "/api/images/install/cancel": "models can be installed",
    "/api/images/jobs": "images can be made",
    "/api/engine-settings": "engine settings can be changed",
}
# The same gate, for families of routes under one prefix: whatever the subpath, it is checked before the body is
# read, so a subpath the page does not know is refused by the gate and not by the dispatch after the body read
OWN_PAGE_PREFIXES = {
    "/api/galerie/": "the gallery can be read or changed",
    "/api/conversations/": "conversations can be read or changed",
}


def own_page_what(path: str) -> str | None:
    """The own-page word for a route, or None: exact routes first, then prefix families. An image job's cancel
    is a subpath of /api/images/jobs/ with its own suffix, as the dispatch below it reads it."""
    if path in OWN_PAGE_ROUTES:
        return OWN_PAGE_ROUTES[path]
    for prefix, what in OWN_PAGE_PREFIXES.items():
        if path.startswith(prefix):
            return what
    if path.startswith("/api/images/jobs/") and path.endswith("/cancel"):
        return "images can be made"
    return None
_CORS_HEADER_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z, ]+")
TURN_POLL_S = 0.5                           # how soon a request waiting for its turn notices its client left
# The longest a connection may stay silent before its handler thread gives it up. Without one, a client whose
# connection died without a close (a laptop sleeping, a link dropping mid-body) left the thread blocked in
# rfile.read() for the life of the server: the request never reached the engine and the thread was lost. It is a
# per-read deadline, not a total one - a slow client that keeps sending bytes is never cut off. A header read that
# expires is ended by handle_one_request itself; a body that stops arriving is the 408 in _body. The request line and
# headers, which come before any authentication, also have a total deadline (handler_body.HTTP_HEAD_S).
HTTP_BODY_S = 60.0
# A refusal's drain holds the connection this long for a body that stops arriving, as _control_body does.
DRAIN_BODY_S = 2.0
VOICE_HELLO_S = 10.0                        # (Lapilli) how long a voice connection may wait before its first message
# Anthropic clients add /v1/messages to their base URL themselves, so a base URL that already ends in /v1 makes them
# post /v1/v1/messages. These two paths mean the same as the real ones; nothing else is aliased.
V1_V1_ALIASES = {"/v1/v1/messages": "/v1/messages", "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens"}


def request_path(target: str) -> str:
    """The route of a request target: no query, no trailing slash, and a doubled /v1 of the two Anthropic paths undone."""
    path = target.split("?")[0].rstrip("/")
    return V1_V1_ALIASES.get(path, path)


def starting_guard(method):
    """A route that needs a model the server has not registered yet answers 503 with Retry-After."""
    def guarded(self):
        try:
            return method(self)
        except ServerStarting as e:
            self._starting(e)
    return guarded


def api_origin_script(api_host: str | None, api_port: int) -> bytes:
    """The script that tells a page on the web listener where the client APIs are: the host the browser used for the
    page (a LAN address, a host name, localhost), or `api_host` when the API listens on an address of its own."""
    host = json.dumps(api_host).replace("<", "\\u003c")
    return (f'<script>window.BT_API_ORIGIN = location.protocol + "//" + ({host} || location.hostname) + ":{api_port}/";'
            f'</script>\n').encode()


def make_handler(target: Service | Router, surface=None, web_port=None, api_script=b""):
    """`surface` None: one socket, every route. "api" or "web": one of the two listeners of split ports; the API one
    takes `web_port` (the page's, whose origin it lets in), the web one `api_script` (api_origin_script)."""
    router = target if isinstance(target, Router) else Router([target])
    shared = router.shared                                  # the settings every model shares

    class Handler(ChatRoutes, RawRoutes, page_routes(router, shared), body_reading(shared), BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        timeout = HTTP_BODY_S                               # StreamRequestHandler.setup puts it on the connection:
        # every header, body read and write carries the deadline, so no half-open client holds a thread forever
        disable_nagle_algorithm = True                      # streamed events go at once: no waiting for a coalesced segment

        def setup(self):
            if self.request.family == getattr(socket, "AF_UNIX", None):        # (Lapilli) the plain end of an https connection
                self.disable_nagle_algorithm = False                           # (serve/tls.py): not a TCP socket
            super().setup()

        watch_done = None                                   # stops this request's disconnect watcher
        cancel = None                                       # set when the client left
        turn = None                                         # this request's router turn
        sse_open = False                                    # the stream's headers went out
        live = None                                         # this request's entry in router.live (answer now)
        asm = None                                          # (Lapilli) a /v1/responses request's events, numbered over its whole stream

        # a request's session identity, the headers a load balancer names its flows by (tinyllb's order), then the
        # request body's own field; the slot the engine runs a conversation in follows it.  The grok build CLI names
        # its conversations with x-grok-conv-id / x-grok-session-id on every request, to any base URL.  Deliberately
        # not here: x-client-request-id, which identifies one request and would give every turn a session of its own.
        SESSION_HEADERS = ("x-opencode-session-id", "x-opencode-session", "x-llm-flow-id", "x-claude-code-session-id",
                           "x-session-id", "x-session-affinity", "x-grok-conv-id", "x-grok-session-id")

        def _session_id(self, req) -> str | None:
            """The conversation this request belongs to, or None when it names no session (admission is prompt-only)."""
            extra = getattr(router.shared, "session_headers", ())
            headers = (*extra, *(h for h in self.SESSION_HEADERS if h not in extra)) if extra else self.SESSION_HEADERS
            for h in headers:
                v = (self.headers.get(h) or "").strip()
                if v:
                    return v
            v = req.get("session_id") if isinstance(req, dict) else None
            return v if isinstance(v, str) and v else None

        def _pin_session(self) -> bool:
            """Per-request opt-in (`x-session-conversations: 1`): keep this session pinned to a single slot."""
            return (self.headers.get("x-session-conversations") or "").strip() == "1"

        def log_message(self, fmt, *args):
            pass

        def end_headers(self):
            """A chat response names its request id."""
            if self.live is not None:
                self.send_header("X-Request-Id", self.live.id)
            super().end_headers()

        def _open_live(self, rid: str, req: dict) -> None:
            """Register this request under its response id (and the client's x-client-request-id) for answer now."""
            client = (self.headers.get("x-client-request-id") or "").strip()[:256] or None
            self.live = router.live.open(rid, self._session_id(req), client)

        def parse_request(self):
            """Without an API key, check the Host header (DNS-rebinding protection); a key makes the check moot."""
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if shared.api_key or host_allowed(host, shared.host_names, "*" in shared.allowed_hosts):
                return True
            print(f"[server] error: refused Host {host!r} from {self.client_address[0]} "
                  f"(--api-key KEY, or --allowed-host)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching the server under this "
                             f"name on purpose? Start the server with --allowed-host NAME, "
                             f"or with --api-key KEY, which turns this check off"}})
            return False

        def _foreign_page(self) -> bool:
            """Without an API key, refuse a /v1 or MODEL_PATHS POST from another site's page: its Origin must be
            allowed (no Origin is fine) and, with one, the body must be JSON."""
            origin = self.headers.get("Origin")
            if shared.api_key or not origin:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), shared.host_names,
                                  [*shared.trusted_origins, *shared.cors_origins]) and not self._split_page(origin):
                print(f"[server] error: refused a request from web page {origin!r} "
                      f"(--api-key KEY, --allowed-host, --cors-origin)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; start the server with --api-key KEY, "
                                 f"or add the page's host with --allowed-host (or its origin with --cors-origin)"}})
                return True
            if not self._is_json_content_type() and request_path(self.path) != "/v1/audio/transcriptions":     # a form, with a file
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def _image_access(self):
            """What this request may name as an image, from its own connection."""
            why = "remote-only" if shared.image_sources.remote_only else remote_reason(self.client_address, self.headers)
            return replace(shared.image_sources, local=not why, why=why, peer=peer_of(self.client_address))

        def _lora_route(self, path: str, req) -> None:
            """(Lapilli) The adapters' routes (serve/api/lora.py): llama.cpp's POST /lora-adapters, the scales for everyone
            (an adapter its list leaves out goes to 0; running requests keep theirs), and vLLM's POST /v1/load_lora_adapter
            and /v1/unload_lora_adapter, at the first gap (Service.lora_change). The model: `?model=` (or "model" in an
            object), else the one shown."""
            name = (parse_qs(urlsplit(self.path).query).get("model") or [None])[0]
            if name is None and isinstance(req, dict):
                name = req.get("model")
            if name is not None:
                router.await_model(name)
            svc = router.shown() if name is None else router.service_for(name)
            if svc is None:
                return self._json(404, {"error": {"message": "model not found"}})
            try:
                if path == "/lora-adapters":
                    if svc.lora is None:
                        raise LoraError("lora: this model has no adapters (--lora, or POST /v1/load_lora_adapter)")
                    svc.lora.set_scales(req)
                    return self._json(200, {"success": True})
                if not isinstance(req, dict):
                    raise LoraError("send a JSON object")
                lora_name = req.get("lora_name")
                replicas = router.replicas_for(svc)          # every engine of the model, at one gap
                if path == "/v1/load_lora_adapter":
                    if svc.lora is None:                     # a model started without --lora takes them too
                        path_of = getattr(svc.engine, "model_path", None)
                        adapters = Adapters([], folder=(Path(path_of).resolve().parent / "lora") if path_of else None)
                        for r in replicas:
                            r.lora = adapters
                    real = svc.lora.api_path(req.get("lora_path"))
                    if isinstance(lora_name, str) and router.service_for(lora_name) is not None:
                        raise LoraError(f"lora: the name {lora_name} is taken", 409)
                    kept = kept_mib(svc.engine)              # the VRAM the engines keep for adapters: checked now, and at the gap
                    svc.lora.room_check(lora_name, real, kept)
                    a, note = svc.lora_change(lambda engines: svc.lora.load(engines, lora_name, real, kept), replicas)
                    return self._json(200, {"status": "ok", "id": a.number, "name": a.name, "rank": a.rank,
                                            **({"note": note} if note else {}),
                                            "message": f"Success: LoRA adapter '{a.name}' added successfully."})
                if svc.lora is None:
                    raise LoraError(f"lora: no adapter named {lora_name!r}. Loaded: none", 404)
                svc.lora.to_unload(lora_name)                # a 404 or a 409 at once, before the wait for a gap
                a = svc.lora_change(lambda engines: svc.lora.unload(engines, lora_name), replicas)
                return self._json(200, {"status": "ok", "message": f"Success: LoRA adapter '{a.name}' removed successfully."})
            except LoraError as e:
                self._json(e.status, {"error": {"type": "invalid_request_error" if e.status == 400 else "conflict"
                                                if e.status == 409 else "not_found_error", "message": str(e)}})

        def _own_origin(self) -> bool:
            """No foreign Origin: none (not a web page), this server's address (http/https) or a trusted origin; proxy-added
            headers prove nothing."""
            origin = (self.headers.get("Origin") or "").strip().rstrip("/")
            if not origin:
                return True
            host = (self.headers.get("Host") or "").strip().lower()
            scheme, sep, rest = origin.lower().partition("://")
            same_host = bool(sep and host and scheme in ("http", "https") and rest == host)
            return same_host or any(origin.lower() == t.strip().rstrip("/").lower() for t in shared.trusted_origins)

        def _bytes(self, data: bytes, mime: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def _audio(self, path: str) -> None:
            """(Lapilli, v0.14) POST /v1/audio/transcriptions and /v1/audio/speech, with the Voice card's ear and voices."""
            v = getattr(router, "voice", None)
            served = path in ("/v1/audio/transcriptions", "/v1/audio/speech")
            if not served or v is None or not v.on:          # as a family this server does not serve (501), with what turns it on
                self._body()
                why = (f"{path} answers while the voice mode is on (the page: About > Voice, or --voice on)" if served and v is not None
                       else "/v1/audio is not implemented: the voice is not set up on this server (--voice-dir)" if served
                       else f"{path} is not implemented")
                return self._json(501, {"error": {"type": "unsupported", "param": None, "code": "unsupported_endpoint", "message": why}})
            from serve.voice_api import ffmpeg_of, read_form, speech, transcribe
            from serve.voice_companions import CompanionError
            from serve.voice_place import REASONS
            body, gone = self._body(), self._client_cancel()
            try:
                with v.at_work():
                    if path == "/v1/audio/transcriptions":
                        kind, out = transcribe(v, read_form(body, self.headers.get("Content-Type") or ""), ffmpeg_of(router), gone)
                        if kind == "text":
                            kind, out = "text/plain; charset=utf-8", out.encode()
                    else:
                        req = read_json(body or b"{}")
                        if not isinstance(req, dict):
                            raise ValueError("send a JSON object")
                        kind, out = speech(v, req, ffmpeg_of(router), gone)
            except (CompanionError, OSError) as e:
                v.log_failure(e)
                return self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except ValueError as e:
                code = getattr(e, "code", "") or None
                return self._json(503 if code in REASONS or code in ("listen", "voices") else 400, {"error": {
                    "type": "invalid_request_error", "param": code, "code": code, "message": str(e)}})
            if gone.is_set():
                raise ClientGone
            if kind == "json":
                return self._json(200, out)
            if isinstance(out, bytes):
                return self._bytes(out, kind)
            self.send_response(200)                          # raw samples, sent as they are made: the connection's end is theirs
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            try:
                with v.at_work():
                    for piece in out:
                        self.wfile.write(piece)
                        self.wfile.flush()
            except (CompanionError, ValueError) as e:        # what was said is said: the rest is missing, and the log says why
                v.log_failure(e)
            finally:
                out.close()                                  # a client that left: the voice stops too

        def _voice_session(self) -> None:
            """(Lapilli, v0.14) GET /api/voice/ws. A WebSocket crosses origins without asking, so another site's page is refused
            here; and a browser cannot put a header on it, so the first message carries the server's key when it has one."""
            v = getattr(router, "voice", None)
            if v is None:
                return self._json(404, {"error": {"message": "this server has no voice (--voice-dir)"}})
            why = websocket.refusal(self.headers)
            if why is not None:
                return self._json(426, {"error": {"message": why}}, {"Upgrade": "websocket"})
            if not self._own_origin():
                return self._json(403, {"error": {"message": "the voice answers only the server's own page"}})
            from serve.voice_session import SILENT_S, Session
            ws = websocket.upgrade(self, timeout=VOICE_HELLO_S)
            try:
                start = json.loads(ws.receive() or "null")
            except ValueError:
                start = None
            if not isinstance(start, dict) or start.get("type") != "start":
                return ws.close(1008, "the first message starts the conversation")
            if shared.api_key and not hmac.compare_digest(str(start.get("key") or "").encode(), shared.api_key.encode()):
                return ws.close(1008, "missing or wrong API key")
            self.connection.settimeout(SILENT_S)
            Session(v, ws).run(start)

        def _voice_talk(self, ident: str) -> None:
            """(Lapilli, v0.14) POST /api/voice/talk: the same conversation over plain requests (serve/voice_http.py), for a browser or a
            proxy that refuses the WebSocket; with its id, what the client says in it. The key came in the request's header."""
            v = getattr(router, "voice", None)
            if v is None:
                return self._json(404, {"error": {"message": "this server has no voice (--voice-dir)"}})
            if not self._own_origin():
                return self._json(403, {"error": {"message": "the voice answers only the server's own page"}})
            from serve.voice_http import TALK_MAX, Talk
            body = self._body(TALK_MAX)
            if ident:
                talk = v.talks.get(ident)
                if talk is None or talk.over:
                    return self._json(404, {"error": {"message": "this conversation is over"}})
                talk.take(body)
                self.send_response(204)
                self.end_headers()
                return
            start = json.loads(body or b"null")
            if not isinstance(start, dict) or start.get("type") != "start":
                raise ValueError("the first message starts the conversation")
            from serve.voice_session import SILENT_S, Session
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")      # proxies pass each piece at once
            self.send_header("Connection", "close")          # its end is the answer's
            self.end_headers()

            def write(data: bytes) -> None:
                self.wfile.write(data)
                self.wfile.flush()
            talk = Talk(write, SILENT_S)
            v.talks[talk.id] = talk
            try:
                talk.send_text(json.dumps({"type": "talk", "id": talk.id}))
                Session(v, talk).run(start)
            except ConnectionError:                          # they left at once
                pass
            finally:
                v.talks.pop(talk.id, None)
                talk.close()

        def _keep_alive(self) -> None:
            """(Lapilli) The sign of life of a stream whose answer has not begun, after its headers. /v1/responses gets an
            event: Codex counts events, not comments, and hangs up after 5 minutes without one."""
            self._sse()
            if self.asm is None:
                self.wfile.write(b": keep-alive\n\n")
            else:
                for e in self.asm.waiting():
                    self._response_event(e)
            self.wfile.flush()

        def _response_event(self, e: dict) -> None:
            self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n".encode())

        @contextmanager
        def _beating(self, stream, messages=()):
            """(Lapilli) The block says nothing while it waits: for the model's load, or, with pictures, for the single turn
            (nothing is encoded while a reply is written). A stream gets its headers and keep-alives meanwhile, as in
            _take_turn, from a thread: there is none for a loaded model and a request without pictures."""
            if not stream or (self.svc.loaded() and not self.svc.loading and not media_of(messages)):
                yield
                return
            over = threading.Event()

            def beat():
                while not over.wait(QUEUE_BEAT_S):
                    try:
                        self._keep_alive()
                    except OSError:
                        return                           # the client left: seen at the request's first write
            beats = threading.Thread(target=beat, daemon=True)
            beats.start()
            try:
                yield
            finally:                                     # the stream is this thread's again
                over.set()
                beats.join()

        def _take_turn(self, stream: bool = False, *, messages=None, prompt: str = "", forced: bool = False) -> None:
            """Wait for this request's model to be loaded and its turn to come, which may take a swap. A stream gets
            its headers and keep-alives while it waits; a client that leaves gives its place up (ClientGone)."""
            live = self.live
            prefix = ""
            if live is not None and not live.session and self.svc in router.pools:
                if messages is None:
                    prefix = "text\n" + prompt[:POOL_PREFIX_CHARS]
                else:
                    # Each message has its own boundary so adding turns preserves the earlier prefix.
                    chunks = ["chat\n"]
                    remaining = POOL_PREFIX_CHARS - len(chunks[0])
                    for message in messages:
                        chunk = json.dumps(message, sort_keys=True, ensure_ascii=False)[:remaining] + "\n"
                        chunks.append(chunk)
                        remaining -= len(chunk)
                        if remaining <= 0:
                            break
                    prefix = "".join(chunks)
            self.turn = router.join(self.svc, generation=live is not None, session=live.session if live else None,
                                    prefix=prefix, forced=forced)
            if not router.wait(self.turn, 0):
                cancel, beat = self._client_cancel(), time.monotonic()
                while not router.wait(self.turn, router.poll_s(self.turn, TURN_POLL_S)):
                    if cancel.is_set():
                        raise ClientGone
                    router.check_timeout(self.turn)
                    if stream and time.monotonic() - beat >= QUEUE_BEAT_S:
                        beat = time.monotonic()
                        try:
                            self._keep_alive()
                        except OSError:
                            raise ClientGone from None
            self.svc = self.turn.replica

        def _split_page(self, origin) -> bool:
            """On the API listener of split ports: `origin` is this server's own page, on the web port."""
            return surface == "api" and page_origin(origin, self.headers.get("Host"), shared.host_names, web_port)

        def _cors(self):
            """CORS headers: for a listed origin on /v1/* only; with split ports, for the server's own page on all that the
            API port answers ((Lapilli) its page reads /metrics, /props and /slots there too)."""
            origin = (self.headers.get("Origin") or "").rstrip("/")
            mine = self._split_page(origin)
            if not mine and not self.path.split("?")[0].startswith("/v1/"):
                return
            if "*" in shared.cors_origins and not mine:
                allow = "*"
            elif mine or origin and origin in shared.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # echo the requested headers: "*" does not cover Authorization
            asked = (self.headers.get("Access-Control-Request-Headers") or "").strip()
            if not asked or len(asked) > 4096 or not _CORS_HEADER_RE.fullmatch(asked):
                asked = "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta"
            self.send_header("Access-Control-Allow-Headers", asked)
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Access-Control-Expose-Headers", "X-Request-Id")    # readable by a page's script

        def do_OPTIONS(self):
            # preflights carry no credentials, so no API key check
            if not serves(request_path(self.path), surface):
                return self._json(404, {"error": {"message": "not found"}})
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _stream_error(self, obj) -> None:
            """An error after the stream's headers went out (a request that waited for a swap), in the API's own form."""
            path = request_path(self.path)
            err = obj.get("error") if isinstance(obj.get("error"), dict) else {"message": str(obj)}
            if path == "/v1/messages":
                data = b"event: error\ndata: " + json.dumps({"type": "error", "error": err}, ensure_ascii=False).encode() + b"\n\n"
            elif path == "/v1/responses":
                data = b"event: error\ndata: " + json.dumps({"type": "error", "code": err.get("code"), "message": err.get("message")},
                                                            ensure_ascii=False).encode() + b"\n\n"
            else:
                data = b"data: " + json.dumps({"error": err}, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n"
            self.wfile.write(data)
            if self.asm is not None:            # (Lapilli) /v1/responses: Codex passes an `error` event over and asks again
                self._response_event(self.asm.refused(err))
            self.wfile.flush()

        def _queue_refused(self, e) -> None:
            """A queue limit's answer, in the shape of the API called: 429 for a full queue, 503 for a wait that ran
            out; a stream that already sent its keep-alives gets it as its error event."""
            full = isinstance(e, QueueFull)
            if request_path(self.path) == "/v1/messages":
                body = {"type": "error", "error": {"type": "rate_limit_error" if full else "overloaded_error",
                                                   "message": str(e)}}
            else:
                body = responses_error_body(str(e), "rate_limit_error" if full else "server_error",
                                            code="rate_limit_exceeded" if full else "queue_timeout")
            self._json(429 if full else 503, body, {"Retry-After": str(RETRY_AFTER_S)})

        def _starting(self, e) -> None:
            self._drain_body()
            self._json(503, {"error": {"type": "server_error", "message": str(e)}}, {"Retry-After": str(RETRY_AFTER_S)})

        def _json(self, code, obj, headers=None):
            if getattr(self, "svc", None) is not None:
                self.svc.monitor.json(code, obj)
            if self.sse_open:
                return self._stream_error(obj)
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self._cors()
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _died(self, e) -> str:
            """An engine error's message; the restart hint applies while the server runs."""
            return str(e) if router.stopping else f"{e}; the next request restarts it"

        def _drain_body(self) -> None:
            """Read and drop a body this route will not read, up to the control-body cap: a connection closed
            with unread bytes in its receive buffer is reset on Windows, and the client can lose the answer
            owed to it; a body above the cap is left unread rather than held. A body already read is not read
            again, and a body that stops arriving, or drips, holds the refusal for the control-body deadline in all,
            not the socket's."""
            if getattr(self, "_body_read", False):
                return
            timeout = self.connection.gettimeout()
            self.connection.settimeout(DRAIN_BODY_S)
            self.rfile.raw.deadline = time.monotonic() + DRAIN_BODY_S
            try:
                self._body(limit=CONTROL_BODY_MAX)
            except (BadBody, OSError, ValueError):
                self.close_connection = True
            finally:
                self.rfile.raw.deadline = None
                self.connection.settimeout(timeout)

        def _authorized(self) -> bool:
            if not shared.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if key_matches(given, shared.api_key):
                return True
            self._drain_body()
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _html(self, body: bytes, *policy: str) -> None:
            """A page of this server, with the rest of its CSP. Another site's page may not frame it: its buttons control the model."""
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Security-Policy", "; ".join((frame_ancestors(shared.trusted_origins), *policy)))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @starting_guard
        def do_GET(self):
            path = request_path(self.path)
            if not serves(path, surface):
                self._drain_body()
                return self._json(404, {"error": {"message": "not found"}})
            if path.startswith("/fonts/"):
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".png": "image/png", ".webp": "image/webp"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/openapi.json":                          # the API's own document; inert without a client, like the page
                build = router.build()
                return self._json(200, openapi_spec(build["version"] if build else None))
            if path in ("/docs", "/redoc"):
                return self._html(docs_page(path).encode())
            if path in ("", "/dashboard", "/api-monitor"):  # one shell serves both views; it is inert without the data, so it needs no key
                # (Lapilli) "/" serves the Lapilli chat page; Basalt's console stays at /dashboard, beside its Requests view
                body = (ROOT / "serve" / "web" / ("lapilli.html" if path == "" else "index.html")).read_bytes()
                if api_script:                              # split ports: before any script, where the client APIs are
                    body = body.replace(b"<script", api_script + b"<script", 1)
                return self._html(body, *page_scripts(body))
            if path == "/api/monitor":
                if not self._authorized():
                    return
                q = parse_qs(urlsplit(self.path).query)
                rid = (q.get("id") or [None])[0]
                data = gather(router.services, rid)
                if rid is not None and data is None:
                    return self._json(404, {"error": {"message": "request not found"}})
                return self._json(200, data)
            if path == "/metrics":
                if self._authorized():
                    qs = parse_qs(urlsplit(self.path).query)
                    query = qs                                  # (Lapilli) ?experts=full, below
                    name = qs.get("model", [None])[0]
                    fmt = qs.get("format", [None])[0]
                    from serve.prometheus import (CONTENT_TYPE as PROM_CT, prom_entries, render_prometheus,
                                                  wants_prometheus)
                    if wants_prometheus(self.headers.get("Accept"), fmt):
                        if name is not None:
                            svcs = [router.service_for(name)]
                            if svcs[0] is None:
                                self._json(404, {"error": {"message": "model not found"}})
                                return
                        else:
                            svcs = list(router.services) if hasattr(router, "services") else [router.shown()]
                        body = render_prometheus(prom_entries(router, svcs)).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", PROM_CT)
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    shown = router.shown() if name is None else router.service_for(name)
                    if shown is None:
                        self._json(404, {"error": {"message": "model not found"}})
                    else:   # ?experts=full: the expert map's arrays too (the page's Experts tab)
                        self._json(200, router.metrics(shown, combined=name is None,
                                                       full_map=query.get("experts", [""])[0] == "full"))
            elif path in ("/api/docs/search", "/api/docs/read", "/api/salty/config"):
                if self._authorized():
                    self._salty(path)
            elif path == "/api/logs":
                if self._authorized():
                    self._logs()
            elif path == "/api/engine-settings":           # (Lapilli) the page's Engine settings
                if self._authorized():
                    self._json(200, router.shown().engine_settings())
            elif path == "/api/models":                      # (Lapilli) About > Models: the catalog, the folder, a download
                if self._authorized():
                    mf = getattr(router, "models_folder", None)
                    self._json(200, mf.state() if mf else {"configured": False})
            elif path == "/api/images":                      # (Lapilli, V100) the Images tab: what it can do, its jobs
                if self._authorized():
                    im = getattr(router, "images", None)
                    self._json(200, im.state() if im else {"configured": False})
            elif path.startswith("/api/images/jobs/") and path.endswith(("/video", "/poster")):
                # a video job's MP4, and its first frame as a JPEG (the gallery's thumbnail)
                if self._authorized():
                    im = getattr(router, "images", None)
                    jid, part = path[len("/api/images/jobs/"):].rsplit("/", 1)
                    job = im.get(jid) if im else None
                    data = getattr(job, part, None) if job is not None else None
                    if not data:
                        self._json(404, {"error": {"message": f"no {part} for this job"}})
                    else:
                        self.send_response(200)
                        self.send_header("Content-Type", "video/mp4" if part == "video" else "image/jpeg")
                        self._cors()
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(data)
            elif path.startswith("/api/images/jobs/"):       # one job; ?images=0 leaves its images out (polling)
                if self._authorized():
                    im = getattr(router, "images", None)
                    job = im.get(path[len("/api/images/jobs/"):]) if im else None
                    if job is None:
                        self._json(404, {"error": {"message": "no such image job"}})
                    else:
                        q = parse_qs(urlsplit(self.path).query)
                        self._json(200, job.view(with_images=q.get("images", ["1"])[0] != "0"))
            elif path == "/api/voice":                       # (Lapilli, v0.14) About > Voice: its settings, its files, what runs
                if self._authorized():
                    v = getattr(router, "voice", None)
                    self._json(200, v.state() if v else {"configured": False})
            elif path == "/api/voice/ws":                    # (Lapilli, v0.14) one voice conversation (serve/voice_session.py)
                self._voice_session()
            elif path == "/api/logs/stream":
                if self._authorized():
                    stream_logs(self, shared.logs)
            elif path == "/api/state/stream":
                if self._authorized():
                    stream_state(self, self.server.ui_state,
                                 may_edit(self.client_address, self.headers, shared.api_key, shared.host_names))
            elif path in ("/health", "/api/health"):
                if router.registering and not router.services:
                    return self._json(503, {"status": "starting", "service": "basalt", "api_key": bool(shared.api_key),
                                            "startup": router.registry.status()}, {"Retry-After": str(RETRY_AFTER_S)})
                shown = router.shown()
                load = shown.load_progress()
                body = {"status": "ok", "max_context": shown.engine.max_context, "model": shown.model,
                        "images": shown.vision is not None, "api_key": bool(shared.api_key), "always_thinks": shown.dialect.none_effort,
                        "loaded": shown.loaded(), "loading": shown.loading, "service": "basalt",
                        "percent": load.get("percent") if load else None, "swap": router.swap_status(),
                        **router.extra_fields()}
                if shown.loading and getattr(shared, "health_loading_503", False):
                    # --health-loading 503: a proxy in front takes any 200 as ready; this is the load, in the shape it reads
                    pct = body["percent"]
                    message = {"ngram": "loading the n-gram table", "wake": "waking the model"}.get(
                        (load or {}).get("kind"), "loading the model's weights")
                    return self._json(503, {**body, "status": "loading",
                                            "progress": pct / 100.0 if isinstance(pct, (int, float)) else None,
                                            "message": message},
                                      {"Retry-After": str(RETRY_AFTER_S)})
                self._json(200, body)
            elif path == "/status":
                if not self._authorized():                  # it shows the last answer's tail
                    return
                shown = router.shown()
                with shown.status_lock:
                    s = dict(shown.status)
                    live = list(shown.live_reqs.values())
                    if live:                          # batch mode: self.status is a start-time copy;
                        st = dict(live[-1][0])        # serve the newest request
                        st.setdefault("started", shown.status.get("started"))
                        s.update(st)
                    elif not s.get("busy"):           # no request running: a finished copy is stale
                        s.update(phase=None, generated=0)
                    # the rate belongs to the service, as in metrics(): any running request decoding,
                    # though the one shown may still be reading its prompt
                    decoding = any(st.get("first_token") is not None for st, _ in live) or \
                               (not live and s.get("first_token"))
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if decoding:
                        s["tokens_per_s"] = round(shown._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(shown._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path == "/api/extra/version":
                self._json(200, {"result": "KoboldCpp", "version": "1.122.1-basalt-raw"})
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    models = router.models()
                    # "data" is the OpenAI list shape; "models" is what newer Codex builds decode
                    self._json(200, {"object": "list", "data": models, "models": models})
            elif path.startswith("/v1/models/") or path.startswith("/models/"):
                if self._authorized():
                    self._one_model(path.split("/models/", 1)[1])
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/lora-adapters":                   # (Lapilli) llama.cpp's list of the model's adapters
                if self._authorized():
                    name = parse_qs(urlsplit(self.path).query).get("model", [None])[0]
                    if name is not None:
                        router.await_model(name)
                    svc = router.shown() if name is None else router.service_for(name)
                    if svc is None:
                        self._json(404, {"error": {"message": "model not found"}})
                    else:
                        self._json(200, svc.lora.view() if svc.lora is not None else [])
            elif path == "/slots":
                if self._authorized():
                    self._json(200, router.slot_rows(router.shown()))
            elif path == "/v1/status":
                if self._authorized():
                    status = router.shown().v1_status() if router.services else {"service": "basalt"}
                    startup = {"startup": router.registry.status()} if router.registry is not None else {}
                    build = router.build()
                    self._json(200, {**status, "engine": build["version"] if build else None, "models": router.models(), "swap": router.swap_status(), **startup,
                                     **router.extra_fields()})
            elif path in POST_ONLY_PATHS:
                self._json(405, {"error": {"type": "invalid_request_error",
                                           "message": f"{path} answers a POST, not a GET"}}, headers={"Allow": "POST"})
            else:
                family = unimplemented_family(path)           # a GET on an unserved family, like the POSTs beside it
                if family is None:
                    self._json(404, {"error": {"message": "not found"}})
                elif self._authorized():
                    self._unsupported(family)

        @starting_guard
        def do_POST(self):
            path = request_path(self.path)   # clients post /v1/messages?beta=true
            if not serves(path, surface):
                self._drain_body()
                return self._json(404, {"error": {"message": "not found"}})
            if not self._authorized():
                return
            if (path.startswith("/v1/") or path in MODEL_PATHS) and self._foreign_page():
                self._drain_body()
                return
            # own page and JSON only before reading any body: a form POST from any site must not control the server
            own_what = own_page_what(path)
            if own_what is not None and not self._own_page(own_what):
                return
            if path in ("/unload", "/load", "/api/monitor/clear") and not self._control_body():
                return
            if path == "/api/monitor/clear":
                return self._json(200, clear_monitor(router.services))
            if path == "/unload":                            # unload between requests
                try:
                    r = router.unload(router.shown())
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load ahead of a request
                self.svc = router.shown()
                try:
                    self._take_turn()
                    router.load(self.svc)
                    self._json(200, {"status": "loaded"})
                except (GpuBusy, EngineStuck, EngineDied) as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                except ServerPaused as e:
                    self._starting(e)
                except (QueueFull, QueueTimeout) as e:
                    self._queue_refused(e)
                except ClientGone:
                    pass
                finally:
                    self._end_request()
                return
            try:
                body_limit = CONTROL_BODY_MAX if own_what is not None else None
                if path.startswith("/v1/audio/"):
                    return self._audio(path)                 # (Lapilli, v0.14) the voice, by OpenAI's routes (serve/voice_api.py)
                if path == "/api/voice/talk" or path.startswith("/api/voice/talk/"):
                    return self._voice_talk(path[len("/api/voice/talk/"):])
                req = read_json(self._body(body_limit) or b"{}")
                if path in ("/lora-adapters", "/v1/load_lora_adapter", "/v1/unload_lora_adapter"):
                    return self._lora_route(path, req)               # (Lapilli) llama.cpp's body is a list
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if path in ("/api/salty/propose", "/api/salty/save"):
                    return self._salty_change(path, req)
                if path.startswith("/api/config/"):
                    return self._config_text(path.rpartition("/")[2], req)
                if path in ("/sleep", "/wake"):
                    if req and set(req) != {"model"}:
                        raise ValueError('send an empty JSON object, or {"model": NAME}')
                    if req:                                     # one model, as idle-sleep: its next request wakes it
                        router.await_model(req["model"])
                        target = router.service_for(req["model"])
                        if target is None:
                            self._json(404, {"error": {"message": "model not found"}})
                            return
                        result = router.sleep_model(target, wake=path == "/wake")
                    else:                                       # every loaded model, held until POST /wake
                        result = router.sleep_control(wake=path == "/wake")
                    code = (200 if result in ("asleep", "awake") else 409 if result == "busy"
                            else 501 if result == "unsupported" else 503)
                    body = {"status": str(result)}
                    if getattr(result, "reason", None):                 # a refusal: its numbers, then why
                        body = {**result.fields, "status": str(result), "reason": result.reason}
                    self._json(code, body)
                    return
                if path == "/pause":                             # refuse new requests at once; unload if asked
                    if req and set(req) != {"unload"}:
                        raise ValueError('send an empty JSON object, or {"unload": true|false}')
                    unload = req.get("unload", False)
                    if not isinstance(unload, bool):
                        raise ValueError("unload: true or false")
                    result = router.pause(unload)
                    self._json(200, {"status": "paused"} if result == "paused"
                                else {"status": "paused", "unload": result})
                    return
                if path.startswith("/v1/responses/"):        # nothing is stored
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload", "/models/load", "/models/unload"):
                    if req.get("model") is not None:
                        router.await_model(req["model"])
                    target = router.shown() if req.get("model") is None else router.service_for(req["model"])
                    if target is None:
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    self.svc = target
                    if path in ("/v1/unload", "/models/unload"):
                        result = router.unload(target)
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    elif target in router.pools or target.loading:                 # a load in progress: wait for it like any request
                        self._take_turn()
                        router.load(target)
                        result = "loaded"
                    else:
                        self._take_turn()                # another model's turn: this load waits for it
                        if not target.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with target.status_lock:
                                if target.status.get("busy") or target.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            target.ensure_loaded()
                            target.last_request_at = time.time()
                        finally:
                            target.fifo.release()
                        result = "loaded"
                    build = router.build()
                    self._json(200, {"status": result, **target.v1_status(), "engine": build["version"] if build else None})
                    return
                if path.startswith("/api/galerie/"):
                    # (Lapilli) the Images tab's gallery kept by the server, with the conversations' switch
                    # (serve/page_gallery.py); from this server's page only; a file comes back as itself
                    # (the early own-page gate, before the body is read)
                    pg = getattr(router, "page_gallery", None)
                    if pg is None:
                        self._json(404, {"error": {"message": "this server does not keep a gallery"}})
                        return
                    from serve.page_conversations import ConversationError
                    try:
                        if path == "/api/galerie/fichier":
                            data, mime = pg.fichier(req.get("id"), req.get("kind"))
                            self.send_response(200)
                            self.send_header("Content-Type", mime)
                            self._cors()
                            self.send_header("Content-Length", str(len(data)))
                            self.send_header("Cache-Control", "private, max-age=3600")
                            self.end_headers()
                            self.wfile.write(data)
                            return
                        calls = {"/api/galerie/list": pg.list,
                                 "/api/galerie/put": lambda: pg.put(req.get("item"), req.get("files")),
                                 "/api/galerie/delete": lambda: pg.delete(req.get("id")),
                                 "/api/galerie/restore": lambda: pg.restore(req.get("id"))}
                        if path not in calls:
                            self._json(404, {"error": {"message": "not found"}})
                            return
                        self._json(200, calls[path]())
                    except ConversationError as e:
                        self._json(e.status, {"error": {"message": str(e)}})
                    return
                if path.startswith("/api/conversations/"):
                    # (Lapilli) About > Page settings, "Keep conversations on the server": the page's conversations, kept by
                    # the server for every device that opens the page (serve/page_conversations.py); from this server's page only
                    # (the early own-page gate, before the body is read)
                    pc = getattr(router, "page_conversations", None)
                    if pc is None:
                        self._json(404, {"error": {"message": "this server does not keep conversations"}})
                        return
                    from serve.page_conversations import ConversationError
                    calls = {"/api/conversations/share": lambda: pc.share(req.get("on")),
                             "/api/conversations/list": pc.list,
                             "/api/conversations/get": lambda: pc.get(req.get("ids")),
                             "/api/conversations/put": lambda: pc.put(req.get("conversation"), req.get("merge", False)),
                             "/api/conversations/delete": lambda: pc.delete(req.get("id"))}
                    if path not in calls:
                        self._json(404, {"error": {"message": "not found"}})
                        return
                    try:
                        self._json(200, calls[path]())
                    except ConversationError as e:
                        self._json(e.status, {"error": {"message": str(e)}})
                    return
                if path in ("/api/models/install", "/api/models/install/cancel", "/api/models/install/clear", "/api/models/remove"):
                    # (Lapilli) About > Models' "Download": a model of the catalog (serve/models_catalog.py), never an
                    # address; the licenses accepted in the request; from this server's page only. "Remove": a catalog
                    # pack of the model folder that no config names (ModelsFolder.remove), from this server's page only
                    # (the early own-page gate, before the body is read)
                    mf = getattr(router, "models_folder", None)
                    if mf is None:
                        self._json(404, {"error": {"message": "this server has no model folder"}})
                        return
                    if path == "/api/models/install":
                        self._json(202, mf.install(str(req.get("model") or ""), req.get("accept")))
                    elif path == "/api/models/install/cancel":
                        self._json(200, mf.cancel() or {})
                    elif path == "/api/models/remove":
                        self._json(200, mf.remove(str(req.get("model") or "")))
                    else:
                        self._json(200, {"kept": mf.clear(str(req.get("model") or ""))})
                    return
                if path == "/api/update-check":         # (Lapilli, v0.14) the page's switch of the daily look for a newer version
                    # (the early own-page gate, before the body is read)
                    uc = getattr(router, "update_check", None)
                    if uc is None:
                        raise ValueError("this server does not look for new versions")
                    self._json(200, uc.choose(req.get("on")))
                    return
                if path in ("/api/voice", "/api/voice/sample", "/api/voice/install", "/api/voice/install/cancel",
                            "/api/voice/remove", "/api/voice/people", "/api/voice/people/sound", "/api/voice/people/remove"):
                    # (Lapilli, v0.14) About > Voice: the settings, a voice's sample (▶), its files downloaded from the catalog
                    # (serve/voice_catalog.py), never an address, or removed; the voices recorded here (serve/voice_people.py); from this
                    # server's page only (the early own-page gate, before the body is read)
                    v = getattr(router, "voice", None)
                    if v is None:
                        self._json(404, {"error": {"message": "this server has no voice (--voice-dir)"}})
                        return
                    from serve.voice_companions import CompanionError
                    try:
                        if path == "/api/voice/sample":
                            out = v.sample(str(req.get("voice") or ""), str(req.get("lang") or ""))
                        elif path.startswith("/api/voice/people"):
                            out = (v.record(req.get("name"), req.get("sound")) if path == "/api/voice/people"
                                   else v.forget(req.get("id")) if path == "/api/voice/people/remove" else v.recorded(req.get("id")))
                        else:
                            out = (v.change(req) if path == "/api/voice" else v.install(req.get("items"), req.get("accept"))
                                   if path == "/api/voice/install" else v.install_cancel() or {} if path == "/api/voice/install/cancel"
                                   else v.remove(str(req.get("item") or "")))
                    except (CompanionError, OSError) as e:   # a program that does not start, a disk that does not write
                        v.log_failure(e)
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                        return
                    if isinstance(out, bytes):
                        self._bytes(out, "audio/wav")
                    else:
                        self._json(202 if path == "/api/voice/install" else 200, out)
                    return
                if path in ("/api/images/install", "/api/images/install/cancel"):
                    # (Lapilli, V100) the Images tab's "Install": a model's files from the catalog (serve/images_catalog.py),
                    # never an address; the licenses accepted in the request; from this server's page only
                    # (the early own-page gate, before the body is read)
                    im = getattr(router, "images", None)
                    if im is None:
                        self._json(404, {"error": {"message": "images are not set up on this server (--images-server)"}})
                        return
                    if path == "/api/images/install":
                        self._json(202, im.install(str(req.get("model") or ""), req.get("accept")))
                    else:
                        self._json(200, im.install_cancel() or {})
                    return
                if path == "/api/images/jobs" or (path.startswith("/api/images/jobs/") and path.endswith("/cancel")):
                    # (Lapilli, V100) the Images tab: a job (it takes the cards from the chat), or its cancel
                    # (the early own-page gate, before the body is read)
                    im = getattr(router, "images", None)
                    if im is None:
                        self._json(404, {"error": {"message": "images are not set up on this server (--images-server)"}})
                        return
                    if path == "/api/images/jobs":
                        from serve.images import check
                        self._json(202, im.submit(check(req)).view(with_images=False))
                    else:
                        job = im.cancel(path[len("/api/images/jobs/"):-len("/cancel")])
                        if job is None:
                            self._json(404, {"error": {"message": "no such image job"}})
                        else:
                            self._json(200, job.view(with_images=False))
                    return
                if path == "/v1/images/generations":          # (Lapilli, V100) OpenAI's images API, for any client
                    im = getattr(router, "images", None)
                    if im is None:   # a family this server does not serve, as upstream answers them (501), with its flag
                        self._json(501, {"error": {"type": "unsupported", "param": None, "code": "unsupported_endpoint",
                                                   "message": "/v1/images is not implemented: images are not set up on "
                                                              "this server (--images-server)"}})
                        return
                    from serve.images import openai_params
                    job = im.submit(openai_params(req), source="openai")
                    cancel = self._client_cancel()
                    while not im.wait(job, 1.0):
                        if cancel.is_set():                  # the client left: its job goes too
                            im.cancel(job.id)
                            raise ClientGone
                    if job.refused is not None:              # a paused server, one that starts, a full queue: as a chat request
                        raise job.refused
                    made = {"created": int(job.finished or time.time()), "output_format": "png", "data": [{"b64_json": b} for b in job.images]}
                    self._json(*((200, made) if job.state == "completed" else
                                 (500, {"error": {"type": "server_error", "message": job.error or job.state}})))
                    return
                if path == "/api/pricing":
                    shown = router.shown()
                    updates: dict[str, float | None] = {}
                    for field in ("cost_input_per_million", "cost_output_per_million",
                                  "cost_cache_write_per_million", "cost_cache_hit_per_million"):
                        if field in req:
                            v = req[field]
                            if v is not None:
                                if isinstance(v, bool) or not isinstance(v, (int, float)):
                                    raise ValueError(f"{field}: a number or null")
                                if not math.isfinite(v):
                                    raise ValueError(f"{field}: a finite number or null")
                                if v < 0:
                                    raise ValueError(f"{field}: a non-negative number or null")
                            updates[field] = float(v) if v is not None else None
                    from serve.totals import totals_with_cost
                    with shown.status_lock:
                        for attr, val in updates.items():
                            setattr(shown, attr, val)
                        if shown.totals_path:
                            shown._save_totals()
                        totals = {"since": int(shown.totals_since), "requests": shown.requests_done, **shown.totals}
                        totals_with_cost(totals, shown.cost_input_per_million, shown.cost_output_per_million,
                                         shown.cost_cache_write_per_million, shown.cost_cache_hit_per_million)
                    self._json(200, {"status": "ok", "changed": list(updates), "totals": totals})
                    return
                if path == "/api/engine-settings":       # (Lapilli) a new context, image input or drafts, by a restart
                    # (the early own-page gate, before the body is read)
                    shown = router.shown()
                    # (v0.13) the answers' defaults: applied at once, no restart (200); with a context or image input too,
                    # those are queued as before (202)
                    out = shown.set_answer_defaults(req.get("defaults")) if req.get("defaults") is not None else {}
                    asked = {k: req.get(k) for k in ("context", "vision", "drafts", "lora", *CHOICES)}
                    if out and all(v is None for v in asked.values()):
                        self._json(200, out)
                        return
                    # (v0.16) the LoRA adapters: their names must be free in the whole server, and a refusal keeps its status
                    taken = {n for x in router.services if x is not shown for n in x.served_names()}
                    try:
                        queued = shown.request_engine_settings(**asked, taken=taken)
                    except LoraError as e:
                        self._json(e.status, {"error": {"type": "invalid_request_error" if e.status == 400 else "conflict"
                                                        if e.status == 409 else "not_found_error", "message": str(e)}})
                        return
                    self._json(202, {**out, **queued})
                    return
                if path == "/api/totals-reset":
                    shown = router.shown()
                    if not shown.totals_path:
                        self._json(400, {"error": {"message": "no totals file configured"}})
                        return
                    from serve.totals import totals_reset_file
                    with shown.status_lock:
                        prev = totals_reset_file(shown.totals_path)
                        shown.totals = {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0}
                        shown.requests_done = 0
                        shown.totals_since = time.time()
                        shown._save_totals()
                    self._json(200, {"status": "reset", "previous": str(prev) if prev else None})
                    return
                if path == "/v1/answer_now":
                    rid = req.get("request_id")
                    if rid is not None and not isinstance(rid, str):
                        raise ValueError("request_id: a string")
                    try:
                        self._json(200, router.live.answer_now(rid, None if rid else self._session_id(req)))
                    except AnswerNowRefused as e:
                        self._json(e.status, e.body())
                    return
                if path == "/v1/vram":                       # resize the VRAM reserve
                    r = req.get("reserve_mib")
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    try:
                        out = router.vram(r)
                        self._json(202 if out.get("status") == "pending" else 200, out)
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/trace":                      # a flight recorder dump (--trace-ring), also mid-decode
                    try:
                        self._json(200, router.trace())
                    except TimeoutError as e:
                        self._json(504, {"error": {"type": "server_error", "message": str(e)}})
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    except ValueError as e:
                        self._json(409, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path == "/v1/cache/clear":                # empty the conversation cache's RAM and disk tiers
                    try:
                        self._json(200, router.clear_cache())
                    except TimeoutError as e:
                        self._json(504, {"error": {"type": "server_error", "message": str(e)}})
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    except ValueError as e:
                        self._json(409, {"error": {"type": "server_error", "message": str(e)}})
                    return
                requested = req.get("model")
                # llama.cpp's tokenizer and template routes name no model: the shown one's tokenizer, as /props describes it
                raw_model_optional = requested is None and path in (
                    "/tokenize", "/detokenize", "/apply-template", "/v1/completions", "/api/v1/generate",
                    "/api/extra/generate/stream", "/api/extra/tokencount")
                router.await_model(requested)                # a model still being registered is waited for, bounded
                self.svc = router.shown() if raw_model_optional else router.service_for(requested)
                if self.svc is None and (not router.multi or router.lenient) and isinstance(requested, str) and requested.strip():
                    # One model loaded: the name cannot route anywhere else, so an unknown one is still served by it,
                    # as Strata and llama.cpp's single-model servers do (#456). The reply names the served model, never
                    # the requested one (below). A missing or blank name stays a 404: a conversation must name its model.
                    shown = router.shown()
                    gone = shown.lora.gone_reason(requested) if getattr(shown, "lora", None) is not None else None
                    if gone is not None:   # (Lapilli) an adapter's name, taken away since: a 404, never the model alone
                        return self._gone_adapter(path, gone)
                    self.svc = shown
                if self.svc is None:
                    self._unknown_model(path, requested)
                    return
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    self.svc.monitor.begin(path, req)
                self.svc.request_ctx.path = path
                # (Lapilli) a name the adapters give the model (--lora-alias) is a served name: the reply says it
                alias = requested if (isinstance(requested, str) and self.svc.lora is not None
                                      and requested in self.svc.lora.alias_names()) else None
                self.svc.request_ctx.alias = alias
                self.svc.request_ctx.model = alias or self.svc.model  # the served name, never an unknown requested one
                self.svc.request_ctx.arrived = time.time()   # arrival timestamp for end-to-end / TTFT histograms
                with document_sources(self._image_access()):   # a document by URL or path follows the image rules
                    if path == "/v1/responses":
                        self._responses(req)
                    elif path == "/v1/chat/completions":
                        self._openai(req)
                    elif path == "/v1/completions":
                        self._completions(req)
                    elif path == "/api/v1/generate" or path == "/api/extra/generate/stream":
                        self._kobold_generate(req)
                    elif path == "/api/extra/tokencount":
                        text = req.get("prompt")
                        if not isinstance(text, str):
                            raise ValueError("prompt: a string")
                        self._json(200, {"results": [{"value": len(self.svc.tok.encode(text, parse_special=True))}]})
                    elif path == "/v1/messages":
                        self._anthropic(req)
                    elif path == "/v1/messages/count_tokens":
                        self._count_tokens(req)
                    elif path == "/tokenize":
                        self._tokenize(req)
                    elif path == "/detokenize":
                        self._detokenize(req)
                    elif path == "/apply-template":
                        self._apply_template(req)
                    else:
                        family = unimplemented_family(path)   # a family with no route here is not an unknown URL
                        if family is not None:
                            self._unsupported(family)
                        elif path.startswith("/v1/"):         # OpenAI's own shape, which clients parse
                            self._json(404, {"error": {"type": "invalid_request_error", "param": None,
                                                       "code": "unknown_url", "message": f"Invalid URL (POST {path})"}})
                        else:
                            self._json(404, {"error": {"message": "not found"}})
            except EngineError as e:                         # the engine failed: not the request's fault
                if path == "/v1/responses":
                    self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                else:
                    self._json(500, {"error": {"type": "server_error", "message": str(e)}})
            except BadBody as e:
                self.close_connection = True
                if path == "/v1/responses":
                    self._json(e.status, responses_error_body(str(e)))
                else:
                    self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ValueError as e:
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                elif path == "/v1/messages" and isinstance(e, ContextOverflow):
                    self._json(400, {"error": {"type": "invalid_request_error", "message": e.anthropic_text()}})
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except ServerStarting as e:
                self._starting(e)
            except ServerPaused as e:                         # the pause's refusal carries Retry-After
                self._starting(e)
            except (QueueFull, QueueTimeout) as e:
                self._queue_refused(e)
            except (GpuBusy, EngineStarting, ModelUnavailable) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except EngineDied as e:                          # before the answer started
                self._json(503, {"error": {"type": "server_error", "message": self._died(e)}})
            except EngineStuck as e:                         # the engine could not be ended
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            except ClientGone:                               # it left while queued
                pass
            finally:
                self._end_request()

        def _end_request(self) -> None:
            if getattr(self, "svc", None) is not None:
                self.svc.drop_embeddings()
                self.svc.monitor.finish()
            if self.turn is not None:
                router.leave(self.turn)
                self.turn = None
            if self.watch_done is not None:
                self.watch_done.set()
            if self.live is not None:
                router.live.close(self.live)
            self.asm = None

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second process hijack an already-bound port; use SO_EXCLUSIVEADDRUSE instead.
    allow_reuse_address = os.name != "nt"
    request_queue_size = 256      # socketserver's backlog of 5 resets some clients of a burst of simultaneous connections

    router: Router | None = None
    web: Server | None = None                   # split ports: the page's listener, which ends with this one
    door = None                   # (Lapilli, v0.14) https on this same address (serve/tls.py), when it is open

    def finish_request(self, request, client_address):
        if self.door is None or not self.door.serve(request, lambda plain: super(Server, self).finish_request(plain, client_address)):
            super().finish_request(request, client_address)

    def shutdown_request(self, request):
        """(Lapilli) A request answered before it was read whole gets its answer on Windows too."""
        try:
            linger(request)
        except OSError:                                      # over already, or it was a TLS one (serve/tls.py closes those)
            pass
        self.close_request(request)

    def __init__(self, server_address, request_handler_cls, *args, **kwargs):
        # socketserver only knows AF_INET; an IPv6 literal needs the other family, or the
        # bind fails with getaddrinfo and the port probe blames a port that is free
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        self.log_stop = threading.Event()
        super().__init__(server_address, request_handler_cls, *args, **kwargs)

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def shutdown(self):
        self.log_stop.set()
        if self.web is not None:
            self.web.shutdown()
        if getattr(self, "ui_state", None) is not None:
            self.ui_state.close()
        super().shutdown()

    def server_close(self):
        self.log_stop.set()
        if self.web is not None:
            self.web.server_close()
        if getattr(self, "ui_state", None) is not None:
            self.ui_state.close()
        super().server_close()
        if self.router is not None:
            self.router.stop_telemetry()           # serve() started the sampler, so closing the server ends it

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a hang-up needs no stack trace
            super().handle_error(request, client_address)


def listen_socket(fd: int) -> socket.socket:
    """The listening TCP socket already open on descriptor `fd` (--listen-fd), as systemd socket activation passes
    one. ValueError when the descriptor holds something else."""
    if fd < 0:
        raise ValueError(f"--listen-fd {fd}: not a socket")
    try:
        sock = socket.socket(fileno=fd)
    except OSError as e:
        raise ValueError(f"--listen-fd {fd}: not a socket ({e.strerror or e})") from None
    why = ""
    try:
        listening = (sock.family in (socket.AF_INET, socket.AF_INET6) and sock.type == socket.SOCK_STREAM
                     and sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN))
    except OSError as e:                # a state that can't be read is refused, never assumed
        listening, why = False, f" ({e.strerror or e})"
    if not listening:
        sock.detach()
        raise ValueError(f"--listen-fd {fd}: not a listening TCP socket{why}")
    sock.set_inheritable(False)     # systemd passes it inheritable; no process the server starts may hold the API's socket
    return sock


def _server(address, handler, sock: socket.socket | None) -> Server:
    """A Server bound to `address`, or on `sock` when one is given (bound and listening already)."""
    if sock is None:
        return Server(address, handler)
    httpd = Server(address, handler, bind_and_activate=False)
    httpd.socket.close()
    httpd.socket, httpd.server_address = sock, sock.getsockname()
    return httpd


def serve(target: Service | Router, host="127.0.0.1", port=8080, web_host="127.0.0.1", web_port=None,
          sock: socket.socket | None = None) -> ThreadingHTTPServer:
    """The listening server. With `web_port` apart from `port`, two listeners: the page and its data on
    `web_host`/`web_port`, the client APIs on `host`/`port`; the API-side server is returned, its `.web` holding the
    page-side one, and both end with it. Without `web_port`: one socket. `sock` (--listen-fd), when given, is the
    API-side socket in place of binding `host`:`port`."""
    router = target if isinstance(target, Router) else Router([target])
    shared = router.shared
    split = web_port is not None
    names = host_names_for(host, shared.allowed_hosts, shared.trusted_origins)
    if split:
        names |= host_names_for(web_host, shared.allowed_hosts, shared.trusted_origins)
    shared.host_names = names
    if router.services:                                 # with models still to register, they start it
        router.start_telemetry()
    if not split:
        httpd = _server((host, port), make_handler(router), sock)
        httpd.ui_state = UIState(router)
    else:
        # the API on an address of its own is named to the page; on any address or the page's, the page uses its own host
        api_host = None if host in ("0.0.0.0", "", "::") or host == web_host else url_host(host)
        httpd = _server((host, port), make_handler(router, surface="api", web_port=web_port), sock)
        try:
            web = Server((web_host, web_port), make_handler(router, surface="web",
                                                            api_script=api_origin_script(api_host, port)))
        except OSError:
            httpd.server_close()
            raise
        web.ui_state = UIState(router)
        httpd.web = web
        threading.Thread(target=web.serve_forever, daemon=True).start()
    httpd.router = router
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
