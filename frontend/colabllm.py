#!/usr/bin/env python3
"""colabllm frontend: our shell around an untouched llama.cpp WebUI.

The files here are ours -- this server, shell.html and the control plane in
control.py; everything under upstream/ is a build of llama.cpp's tools/ui,
vendored byte for byte -- see UPSTREAM.md for the pinned commit, the build
recipe and the checksums.

Routes
    /                       our shell; the WebUI is embedded as an iframe
    /?embed=1               the WebUI itself, served in the ROOT path space
    /control/status         state the shell's right rail renders
    /control/select         ask for a card+recipe; needs {"confirm": true} to bill
    /control/cancel         forget a pending confirmation
    /control/stop           stop the VM now (the point of the whole kit)
    /control/couple         find the running service on our session and attach to it
    /control/key            the VM's key, for the rail's copy button (never in /control/status)
    /control/colab/<act>    the Colab guide: install | connect | cancel | check | disconnect
    /control/logs           structured server log entries (?since=&limit=&cat=&level=&q=)
    /control/logs/stream    live SSE stream of every server log line
    /control/logs/clear     clear the in-memory log buffer
    /control/logs/config    toggle verbose logging live ({"verbose": true|false})
    /control/clients        detect & inspect pi / omp config status + snippets
    /control/clients/configure  one-click write colabllm provider into pi and/or omp
    /control/clients/remove remove colabllm provider from pi and/or omp
    /control/quit           close this app (the page's Quit; a running GPU is not stopped)
    /v1/*  /props  /slots  /tools  /models/*  /cors-proxy
                            proxied to the tunnel (key injected), or in a rehearsal to --backend,
                            with the model field rewritten

The control plane is frontend/control.py: it drives scripts/up.sh over WSL,
keeps the CU ledger, refuses to start without an explicit confirmation, and
stops the box after `--idle-stop-min` of no chat traffic. `--fake-provision`
keeps that real control plane but runs frontend/fake_provision.py instead of
touching Colab; `--mock` is the same rehearsal with a ledger that is never
written, for looking at the shell. (There used to be a separate demo control
plane for --mock. It drifted from the real contract until the shell could no
longer start it, so the rehearsal is now the real code with one process swapped.)

Why the WebUI is served at the root and not under a prefix: it fetches /v1/*,
/props and /tools with absolute paths, and its own assets with relative ones.
Under a prefix both break, and it does not report an error -- it disables the
composer with cursor-not-allowed, which reads as "cannot connect". Root serving
is the only configuration that works (measured, see UPSTREAM.md).

Why every POST must be same-origin JSON
    /control/select starts billing and /v1/* spends GPU time with the VM key
    injected. Leaving out Access-Control-Allow-Origin stops a foreign page from
    READING our answers, not from SENDING a text/plain or form POST, and those
    need no preflight. So a POST must be application/json (a cross-origin JSON
    POST needs a preflight, which this server never grants), must come from this
    origin or from no browser at all, and must name this server in Host --
    which is what shuts out DNS rebinding.

The chat UI never needs to know which card is live: this process owns that, and
rewrites the model field on the way out.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = os.path.join(HERE, "upstream")
ICONS = os.path.join(HERE, "icon")
if HERE not in sys.path:
    sys.path.insert(0, HERE)

try:
    from control import Control as ProvisionControl, REGISTRY as RECIPE_REGISTRY, urlopen_with_doh
except Exception as _exc:                        # pragma: no cover - import guard
    ProvisionControl = None
    RECIPE_REGISTRY = None
    urlopen_with_doh = urllib.request.urlopen
    _CONTROL_IMPORT_ERROR = _exc

import client_config

CONTROL = None                 # frontend.control.Control
SHUTDOWN = threading.Event()
ARGS: argparse.Namespace
MIME = {"html": "text/html", "js": "text/javascript", "css": "text/css",
        "json": "application/json", "svg": "image/svg+xml", "png": "image/png",
        "ico": "image/x-icon", "webmanifest": "application/manifest+json",
        "txt": "text/plain", "map": "application/json"}

LOOPBACK_NAMES = ("127.0.0.1", "localhost", "::1")
LANGS = ("en", "pl", "fr", "no", "es", "de", "zh", "ja")

# The WebUI shows this when someone chats with no card up, so it follows the
# language the shell was set to (a cookie the shell writes).
NO_LIVE_SESSION = {
    "en": "No instance is running: pick a recipe in the right column and wait for "
          "Ready before sending.",
    "pl": "Żadna instancja nie działa: wybierz konfigurację w prawej kolumnie i "
          "poczekaj na status Gotowe przed wysłaniem.",
    "fr": "Aucune instance n'est active : choisissez une recette dans la colonne de "
          "droite et attendez l'état Prêt avant d'envoyer.",
    "no": "Ingen instans kjører: velg en oppskrift i høyre kolonne og vent til "
          "status er Klar før du sender.",
    "es": "No hay ninguna instancia activa: elige una receta en la columna derecha "
          "y espera a que esté Lista antes de enviar.",
    "de": "Es läuft keine Instanz: Wähle rechts ein Rezept aus und warte auf "
          "Bereit, bevor du sendest.",
    "zh": "没有在跑的实例：在右栏选一个配方，等它变成“已就绪”再发消息",
    "ja": "稼働中のインスタンスがありません。右の列でレシピを選び、「準備完了」に"
          "なってから送信してください。",
}


class Meter:
    """Times one proxied turn from the bytes that pass through, in either dialect:
    /v1/chat/completions chunks, or /v1/responses events (what Codex and ModelDock
    send when they are pointed at this address).

    Rates come from the server's own `timings` (llama.cpp's field, which
    api_server sends on the last chat chunk); without them only the proxy's
    first-token time and the token counts are kept -- no tokens-per-second is
    invented from characters. A Responses turn carries no timings, and its rates
    are filled in from /v1/status's last_timings (control.py _absorb_server).
    """

    # the Responses events that carry the first generated text
    FIRST = ("response.output_text.delta", "response.reasoning_text.delta",
             "response.custom_tool_call_input.delta", "response.function_call_arguments.delta")

    def __init__(self):
        self.t0 = time.time()
        self._p0 = time.perf_counter()
        self._p_first = None
        self._p_last = None
        self.ttft = None
        self.timings = None
        self.usage = None

    @staticmethod
    def _synthesize_timings(usage, p0: float, p_first: float | None, p_end: float):
        if not isinstance(usage, dict):
            return None
        prompt_total = usage.get("prompt_tokens", usage.get("input_tokens"))
        pred_n = usage.get("completion_tokens", usage.get("output_tokens"))
        if not isinstance(prompt_total, int) and not isinstance(pred_n, int):
            return None
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        prompt_n = max(0, int(prompt_total or 0) - cached)
        pred_n = max(0, int(pred_n or 0))
        if p_first is not None:
            prompt_ms = max(0.0, (p_first - p0) * 1000.0)
            pred_ms = max(0.0, (p_end - p_first) * 1000.0)
        else:
            total_ms = max(0.0, (p_end - p0) * 1000.0)
            prompt_ms = total_ms if pred_n == 0 else 0.0
            pred_ms = total_ms if pred_n > 0 else 0.0
        if pred_n > 0 and pred_ms < 0.1:
            pred_ms = max(0.1, (p_end - p0) * 1000.0)
        if prompt_n > 0 and prompt_ms < 0.1:
            prompt_ms = 0.1
        return {
            "cache_n": cached,
            "prompt_n": prompt_n,
            "prompt_ms": round(prompt_ms, 1),
            "prompt_per_second": (round(prompt_n / prompt_ms * 1000.0, 1)
                                  if prompt_n and prompt_ms > 0 else None),
            "predicted_n": pred_n,
            "predicted_ms": round(pred_ms, 1),
            "predicted_per_second": (round(pred_n / pred_ms * 1000.0, 1)
                                     if pred_n and pred_ms > 0 else None),
        }

    def feed(self, line: bytes, augment_chat: bool = False) -> bytes:
        if not line.startswith(b"data: {"):
            return line
        try:
            ev = json.loads(line[6:])
        except ValueError:
            return line
        if not isinstance(ev, dict):
            return line
        now_p = time.perf_counter()
        self._take(ev)
        c0 = ((ev.get("choices") or [{}])[0] or {}) if isinstance(ev.get("choices"), list) else {}
        d = c0.get("delta") if isinstance(c0, dict) else None
        has_delta = (
            isinstance(d, dict) and bool(
                d.get("content") or d.get("reasoning_content")
                or d.get("reasoning") or d.get("tool_calls")
            )
        ) or bool(ev.get("type") in self.FIRST and ev.get("delta"))
        if has_delta:
            if self._p_first is None:
                self._p_first = now_p
                self.ttft = now_p - self._p0
            self._p_last = now_p
        elif isinstance(c0, dict) and c0.get("finish_reason") is not None:
            self._p_last = self._p_last or now_p
        usage = ev.get("usage")
        if usage is None and isinstance(ev.get("response"), dict):
            usage = ev["response"].get("usage")
        if isinstance(usage, dict) and not self.timings:
            end_p = (self._p_last if (self._p_last is not None
                                      and (self._p_first is None or self._p_last > self._p_first))
                     else now_p)
            syn = self._synthesize_timings(usage, self._p0, self._p_first, end_p)
            if syn is not None:
                self.timings = syn
                if augment_chat:
                    ev["timings"] = syn
                    eol = b"\r\n" if line.endswith(b"\r\n") else b"\n"
                    return b"data: " + json.dumps(ev, separators=(",", ":")).encode("utf-8") + eol
        return line

    def whole(self, data: bytes, augment_chat: bool = False) -> bytes:
        try:
            ev = json.loads(data)
        except ValueError:
            return data
        if not isinstance(ev, dict):
            return data
        self._take(ev)
        if not self.timings and isinstance(ev.get("usage"), dict):
            syn = self._synthesize_timings(ev["usage"], self._p0, None, time.perf_counter())
            if syn is not None:
                self.timings = syn
                if augment_chat:
                    ev["timings"] = syn
                    return json.dumps(ev, separators=(",", ":")).encode("utf-8")
        return data

    def _take(self, ev) -> None:
        if isinstance(ev, dict):
            self.timings = ev.get("timings") or self.timings
            self.usage = ev.get("usage") or self.usage
            if isinstance(ev.get("response"), dict):       # response.completed / .incomplete
                self.usage = ev["response"].get("usage") or self.usage

    def result(self):
        if self.ttft is None and not self.timings:
            return None                    # an error or an empty turn: nothing measured
        t, u = self.timings or {}, self.usage or {}
        # usage in either dialect: prompt/completion_tokens, or input/output_tokens
        total = u.get("prompt_tokens", u.get("input_tokens"))
        cached = (u.get("prompt_tokens_details") or u.get("input_tokens_details") or {}).get("cached_tokens")
        new = (total - (cached or 0)) if isinstance(total, int) else None

        def rate(n, ms, given):
            if given:
                return given
            return round(n / ms * 1000.0, 1) if n and ms else None
        return {"at": int(time.time()), "source": "server" if t else "proxy",
                "ttft_s": round(self.ttft, 3) if self.ttft is not None else None,
                "total_s": round(time.time() - self.t0, 2),
                "prefill": rate(t.get("prompt_n"), t.get("prompt_ms"), t.get("prompt_per_second")),
                "decode": rate(t.get("predicted_n"), t.get("predicted_ms"),
                               t.get("predicted_per_second")),
                # llama.cpp's prompt_n leaves out the cached prefix; so does this one
                "prompt_n": t.get("prompt_n", new),
                "prompt_total": (((t.get("prompt_n") or 0) + (t.get("cache_n") or 0)) if t else total),
                "cache_n": t.get("cache_n", cached),
                "predicted_n": t.get("predicted_n", u.get("completion_tokens", u.get("output_tokens")))}


def _names_this_server(hostport: str) -> bool:
    """True if `hostport` (a Host header, or an Origin's host[:port]) is this server."""
    try:
        parts = urllib.parse.urlsplit("//" + hostport)
        host, port = parts.hostname, parts.port
    except ValueError:
        return False
    return ((port or 80) == ARGS.port
            and (host in LOOPBACK_NAMES or host == ARGS.host))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "colabllm-frontend"

    def log_message(self, fmt, *a):
        msg = fmt % a
        if CONTROL is not None and hasattr(CONTROL, "emit"):
            CONTROL.emit("http", "info", msg)
        elif sys.stderr is not None:                        # pythonw.exe has none
            sys.stderr.write("[fe] " + msg + "\n")
            sys.stderr.flush()

    def log_request(self, code="-", size="-"):
        # High-frequency status/log polls stay quiet when healthy; everything else
        # (every POST, every /v1/* proxy call, page loads in verbose mode, errors)
        # is logged per line.
        path = (getattr(self, "path", "") or "").split("?")[0]
        try:
            status_num = int(code)
        except (TypeError, ValueError):
            status_num = 0
        is_poll = self.command == "GET" and path in (
            "/control/status", "/control/logs", "/control/logs/stream",
            "/control/vm/logs",
            "/control/clients", "/slots", "/healthz", "/sw.js"
        )
        if is_poll and status_num < 400:
            return
        if self.command in ("GET", "HEAD") and path.startswith("/_app/") and status_num < 400:
            return
        lvl = "error" if status_num >= 500 else "warn" if status_num >= 400 else (
            "debug" if self.command in ("GET", "HEAD") and not path.startswith("/v1") else "info")
        line = '%s %s -> %s (%s)' % (self.command, getattr(self, "path", ""), code, size)
        if CONTROL is not None and hasattr(CONTROL, "emit"):
            CONTROL.emit("http", lvl, line)
        elif sys.stderr is not None:
            sys.stderr.write("[fe] " + line + "\n")
            sys.stderr.flush()

    def _local_api_base(self) -> str:
        host = "127.0.0.1" if ARGS.host in ("", "0.0.0.0", "::") else ARGS.host
        return "http://%s:%d/v1" % (host, ARGS.port)

    def _clients_status(self) -> dict:
        st = CONTROL.status()
        return client_config.status(
            self._local_api_base(), CONTROL.local_key,
            registry=RECIPE_REGISTRY,
            live_model=st.get("live_model"),
            server=st.get("server"),
            default_ctx=ARGS.ctx,
        )

    def _stream_logs(self, query: dict) -> None:
        tail = max(0, min(1000, int((query.get("tail") or ["200"])[0])))
        since_raw = (query.get("since") or [None])[0]
        since = int(since_raw) if since_raw is not None else None
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            snap = CONTROL.logs(since=since if since is not None else 0,
                                limit=tail if since is None else 1000)
            cursor = snap["next_seq"]
            init_payload = json.dumps({"init": True, "lines": snap["lines"],
                                       "next_seq": cursor, "verbose": snap["verbose"]},
                                      ensure_ascii=False)
            self.wfile.write(("data: " + init_payload + "\n\n").encode("utf-8"))
            self.wfile.flush()
            while not SHUTDOWN.is_set():
                batch = CONTROL.wait_logs(cursor, timeout=15.0)
                if SHUTDOWN.is_set():
                    break
                if not batch:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                for entry in batch:
                    cursor = max(cursor, entry["seq"])
                    self.wfile.write(("data: " + json.dumps(entry, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    # -- helpers -----------------------------------------------------------
    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, fs):
        ext = fs.rsplit(".", 1)[-1].lower()
        with open(fs, "rb") as fh:
            data = fh.read()
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(ext, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        # The shell must never be cached; upstream immutable assets carry hashes.
        self.send_header("Cache-Control", "no-store" if ext == "html" else "public, max-age=3600")
        self.end_headers()
        self.wfile.write(data)

    def _lang(self):
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == "colabllm_lang" and v in LANGS:
                return v
        return "en"

    def _refuse_cross_site(self):
        """None if this POST may proceed, else (status, message) -- see the docstring."""
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return 415, "POST bodies must be application/json"
        if not _names_this_server(self.headers.get("Host") or ""):
            return 403, "Host does not name this server"
        origin = self.headers.get("Origin")
        if origin is not None:
            u = urllib.parse.urlsplit(origin)
            if u.scheme != "http" or not _names_this_server(u.netloc):
                return 403, "cross-origin POST refused"
        site = (self.headers.get("Sec-Fetch-Site") or "").lower()
        if site and site not in ("same-origin", "none"):
            return 403, "cross-site POST refused"
        return None

    @staticmethod
    def _abort_http_response(resp) -> None:
        """Force-close an in-flight urllib/http.client upstream socket so the backend cancels."""
        try:
            fp = getattr(resp, "fp", None)
            raw = getattr(fp, "raw", None)
            sock = getattr(raw, "_sock", None) or getattr(fp, "_sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
        except Exception:
            pass
        try:
            resp.close()
        except Exception:
            pass

    @staticmethod
    def _friendly_http_error(code: int, detail: str) -> str:
        low = (detail or "").lstrip().lower()
        is_html = low.startswith(("<!doctype html", "<html", "<!--"))
        if code == 524:
            return ("Upstream timed out (Cloudflare HTTP 524 — >100s without first token). "
                    "The model slot may be busy with another request; check Active Tasks in the rail.")
        if is_html:
            if code in (502, 503, 504, 520, 521, 522, 523, 525, 526):
                return ("Cloudflare tunnel returned HTTP %d (upstream temporarily unavailable or busy). "
                        "Check Active Tasks or tunnel status in the rail and retry." % code)
            return "Upstream returned HTTP %d (HTML error page)." % code
        return detail or ("HTTP %d" % code)

    def _proxy(self, body=None, req_summary: str = "", task_meta: dict | None = None):
        # Live tunnel if the box is up (the key is injected here and never
        # reaches the browser); in a rehearsal, --backend (a local stub) instead.
        live = CONTROL.backend_base()
        if live is None and not ARGS.mock and not ARGS.fake_provision:
            CONTROL.emit("proxy", "warn", "%s %s -> 503 (no live instance)" % (self.command, self.path))
            return self._json(503, {"error": {"message": NO_LIVE_SESSION[self._lang()],
                                              "type": "no_live_session"}})
        target = live or ARGS.backend
        if not target:
            CONTROL.emit("proxy", "warn", "%s %s -> 503 (no rehearsal backend)" % (self.command, self.path))
            return self._json(503, {"error": {
                "message": "a rehearsal with nothing to chat with: start scripts/dev_stub.py "
                           "and pass --backend http://127.0.0.1:8099",
                "type": "no_backend"}})
        t0 = time.time()
        CONTROL.emit("proxy", "info", "-> %s %s%s (bytes=%d)"
                     % (self.command, self.path, (" " + req_summary) if req_summary else "",
                        len(body) if body else 0))
        req = urllib.request.Request(target + self.path, data=body, method=self.command)
        for k, v in self.headers.items():
            kl = k.lower()
            # Drop hop-by-hop headers and browser origin metadata: this proxy already
            # enforced same-origin locally, so forwarding Origin/Referer to an upstream
            # tunnel causes strict backends (e.g. Project Maya) to reject the request.
            if kl in ("host", "content-length", "accept-encoding", "connection", "cookie",
                      "origin", "referer") or kl.startswith("sec-fetch-"):
                continue
            if live and kl in ("authorization", "x-api-key"):
                continue            # the VM's key is ours to hold, not the browser's
            req.add_header(k, v)
        if live and CONTROL.api_key():
            req.add_header("Authorization", "Bearer " + CONTROL.api_key())
        path_only = self.path.split("?")[0]
        is_chat = self.command == "POST" and path_only.endswith("/chat/completions")
        is_gen = (self.command == "POST"
                  and path_only.endswith(("/chat/completions", "/responses")))
        meter = Meter() if is_gen else None
        task_id = None
        if is_gen:
            tm = task_meta or {}
            task_id = CONTROL.register_task(
                self.command, self.path,
                model=str(tm.get("model") or ""),
                stream=bool(tm.get("stream")),
                msgs=int(tm.get("msgs") or 0),
                tools=int(tm.get("tools") or 0),
            )
        headers_sent = False
        try:
            try:
                resp_cm = urlopen_with_doh(req, timeout=ARGS.timeout)
            except urllib.error.URLError as first_err:
                if not isinstance(getattr(first_err, "reason", None), socket.gaierror):
                    raise
                # Fresh *.trycloudflare.com DNS records can lag a couple seconds even on 1.1.1.1.
                CONTROL.emit("proxy", "warn", "DNS miss on %s -- retrying in 2s" % self.path)
                time.sleep(2.0)
                resp_cm = urlopen_with_doh(req, timeout=ARGS.timeout)
            with resp_cm as resp:
                if task_id:
                    CONTROL.attach_task_abort(task_id, lambda r=resp: self._abort_http_response(r))
                    CONTROL.update_task(task_id, phase="streaming")
                hdr_ms = (time.time() - t0) * 1000.0
                ctype = resp.headers.get("Content-Type") or ""
                is_sse = "text/event-stream" in ctype
                CONTROL.emit("proxy", "debug", "<- %s %s %d (%s, hdr=%.0fms)"
                             % (self.command, self.path, resp.status, ctype.split(";")[0] or "-", hdr_ms))
                self.send_response(resp.status)
                has_cc = False
                for k, v in resp.headers.items():
                    kl = k.lower()
                    if kl in ("content-length", "transfer-encoding", "connection"):
                        continue
                    # api_server answers with `Access-Control-Allow-Origin: *`, which is
                    # right for a keyed endpoint and wrong here: this proxy adds the key
                    # itself, so passing it on would let any web page read /v1/* through us
                    if kl.startswith("access-control-"):
                        continue
                    if kl == "cache-control":
                        has_cc = True
                    self.send_header(k, v)
                if is_sse:
                    if not has_cc:
                        self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True
                chunks = 0
                nbytes = 0
                last_tick = time.time()
                if is_sse:
                    # Line by line: every SSE line goes out the moment it arrives,
                    # and the meter reads the same bytes on the way past (synthesizing
                    # llama.cpp `timings` on vLLM usage chunks when upstream omits them).
                    while True:
                        if task_id and CONTROL.is_task_killing(task_id):
                            break
                        line = resp.readline()
                        if not line:
                            break
                        out_line = meter.feed(line, augment_chat=is_chat) if meter else line
                        self.wfile.write(out_line)
                        self.wfile.flush()
                        nbytes += len(out_line)
                        if out_line.startswith(b"data: "):
                            chunks += 1
                        if task_id and (chunks % 8 == 0 or time.time() - last_tick >= 0.5):
                            last_tick = time.time()
                            CONTROL.update_task(task_id, chunks=chunks, bytes_out=nbytes)
                else:
                    data = resp.read()
                    if meter:
                        data = meter.whole(data, augment_chat=(is_chat and resp.status == 200))
                    nbytes = len(data)
                    self.wfile.write(data)
                    if task_id:
                        CONTROL.update_task(task_id, chunks=1, bytes_out=nbytes)
                dt = time.time() - t0
                CONTROL.emit("proxy", "info", "done %s %s -> %d (%.2fs, %dB%s)"
                             % (self.command, self.path, resp.status, dt, nbytes,
                                (", %d chunks" % chunks) if is_sse else ""))
            measured = meter.result() if meter else None
            if measured:
                CONTROL.note_metrics(measured)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace").strip().replace("\n", " ")[:240]
            except Exception:
                pass
            friendly = self._friendly_http_error(e.code, detail)
            CONTROL.emit("proxy", "error", "upstream %s %s -> HTTP %d (%.2fs): %s"
                         % (self.command, self.path, e.code, time.time() - t0, friendly))
            if not headers_sent:
                self._json(e.code, {"error": {"message": friendly, "type": "upstream_error"}})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            CONTROL.emit("proxy", "info", "client disconnected during %s %s (%.2fs)"
                         % (self.command, self.path, time.time() - t0))
        except Exception as e:
            if task_id and CONTROL.is_task_killing(task_id):
                CONTROL.emit("proxy", "warn", "task %s aborted by user (%.2fs)"
                             % (task_id, time.time() - t0))
                if not headers_sent:
                    self._json(499, {"error": {"message": "Request cancelled from ColabLLM UI.",
                                               "type": "task_killed"}})
            else:
                CONTROL.emit("proxy", "error", "upstream %s %s failed (%.2fs): %r"
                             % (self.command, self.path, time.time() - t0, e))
                if isinstance(e, urllib.error.URLError) and isinstance(getattr(e, "reason", None), socket.gaierror):
                    msg = ("Tunnel hostname could not be resolved yet (Cloudflare quick-tunnel DNS "
                           "may still be propagating) — wait a few seconds and retry.")
                else:
                    msg = repr(e)
                if not headers_sent:
                    self._json(502, {"error": {"message": msg, "type": "upstream_error"}})
        finally:
            if task_id:
                CONTROL.finish_task(task_id)

    # -- routes ------------------------------------------------------------
    def do_GET(self):
        path = self.path.split("?")[0]
        # DNS rebinding: a page on an attacker's name that resolves to 127.0.0.1 would
        # otherwise read the rail's state and, through the proxy, the model's -- a GET
        # needs this machine in Host just as a POST does
        if not _names_this_server(self.headers.get("Host") or ""):
            return self._json(403, {"error": {"message": "Host does not name this server",
                                              "type": "cross_site_refused"}})
        if path == "/control/status":
            return self._json(200, CONTROL.status())
        if path == "/control/tasks":
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            inc_slots = (q.get("slots") or ["1"])[0] != "0"
            return self._json(200, CONTROL.get_tasks(include_slots=inc_slots))
        if path == "/control/logs":
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            try:
                since = int((q.get("since") or ["0"])[0])
                limit = max(1, min(2000, int((q.get("limit") or ["400"])[0])))
            except ValueError:
                return self._json(400, {"error": {"message": "bad since/limit"}})
            return self._json(200, CONTROL.logs(
                since=since, limit=limit,
                cat=(q.get("cat") or [None])[0],
                level=(q.get("level") or [None])[0],
                q=(q.get("q") or [None])[0],
            ))
        if path == "/control/logs/stream":
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            return self._stream_logs(q)
        if path == "/control/vm/logs":
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            file_key = (q.get("file") or ["bootstrap"])[0]
            try:
                tail = max(20, min(4000, int((q.get("tail") or ["1000"])[0])))
            except ValueError:
                return self._json(400, {"error": {"message": "bad tail"}})
            res = CONTROL.fetch_vm_log(file_key=file_key, tail=tail)
            status = 400 if res.get("code") == "bad_file" else 200
            return self._json(status, res)
        if path == "/control/clients":
            return self._json(200, self._clients_status())
        if path == "/props":
            # What the WebUI believes about the model: its context meter uses n_ctx,
            # and `modalities` decides whether it offers image upload at all.
            st = CONTROL.status()
            server = st.get("server") or {}
            n_ctx = webui_ctx(server, ARGS.ctx)
            vision = bool((server.get("vision") or {}).get("available"))
            name = st["live_model"] or "colabllm"
            return self._json(200, {"model_path": name, "n_ctx": n_ctx,
                                    "default_generation_settings": {"n_ctx": n_ctx},
                                    "modalities": {"vision": vision, "audio": False}})
        if path == "/slots":
            st = CONTROL.status()
            busy = st["stage"] in ("requesting", "uploading", "bootstrapping",
                                   "loading", "stopping")
            return self._json(200, [{"id": 0, "is_processing": busy}])
        if path == "/tools":
            return self._json(200, [])
        if path == "/v1/stream":
            # llama-server's background stream resume endpoint is not implemented by
            # ColabLLM backends; answering 404 locally clears stale browser resume state
            # immediately instead of returning 503 (retry loop) when idle or round-tripping.
            return self._json(404, {"error": {"message": "stream resume not supported",
                                              "type": "not_found"}})
        if path.startswith("/v1") or path.startswith("/models") or path == "/cors-proxy":
            return self._proxy()
        if path == "/healthz":
            return self._json(200, {"ok": True})

        # The WebUI lives at the root path space; the shell is the entry point.
        # Its assets resolve against upstream/, never against the repo root.
        if path in ("/", ""):
            rel = "upstream/index.html" if "embed=1" in self.path else "shell.html"
            fs = os.path.normpath(os.path.join(HERE, rel))
        elif path in ("/colabllm-icon.svg", "/colabllm-icon.png"):
            # the rail's mark, for the page's tab: the WebUI's favicon.ico/svg are the
            # WebUI's own (vendored byte for byte), and the shell used to show them
            fs = os.path.join(ICONS, "colabllm" + path[-4:])
        elif path in ("/shell", "/shell/"):
            fs = os.path.join(HERE, "shell.html")
        else:
            fs = os.path.normpath(os.path.join(UPSTREAM, path.lstrip("/")))
        if not fs.startswith(HERE):
            return self._json(403, {"error": {"message": "path escapes the app root"}})
        if not os.path.isfile(fs):
            fs = os.path.join(UPSTREAM, "index.html")     # SPA fallback
        return self._file(fs)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        path = self.path.split("?")[0]
        refused = self._refuse_cross_site()
        if refused:
            code, message = refused
            self.log_message("refused POST %s: %s", path, message)
            return self._json(code, {"error": {"message": message,
                                               "type": "cross_site_refused"}})
        if path == "/control/select":
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": {"message": "bad json"}})
            res = CONTROL.select(
                body.get("recipe"),
                confirm=bool(body.get("confirm")),
                endpoint=body.get("endpoint"),
                flush=bool(body.get("flush")),
                idle_stop_min=body.get("idle_stop_min"),
            )
            status = {"unknown_recipe": 404, "bad_endpoint": 400, "bad_idle_stop": 400,
                      "busy": 409, "budget": 409,
                      "placeholder": 409, "stop_first": 409, "stale_ledger": 409,
                      "colab_setup": 409, "colab_native": 409, "attached": 409}.get(res.get("code"), 200)
            return self._json(status, res)
        if path == "/control/sessions/refresh":
            res = CONTROL.refresh_sessions()
            return self._json(200 if res.get("ok") else 409, res)
        if path == "/control/sessions/terminate":
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": {"message": "bad json"}})
            res = CONTROL.terminate_session(body.get("endpoint"))
            status = {"bad_endpoint": 400, "colab_setup": 409, "terminate_failed": 502}.get(res.get("code"), 200)
            return self._json(status, res)
        if path == "/control/sessions/request":
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": {"message": "bad json"}})
            res = CONTROL.request_vm(body, confirm=bool(body.get("confirm")))
            status = {"bad_accelerator": 400, "bad_retry_policy": 400, "bad_idle_stop": 400,
                      "colab_setup": 409, "request_busy": 409,
                      "too_many_requests": 409}.get(res.get("code"), 200)
            return self._json(status, res)
        if path == "/control/sessions/request/cancel":
            try:
                body = json.loads(raw or b"{}") if raw else {}
            except Exception:
                body = {}
            req_id = body.get("id") if isinstance(body, dict) else None
            return self._json(200, CONTROL.cancel_vm_request(req_id=req_id))
        if path == "/control/sessions/request/dismiss":
            try:
                body = json.loads(raw or b"{}") if raw else {}
            except Exception:
                body = {}
            req_id = body.get("id") if isinstance(body, dict) else None
            return self._json(200, CONTROL.dismiss_vm_request(req_id=req_id))
        if path == "/control/alert/ack":
            try:
                body = json.loads(raw or b"{}") if raw else {}
            except Exception:
                body = {}
            aid = body.get("id") if isinstance(body, dict) else None
            return self._json(200, CONTROL.ack_alert(alert_id=aid))
        if path.startswith("/control/colab/"):
            # the rail's Colab guide: each answers at once, the work runs behind it
            act = {"install": CONTROL.colab_install, "connect": CONTROL.colab_connect,
                   "cancel": CONTROL.colab_cancel, "check": CONTROL.colab_check,
                   "disconnect": CONTROL.colab_disconnect}.get(path.rsplit("/", 1)[-1])
            if act is None:
                return self._json(404, {"error": {"message": "no such route", "path": path}})
            res = act()
            return self._json(200 if res.get("ok") else 409, res)
        if path == "/control/cancel":
            return self._json(200, CONTROL.cancel())
        if path == "/control/stop":
            return self._json(200, CONTROL.stop("manual"))
        if path == "/control/quit":
            # The page's Quit -- the only close button a windowless start has. Answer
            # first -- the whole answer is written before anything stops, or the
            # process can end mid-reply (Linux CI read 0 of its 32 bytes) -- then stop
            # serving (from another thread: shutdown() waits for the serving loop). A
            # running GPU is the page's to warn about; it is not stopped.
            self.log_message("quit from the page")
            SHUTDOWN.set()
            with CONTROL.lock:
                CONTROL.log_cond.notify_all()
            self._json(200, {"ok": True, "code": "quitting"})
            self.wfile.flush()
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return None
        if path == "/control/logs/clear":
            return self._json(200, CONTROL.clear_logs())
        if path == "/control/logs/config":
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": {"message": "bad json"}})
            if "verbose" not in body:
                return self._json(400, {"error": {"message": "missing verbose boolean"}})
            return self._json(200, CONTROL.set_verbose(bool(body["verbose"])))
        if path in ("/control/clients/configure", "/control/clients/remove"):
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": {"message": "bad json"}})
            want = str(body.get("target") or "both").lower()
            targets = ["pi", "omp"] if want == "both" else ([want] if want in ("pi", "omp") else None)
            if not targets:
                return self._json(400, {"error": {"message": "target must be pi, omp, or both"}})
            st = CONTROL.status()
            base_url = self._local_api_base()
            results = {}
            is_remove = path.endswith("/remove")
            for tgt in targets:
                try:
                    if is_remove:
                        info = client_config.remove_target(tgt, base_url)
                        CONTROL.emit("cfg", "info", "removed colabllm provider from %s (%s)"
                                     % (tgt, info["path"]))
                    else:
                        info = client_config.configure_target(
                            tgt, base_url, CONTROL.local_key,
                            registry=RECIPE_REGISTRY,
                            live_model=st.get("live_model"),
                            server=st.get("server"),
                            default_ctx=ARGS.ctx,
                        )
                        CONTROL.emit("cfg", "info", "configured %s -> %s (%s)"
                                     % (tgt, base_url, info["path"]))
                    results[tgt] = info
                except Exception as exc:
                    CONTROL.emit("cfg", "error", "failed to update %s config: %s: %s"
                                 % (tgt, type(exc).__name__, exc))
                    return self._json(500, {"ok": False, "code": "error",
                                            "err": "%s: %s" % (type(exc).__name__, exc)})
            snap = self._clients_status()
            return self._json(200, {
                "ok": True,
                "code": "clients_removed" if is_remove else "clients_configured",
                "target": want,
                "results": results,
                "clients": snap,
            })
        if path == "/control/key":
            # only on a click, only same-origin JSON (the POST guard above): a foreign page
            # can neither send this nor read the answer
            res = CONTROL.reveal_key()
            return self._json(200 if res.get("ok") else 409, res)
        if path == "/control/couple":
            # WSL round trips take tens of seconds: answer now, let the rail watch
            threading.Thread(target=CONTROL.couple, args=("manual",), daemon=True).start()
            return self._json(200, {"ok": True, "code": "coupling"})
        if path == "/control/tasks/kill":
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": {"message": "bad json"}})
            res = CONTROL.kill_task(body.get("id"))
            return self._json(200 if res.get("ok") else 404, res)
        if path == "/control/tasks/abort-vm":
            try:
                body = json.loads(raw or b"{}") if raw else {}
            except Exception:
                body = {}
            res = CONTROL.abort_vm_tasks(vm_req_id=body.get("id") if isinstance(body, dict) else None)
            status = {"not_ready": 409, "abort_unsupported": 501, "abort_failed": 502}.get(res.get("code"), 200)
            return self._json(status, res)
        if path == "/control/slots/erase":
            try:
                body = json.loads(raw or b"{}")
            except Exception:
                return self._json(400, {"error": {"message": "bad json"}})
            res = CONTROL.erase_slot(body.get("slot"))
            status = {"bad_slot": 400, "not_ready": 409, "slot_erase_failed": 502}.get(res.get("code"), 200)
            return self._json(status, res)
        if path == "/control/server/restart":
            res = CONTROL.restart_server()
            status = {"not_ready": 409, "attached": 409, "busy": 409}.get(res.get("code"), 200)
            return self._json(status, res)
        if path == "/v1/streams/lookup":
            # Upstream llama.cpp WebUI probes this on every chat switch and tab focus;
            # none of our backends maintain server-side stream registries.
            return self._json(200, [])
        if path.startswith("/v1") or path.startswith("/models"):
            req_summary = ""
            task_meta = {}
            if raw and (path.endswith("/chat/completions") or path.endswith("/responses")):
                try:
                    payload = json.loads(raw)
                    st = CONTROL.status()
                    orig_model = payload.get("model")
                    if path.endswith("/chat/completions") and st["stage"] == "ready":
                        payload["model"] = st["live_model"]
                    if path.endswith("/chat/completions") and payload.get("stream"):
                        eng = ((st.get("server") or {}).get("engine") or "").lower()
                        if eng in ("vllm", "sglang", "infernix", "ninfer") or (st.get("stage") == "attached" and payload.get("timings_per_token")):
                            so = payload.get("stream_options")
                            if so is None:
                                payload["stream_options"] = {"include_usage": True}
                            elif isinstance(so, dict) and "include_usage" not in so:
                                so["include_usage"] = True
                    CONTROL.note_outgoing_model(payload.get("model"))
                    CONTROL.touch()
                    if path.endswith("/chat/completions"):
                        raw = json.dumps(payload).encode()
                    parts = ["model=%r" % payload.get("model")]
                    if orig_model and orig_model != payload.get("model"):
                        parts.append("from=%r" % orig_model)
                    parts.append("stream=%s" % bool(payload.get("stream")))
                    msg_n = 0
                    if isinstance(payload.get("messages"), list):
                        msg_n = len(payload["messages"])
                        parts.append("msgs=%d" % msg_n)
                    elif isinstance(payload.get("input"), list):
                        msg_n = len(payload["input"])
                        parts.append("items=%d" % msg_n)
                    tool_n = len(payload["tools"]) if isinstance(payload.get("tools"), list) else 0
                    if tool_n:
                        parts.append("tools=%d" % tool_n)
                    req_summary = " ".join(parts)
                    task_meta = {
                        "model": payload.get("model") or "",
                        "stream": bool(payload.get("stream")),
                        "msgs": msg_n,
                        "tools": tool_n,
                    }
                except Exception as e:
                    CONTROL.emit("proxy", "warn", "request inspect/rewrite skipped: %r" % e)
            return self._proxy(raw, req_summary=req_summary, task_meta=task_meta)
        return self._json(404, {"error": {"message": "no such route", "path": path}})


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A browser that drops a kept-alive connection (a closed tab, a reload) is not
        # an error; a traceback for each one buried the log. Everything else still is.
        if isinstance(sys.exc_info()[1], ConnectionError):
            return
        super().handle_error(request, client_address)


def main() -> int:
    global CONTROL, ARGS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=int(os.environ.get("FRONTEND_PORT", 3020)))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--backend", default=os.environ.get("FRONTEND_BACKEND"),
                    help="rehearsals only (--mock, --fake-provision): an OpenAI-compatible "
                         "engine to chat with, e.g. scripts/dev_stub.py at http://127.0.0.1:8099")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--mock", action="store_true",
                    help="rehearsal with a ledger that is never written: no WSL, no Colab, no CU")
    ap.add_argument("--mock-speed", type=float, default=1.0,
                    help="with --mock, provisioning runs this much faster than the ~24 s rehearsal")
    ap.add_argument("--fake-provision", action="store_true",
                    help="real control plane, but frontend/fake_provision.py instead of Colab")
    ap.add_argument("--fake-vm", default=None, metavar="URL",
                    help="with --mock/--fake-provision: the rehearsal VM serves here (e.g. "
                         "scripts/dev_stub.py), so coupling, the machine block and link loss "
                         "can be rehearsed too")
    ap.add_argument("--session", default=os.environ.get("COLABLLM_SESSION", "colabllm"))
    ap.add_argument("--wsl-distro", default=os.environ.get("COLABLLM_WSL", "Ubuntu"))
    ap.add_argument("--budget-cu", type=float, default=200.0,
                    help="CU in the plan month; the rail shows what is left")
    ap.add_argument("--idle-stop-min", type=int, default=20,
                    help="stop the VM after this many minutes without chat traffic")
    ap.add_argument("--max-session-h", type=float, default=6.0)
    ap.add_argument("--state-dir", default=None,
                    help="where ledger.json lives (default ~/.colabllm)")
    ap.add_argument("--external-endpoint", default=os.environ.get("COLABLLM_EXTERNAL"),
                    help="proxy /v1/* straight to an endpoint that is already running "
                         "(no Colab, no CU, no auto-stop): e.g. http://127.0.0.1:11435/v1")
    ap.add_argument("--external-key", default=os.environ.get("COLABLLM_EXTERNAL_KEY"))
    ap.add_argument("--external-model", default=None,
                    help="label to show in the rail for --external-endpoint")
    ap.add_argument("--no-browser", action="store_true",
                    default=os.environ.get("COLABLLM_NO_BROWSER") == "1",
                    help="do not open the page in the browser (a real start opens it)")
    ap.add_argument("--browser", action="store_true",
                    help="open the page even in a rehearsal (--mock, --fake-provision)")
    ap.add_argument("--no-shortcut", action="store_true",
                    default=os.environ.get("COLABLLM_NO_SHORTCUT") == "1",
                    help="do not put a desktop shortcut down on the first real start")
    ap.add_argument("--quiet", action="store_true",
                    default=os.environ.get("COLABLLM_QUIET") == "1",
                    help="hide debug-level per-line server logs (verbose is on by default)")
    ARGS = ap.parse_args()
    if os.name == "nt" and sys.stdout is None:
        # pythonw.exe -- the desktop shortcut: the server runs windowless (run_windowless)
        return run_windowless(ARGS)
    if ProvisionControl is None:
        print("!! cannot import frontend/control.py: %r" % _CONTROL_IMPORT_ERROR,
              file=sys.stderr)
        return 2
    if ARGS.mock:
        # fake_provision.py reads its pacing from the environment it inherits
        os.environ.setdefault("COLABLLM_FAKE_SECONDS",
                              "%.1f" % (24.0 / max(0.1, ARGS.mock_speed)))
    if ARGS.fake_vm and (ARGS.mock or ARGS.fake_provision):
        os.environ["COLABLLM_FAKE_VM_URL"] = ARGS.fake_vm
    CONTROL = ProvisionControl(os.path.dirname(HERE), session=ARGS.session,
                               distro=ARGS.wsl_distro, budget_cu=ARGS.budget_cu,
                               idle_stop_min=ARGS.idle_stop_min,
                               max_session_h=ARGS.max_session_h,
                               fake=ARGS.mock or ARGS.fake_provision,
                               state_dir=ARGS.state_dir, persist_ledger=not ARGS.mock,
                               external=ARGS.external_endpoint,
                               external_key=ARGS.external_key,
                               external_model=ARGS.external_model,
                               # rehearsal only: where the Colab guide starts (missing,
                               # no_python, signed_out, expired, connected)
                               fake_colab=os.environ.get("COLABLLM_FAKE_COLAB"),
                               verbose=not ARGS.quiet)
    mode = ("mock (nothing billed, nothing written)" if ARGS.mock
            else "rehearsal" if ARGS.fake_provision else "colab")
    CONTROL.emit("ctrl", "info", "startup: mode=%s host=%s:%d session=%s idle_stop=%dm budget=%.0fCU verbose=%s"
                 % (mode, ARGS.host, ARGS.port, ARGS.session, ARGS.idle_stop_min,
                    ARGS.budget_cu, not ARGS.quiet))
    print("[fe] control    %s (idle stop %d min, budget %.0f CU)"
          % (mode, ARGS.idle_stop_min, ARGS.budget_cu), flush=True)
    if ARGS.external_endpoint:
        print("[fe] external   %s (nothing billed, nothing auto-stopped)"
              % ARGS.external_endpoint, flush=True)
    if not os.path.isfile(os.path.join(UPSTREAM, "index.html")):
        print("!! upstream/index.html missing -- the vendored WebUI build is not here",
              file=sys.stderr)
        return 2
    url = page_url(ARGS)
    rehearsal = ARGS.mock or ARGS.fake_provision
    if os.name == "nt":
        try:
            # started from a terminal, its window is "colabllm" in the taskbar, not the
            # interpreter's path (the desktop shortcut's start has no window at all)
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW("colabllm")
        except Exception:                                 # noqa: BLE001 - cosmetic
            pass
    if app_answers(url):
        # A second start -- the desktop shortcut clicked again: the page is what was
        # wanted, and a second server on the port would be the wrong answer
        print("[fe] colabllm is already running at %s" % url, flush=True)
        if wants_browser(ARGS, rehearsal):
            webbrowser.open(url)
        return 0
    print("[fe] shell      %s   <- open this in your browser" % url, flush=True)
    print("[fe] webui      %s?embed=1" % url, flush=True)
    if ARGS.backend:
        print("[fe] backend    %s (rehearsal chat)" % ARGS.backend, flush=True)
    httpd = Server((ARGS.host, ARGS.port), Handler)
    # bound, so the page can be asked for now; it is answered once serve_forever runs
    if not ARGS.no_shortcut and not rehearsal and not ARGS.external_endpoint:
        import shortcut
        threading.Thread(target=shortcut.ensure_once, args=(CONTROL.state_dir,),
                         kwargs={"log": lambda line: print(line, flush=True)},
                         daemon=True).start()
    if wants_browser(ARGS, rehearsal):
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    httpd.serve_forever()                  # returns only for the page's Quit
    httpd.server_close()
    print("[fe] closed from the page (Quit)", flush=True)
    return 0


def run_windowless(args) -> int:
    """Windows, started by pythonw.exe -- what the desktop shortcut runs: no console,
    and so no window, which is the point. The server is started from here as python.exe
    with CREATE_NO_WINDOW. It keeps a console nobody sees, and the wsl.exe and
    PowerShell calls it makes share that console, so none of them flashes a window
    (under pythonw each would open its own). Its output goes to server.log in the state
    folder, as the macOS app's does; the previous start's is kept as server.log.1. It is
    closed from the page (Quit), or in Task Manager. A second start while it runs only
    opens the page."""
    url = page_url(args)
    if app_answers(url):
        if wants_browser(args, args.mock or args.fake_provision):
            webbrowser.open(url)
        return 0
    state = args.state_dir or os.path.join(os.path.expanduser("~"), ".colabllm")
    os.makedirs(state, exist_ok=True)
    log = os.path.join(state, "server.log")
    try:
        if os.path.exists(log):
            os.replace(log, log + ".1")
    except OSError:
        pass                                   # still held open somewhere: append to it
    exe = os.path.join(os.path.dirname(sys.executable), "python.exe")
    if not os.path.exists(exe):
        exe = sys.executable
    with open(log, "a", encoding="utf-8") as out:
        subprocess.Popen([exe, os.path.abspath(__file__)] + sys.argv[1:],
                         cwd=os.path.dirname(HERE), stdin=subprocess.DEVNULL,
                         stdout=out, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"),
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def webui_ctx(server: dict, default: int) -> int:
    """The context the WebUI's meter shows: one conversation's ceiling. A cache larger
    than the model's position window (native, or YaRN's) holds more conversations, not
    a longer one -- the 27B recipe keeps two 400K conversations in an 819K cache."""
    n_ctx = int((server or {}).get("cache_max_tokens") or default)
    window = ((server or {}).get("context") or {}).get("max_positions")
    return min(n_ctx, int(window)) if window else n_ctx


def page_url(args) -> str:
    """The page's address: a server bound to every interface is still opened on loopback."""
    host = "127.0.0.1" if args.host in ("", "0.0.0.0", "::") else args.host
    return "http://%s:%d/" % (host, args.port)


def wants_browser(args, rehearsal: bool) -> bool:
    """A real start opens the page -- that is what starting colabllm, or clicking its
    shortcut, is for. A rehearsal does not unless --browser says so (tests start many),
    nor does --no-browser, nor a Linux session without a display."""
    if args.no_browser:
        return False
    if rehearsal and not args.browser:
        return False
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY")
                                                 or os.environ.get("WAYLAND_DISPLAY")):
        return False
    return True


def app_answers(url: str) -> bool:
    """colabllm itself, already on this address: its /control/status answers, with the
    shape only this app gives it (another program on the port is not us)."""
    try:
        with urllib.request.urlopen(url + "control/status", timeout=1.5) as r:
            data = json.loads(r.read())
        return isinstance(data, dict) and "stage" in data and "colab" in data
    except (OSError, ValueError):
        return False


if __name__ == "__main__":
    raise SystemExit(main())
