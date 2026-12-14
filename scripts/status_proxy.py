#!/usr/bin/env python3
"""ColabLLM VM-side /v1/status telemetry & zero-buffering pass-through proxy.

Sits on 127.0.0.1:$PORT in front of engines that do not implement ColabLLM's
/v1/status contract (llama-server, vllm serve), which listen on 127.0.0.1:$BACKEND_PORT.

Provides:
  - GET /v1/status: live nvidia-smi (5s cache), RAM, disk, context/concurrency,
    activity (requests, in_flight, last_request_at), and active VM request IDs.
  - POST /v1/colabllm/abort: closes stuck loopback TCP socket(s) to the backend,
    triggering immediate cancellation (e.g. llama-server SERVER_TASK_TYPE_CANCEL)
    even for orphaned Cloudflare-524 connections without reloading the model.
  - Zero-buffering SSE & HTTP pass-through for all other paths (/health, /v1/*, /slots, ...).
"""
from __future__ import annotations

import argparse
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time

SERVER_STARTED = int(time.time())
MACHINE_CACHE_TTL_S = 5.0
ENGRAM_STATE_FILE = "/content/engram-warm.json"
ENGRAM_WARM_LOG = "/content/llamacpp-warm.log"

_LOCK = threading.Lock()
_MACHINE_CACHE = {"at": 0.0, "data": None}
_ENGRAM_RATE = {"pid": None, "at": 0.0, "pos": 0, "rate_mbs": None}
_ACTIVITY = {"requests": 0, "in_flight": 0, "last_request_at": None}
_ACTIVE: dict[str, dict] = {}
_LAST_TIMINGS: dict | None = None
_REQ_SEQ = 0

_FIRST_RESP_EVENTS = (
    "response.output_text.delta",
    "response.reasoning_text.delta",
    "response.custom_tool_call_input.delta",
    "response.function_call_arguments.delta",
)


def _synthesize_timings(
    usage: dict | None,
    t_start: float,
    t_first: float | None,
    t_end: float,
) -> dict | None:
    """Build llama.cpp's `timings` block from OpenAI `usage` + wall clocks."""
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
    if t_first is not None:
        prompt_ms = max(0.0, (t_first - t_start) * 1000.0)
        pred_ms = max(0.0, (t_end - t_first) * 1000.0)
    else:
        total_ms = max(0.0, (t_end - t_start) * 1000.0)
        prompt_ms = total_ms if pred_n == 0 else 0.0
        pred_ms = total_ms if pred_n > 0 else 0.0
    if pred_n > 0 and pred_ms < 0.1:
        pred_ms = max(0.1, (t_end - t_start) * 1000.0)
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


def _has_gen_delta(ev: dict) -> bool:
    choices = ev.get("choices")
    if isinstance(choices, list) and choices:
        c0 = choices[0] or {}
        if isinstance(c0, dict):
            d = c0.get("delta")
            if isinstance(d, dict) and (
                d.get("content") or d.get("reasoning_content")
                or d.get("reasoning") or d.get("tool_calls")
            ):
                return True
    if ev.get("type") in _FIRST_RESP_EVENTS and ev.get("delta"):
        return True
    return False


def _inject_include_usage(body: bytes) -> bytes:
    """Ask vLLM streaming /v1/chat/completions to emit final `usage` unless opted out."""
    if not body:
        return body
    try:
        payload = json.loads(body)
    except ValueError:
        return body
    if not isinstance(payload, dict) or not payload.get("stream"):
        return body
    so = payload.get("stream_options")
    if isinstance(so, dict):
        if "include_usage" in so:
            return body
        so["include_usage"] = True
    elif so is None:
        payload["stream_options"] = {"include_usage": True}
    else:
        return body
    return json.dumps(payload).encode("utf-8")

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8091
API_KEY: str | None = None
NO_AUTH = False


def _num(s: str):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def probe_machine() -> dict:
    """Live GPU/RAM/disk telemetry (5s cache so active generation stays fresh)."""
    now = time.time()
    with _LOCK:
        if _MACHINE_CACHE["data"] is not None and now - _MACHINE_CACHE["at"] < MACHINE_CACHE_TTL_S:
            return _MACHINE_CACHE["data"]
    d: dict = {"at": int(now)}
    try:
        row = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,"
             "temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4,
        ).stdout.strip().splitlines()[0]
        parts = [x.strip() for x in row.split(",")]
        if len(parts) == 6:
            d["gpu"] = {
                "name": parts[0],
                "used_mib": _num(parts[1]),
                "total_mib": _num(parts[2]),
                "util_pct": _num(parts[3]),
                "temp_c": _num(parts[4]),
                "power_w": _num(parts[5]),
            }
        else:
            d["gpu"] = None
    except Exception:
        d["gpu"] = None
    try:
        info = {}
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                k, _, v = line.partition(":")
                if k in ("MemTotal", "MemAvailable", "Cached", "Buffers", "SReclaimable") and v.split():
                    info[k] = int(v.split()[0]) * 1024
        if info.get("MemTotal"):
            total_b = info["MemTotal"]
            avail_b = info.get("MemAvailable", 0)
            used_b = max(0, total_b - avail_b)
            cached_b = info.get("Cached", 0) + info.get("Buffers", 0) + info.get("SReclaimable", 0)
            cached_b = min(cached_b, max(0, total_b - used_b))
            d["ram"] = {
                "used_gib": round(used_b / 2 ** 30, 1),
                "cached_gib": round(cached_b / 2 ** 30, 1),
                "total_gib": round(total_b / 2 ** 30, 1),
            }
        else:
            d["ram"] = None
    except Exception:
        d["ram"] = None
    try:
        target = "/content" if os.path.isdir("/content") else "/"
        du = shutil.disk_usage(target)
        d["disk"] = {
            "free_gib": round(du.free / 2 ** 30, 1),
            "total_gib": round(du.total / 2 ** 30, 1),
        }
    except Exception:
        d["disk"] = None
    engram = probe_engram(now)
    if engram is not None:
        d["engram"] = engram
    with _LOCK:
        _MACHINE_CACHE["at"] = now
        _MACHINE_CACHE["data"] = d
    return d


def _read_dd_pos(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/fdinfo/0", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("pos:"):
                    return int(line.split(":", 1)[1].strip())
    except Exception:
        return None
    return None


def _find_dd_pid(eng_path: str, hint_pid: int | None = None) -> tuple[int | None, str]:
    """Return (pid, method) of an active dd process reading eng_path, if any."""
    candidates: list[int] = []
    if hint_pid and isinstance(hint_pid, int):
        candidates.append(hint_pid)
    try:
        for name in os.listdir("/proc"):
            if name.isdigit():
                p = int(name)
                if p not in candidates:
                    candidates.append(p)
    except Exception:
        pass
    want = f"if={eng_path}"
    for pid in candidates:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                raw = fh.read()
            if not raw:
                continue
            args = [a.decode("utf-8", "replace") for a in raw.split(b"\x00") if a]
            if not args or os.path.basename(args[0]) != "dd":
                continue
            if want in args:
                method = "O_DIRECT" if "iflag=direct" in args else "buffered"
                return pid, method
        except Exception:
            continue
    return None, ""


def probe_engram(now: float | None = None) -> dict | None:
    """Return live Engram RAM cache state when LLAMACPP_ENGRAM_FILE is active."""
    engram_file = (os.environ.get("LLAMACPP_ENGRAM_FILE") or "").strip()
    if not engram_file:
        return None
    model_dir = (os.environ.get("MODEL_DIR") or "").strip()
    eng_path = engram_file if os.path.isabs(engram_file) else os.path.join(model_dir, engram_file)
    try:
        st_file = os.stat(eng_path)
    except OSError:
        return None
    total_bytes = st_file.st_size
    if total_bytes <= 0:
        return None
    now = time.time() if now is None else now
    total_gib = round(total_bytes / 2 ** 30, 1)
    fname = os.path.basename(eng_path)

    saved: dict = {}
    try:
        if os.path.isfile(ENGRAM_STATE_FILE):
            with open(ENGRAM_STATE_FILE, encoding="utf-8", errors="replace") as fh:
                obj = json.load(fh)
            if isinstance(obj, dict) and obj.get("file") == eng_path:
                saved = obj
    except Exception:
        saved = {}

    hint_pid = saved.get("pid") if isinstance(saved.get("pid"), int) else None
    dd_pid, dd_method = _find_dd_pid(eng_path, hint_pid=hint_pid)
    if dd_pid is not None:
        pos = _read_dd_pos(dd_pid)
        if pos is None:
            pos = 0
        pos = max(0, min(pos, total_bytes))
        pct = round(100.0 * pos / total_bytes, 1)
        warmed_gib = round(pos / 2 ** 30, 1)
        rate_mbs = None
        with _LOCK:
            prev = _ENGRAM_RATE
            if prev["pid"] == dd_pid and now > prev["at"] and pos >= prev["pos"]:
                dt = now - prev["at"]
                if dt >= 1.0:
                    inst = (pos - prev["pos"]) / (dt * 1e6)
                    if inst > 0.1:
                        rate_mbs = round(inst, 1)
                        prev["rate_mbs"] = rate_mbs
                    else:
                        rate_mbs = prev.get("rate_mbs")
                    prev["at"] = now
                    prev["pos"] = pos
                else:
                    rate_mbs = prev.get("rate_mbs")
            else:
                prev["pid"] = dd_pid
                prev["at"] = now
                prev["pos"] = pos
                prev["rate_mbs"] = None
        if rate_mbs is None:
            started_at = saved.get("started_at")
            if isinstance(started_at, (int, float)) and now > started_at and pos > 0:
                rate_mbs = round(pos / ((now - started_at) * 1e6), 1)
        eta_s = None
        if rate_mbs and rate_mbs > 0.5 and pos < total_bytes:
            eta_s = int((total_bytes - pos) / (rate_mbs * 1e6))
        return {
            "state": "warming",
            "done": False,
            "file": fname,
            "warmed_gib": warmed_gib,
            "total_gib": total_gib,
            "pct": pct,
            "rate_mbs": rate_mbs,
            "eta_s": eta_s,
            "method": dd_method or saved.get("method") or "O_DIRECT",
        }

    saved_state = saved.get("state")
    if saved_state == "warm":
        elapsed = saved.get("elapsed_s")
        rate_mbs = None
        if isinstance(elapsed, (int, float)) and elapsed > 0:
            rate_mbs = round(total_bytes / (elapsed * 1e6), 1)
        return {
            "state": "warm",
            "done": True,
            "file": fname,
            "warmed_gib": total_gib,
            "total_gib": total_gib,
            "pct": 100.0,
            "elapsed_s": int(elapsed) if isinstance(elapsed, (int, float)) else None,
            "rate_mbs": rate_mbs,
            "method": saved.get("method") or "O_DIRECT",
        }
    if saved_state == "skipped":
        return {
            "state": "skipped",
            "done": False,
            "file": fname,
            "warmed_gib": 0.0,
            "total_gib": total_gib,
            "pct": 0.0,
            "reason": saved.get("reason") or "low_ram",
            "need_gib": saved.get("need_gib"),
            "avail_gib": saved.get("avail_gib"),
        }

    # Fallback: parse /content/llamacpp-warm.log if written after the Engram file was placed
    try:
        if os.path.isfile(ENGRAM_WARM_LOG) and os.path.getmtime(ENGRAM_WARM_LOG) >= st_file.st_mtime - 5:
            with open(ENGRAM_WARM_LOG, encoding="utf-8", errors="replace") as fh:
                lines = [ln.strip() for ln in fh if ln.strip()]
            if lines:
                last = lines[-1]
                m_warm = re.search(r"warmed\s+\d+\s+GiB\s+Engram\s+into\s+RAM\s+cache\s+in\s+(\d+)s", last)
                if m_warm:
                    el = int(m_warm.group(1))
                    return {
                        "state": "warm",
                        "done": True,
                        "file": fname,
                        "warmed_gib": total_gib,
                        "total_gib": total_gib,
                        "pct": 100.0,
                        "elapsed_s": el,
                        "rate_mbs": round(total_bytes / (max(1, el) * 1e6), 1),
                        "method": "O_DIRECT",
                    }
                m_skip = re.search(r"skipping\s+Engram\s+RAM\s+warm\s+\(need\s+(\d+)\s+GiB,\s+avail\s+(\d+)\s+GiB\)", last)
                if m_skip:
                    return {
                        "state": "skipped",
                        "done": False,
                        "file": fname,
                        "warmed_gib": 0.0,
                        "total_gib": total_gib,
                        "pct": 0.0,
                        "reason": "low_ram",
                        "need_gib": int(m_skip.group(1)),
                        "avail_gib": int(m_skip.group(2)),
                    }
    except Exception:
        pass

    return {
        "state": "cold",
        "done": False,
        "file": fname,
        "warmed_gib": 0.0,
        "total_gib": total_gib,
        "pct": 0.0,
    }


def _env_int(name: str, default=None):
    raw = (os.environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _build_status() -> dict:
    eng = (os.environ.get("ENGINE") or "llamacpp").strip().lower()
    if eng == "llamacpp":
        max_ctx = _env_int("LLAMACPP_CONTEXT")
        serving = _env_int("LLAMACPP_SLOTS", 1)
        vis_on = os.environ.get("LLAMACPP_VISION", "0") == "1"
    elif eng == "vllm":
        max_ctx = _env_int("VLLM_MAX_LEN")
        serving = _env_int("VLLM_MAX_SEQS", 1)
        vis_on = os.environ.get("VISION", "0") == "1"
    elif eng == "sglang":
        max_ctx = _env_int("SGLANG_CONTEXT")
        serving = _env_int("SGLANG_MAX_RUNNING", 4)
        vis_on = os.environ.get("VISION", "0") == "1"
    elif eng == "infernix":
        max_ctx = _env_int("INFERNIX_CONTEXT", 1048576)
        serving = _env_int("INFERNIX_CONCURRENCY", 2)
        vis_on = os.environ.get("INFERNIX_VISION", os.environ.get("VISION", "0")) == "1"
    elif eng == "ninfer":
        max_ctx = _env_int("NINFER_CONTEXT", 131072)
        serving = _env_int("NINFER_CONCURRENCY", 2)
        vis_on = os.environ.get("NINFER_VISION", os.environ.get("VISION", "0")) == "1"
    else:
        max_ctx = _env_int("CACHE_SIZE")
        serving = _env_int("CONCURRENCY", 1)
        vis_on = os.environ.get("VISION", "0") == "1"

    now = time.time()
    with _LOCK:
        activity = dict(_ACTIVITY)
        last_timings = dict(_LAST_TIMINGS) if _LAST_TIMINGS else None
        active = [
            {
                "id": item["id"],
                "path": item["path"],
                "started_at": item["started_at"],
                "elapsed_s": round(max(0.0, now - item["started_at"]), 1),
            }
            for item in _ACTIVE.values()
        ]
    return {
        "service": "colabllm",
        "engine": eng,
        "model": os.environ.get("MODEL_ID") or None,
        "recipe": os.environ.get("RECIPE") or None,
        "started": SERVER_STARTED,
        "uptime_s": int(now) - SERVER_STARTED,
        "context": {"native": max_ctx, "yarn_factor": 0, "max_positions": max_ctx},
        "concurrency": {"serving": serving, "requested": serving},
        "vision": {"enabled": vis_on, "available": vis_on, "error": None},
        "activity": activity,
        "last_timings": last_timings,
        "active_requests": active,
        "machine": probe_machine(),
    }


def _close_conn(conn: http.client.HTTPConnection, resp=None) -> None:
    socks = []
    if conn is not None:
        s = getattr(conn, "sock", None)
        if s is not None:
            socks.append(s)
    if resp is not None:
        fp = getattr(resp, "fp", None)
        raw = getattr(fp, "raw", None)
        for obj in (raw, fp):
            s = getattr(obj, "_sock", None)
            if s is not None:
                socks.append(s)
    for sock in socks:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass
    if resp is not None:
        try:
            resp.close()
        except Exception:
            pass
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


def abort_active(req_id: str | None = None, abort_all: bool = False) -> list[str]:
    targets = []
    with _LOCK:
        for k, item in list(_ACTIVE.items()):
            if abort_all or (req_id and k == req_id):
                item["aborted"] = True
                targets.append((k, item.get("_abort")))
    killed = []
    for k, fn in targets:
        killed.append(k)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    return killed


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Keep status_proxy.log concise (errors & abort events only).
        pass

    def _authorized(self) -> bool:
        if NO_AUTH or not API_KEY:
            return True
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
            return hmac.compare_digest(tok, API_KEY)
        xkey = (self.headers.get("X-Api-Key") or "").strip()
        if xkey:
            return hmac.compare_digest(xkey, API_KEY)
        return False

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n > 0 else b""

    def _handle_control(self) -> bool:
        path = self.path.split("?")[0]
        if self.command == "GET" and path == "/v1/status":
            if not self._authorized():
                self._send_json(401, {"error": {"message": "missing or bad API key",
                                                "type": "invalid_request_error"}})
                return True
            self._send_json(200, _build_status())
            return True
        if self.command == "POST" and path == "/v1/colabllm/abort":
            raw = self._read_body()
            if not self._authorized():
                self._send_json(401, {"error": {"message": "missing or bad API key",
                                                "type": "invalid_request_error"}})
                return True
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                body = {}
            req_id = body.get("id") if isinstance(body, dict) else None
            abort_all = bool(body.get("all")) if isinstance(body, dict) else False
            if not req_id and not abort_all:
                abort_all = True
            killed = abort_active(req_id=req_id, abort_all=abort_all)
            print("[status_proxy] aborted %d VM backend request(s): %s"
                  % (len(killed), ", ".join(killed) or "none"), flush=True)
            self._send_json(200, {"ok": True, "aborted": killed, "count": len(killed)})
            return True
        return False

    def _forward(self) -> None:
        if self._handle_control():
            return
        body = self._read_body()
        path_only = self.path.split("?")[0]
        is_chat = self.command == "POST" and path_only.endswith("/chat/completions")
        is_gen = (self.command == "POST"
                  and path_only.endswith(("/chat/completions", "/responses", "/completions")))
        eng = (os.environ.get("ENGINE") or "llamacpp").strip().lower()
        if is_chat and eng in ("vllm", "sglang", "infernix", "ninfer"):
            body = _inject_include_usage(body)
        t_start = time.perf_counter()

        conn = http.client.HTTPConnection(BACKEND_HOST, BACKEND_PORT, timeout=1800)
        resp_box = [None]
        vm_req_id = None
        if is_gen:
            global _REQ_SEQ
            now = time.time()
            with _LOCK:
                _REQ_SEQ += 1
                vm_req_id = "vm-%d" % _REQ_SEQ
                _ACTIVITY["requests"] += 1
                _ACTIVITY["in_flight"] += 1
                _ACTIVITY["last_request_at"] = now
                _ACTIVE[vm_req_id] = {
                    "id": vm_req_id,
                    "path": path_only,
                    "started_at": now,
                    "aborted": False,
                    "_abort": lambda c=conn, rb=resp_box: _close_conn(c, rb[0]),
                }

        fwd_headers = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in ("host", "connection", "keep-alive", "transfer-encoding", "proxy-connection"):
                continue
            fwd_headers[k] = v
        if body:
            fwd_headers["Content-Length"] = str(len(body))
        fwd_headers["Host"] = f"{BACKEND_HOST}:{BACKEND_PORT}"
        fwd_headers["Connection"] = "close"

        headers_sent = False
        try:
            conn.request(self.command, self.path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()
            resp_box[0] = resp
            if vm_req_id:
                with _LOCK:
                    already_aborted = bool((_ACTIVE.get(vm_req_id) or {}).get("aborted"))
                if already_aborted:
                    _close_conn(conn, resp)
                    raise ConnectionAbortedError("aborted")
            ctype = resp.getheader("Content-Type") or ""
            is_sse = "text/event-stream" in ctype.lower()

            self.send_response(resp.status)
            has_cc = False
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in ("content-length", "transfer-encoding", "connection", "keep-alive"):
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

            if is_sse:
                t_first = None
                t_last = None
                saw_timings = False
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    out_line = line
                    if is_gen and line.startswith(b"data: {"):
                        try:
                            ev = json.loads(line[6:])
                        except ValueError:
                            ev = None
                        if isinstance(ev, dict):
                            now_p = time.perf_counter()
                            if isinstance(ev.get("timings"), dict):
                                saw_timings = True
                                with _LOCK:
                                    global _LAST_TIMINGS
                                    _LAST_TIMINGS = dict(ev["timings"])
                            if _has_gen_delta(ev):
                                if t_first is None:
                                    t_first = now_p
                                t_last = now_p
                            elif is_chat and isinstance(ev.get("choices"), list) and ev["choices"]:
                                c0 = ev["choices"][0] or {}
                                if isinstance(c0, dict) and c0.get("finish_reason") is not None:
                                    t_last = t_last or now_p
                            usage = ev.get("usage")
                            if usage is None and isinstance(ev.get("response"), dict):
                                usage = ev["response"].get("usage")
                            if isinstance(usage, dict) and not saw_timings:
                                end_p = t_last if (t_last is not None and (t_first is None or t_last > t_first)) else now_p
                                syn = _synthesize_timings(usage, t_start, t_first, end_p)
                                if syn is not None:
                                    saw_timings = True
                                    with _LOCK:
                                        _LAST_TIMINGS = dict(syn)
                                    if is_chat:
                                        ev["timings"] = syn
                                        eol = b"\r\n" if line.endswith(b"\r\n") else b"\n"
                                        out_line = b"data: " + json.dumps(ev, separators=(",", ":")).encode("utf-8") + eol
                    self.wfile.write(out_line)
                    self.wfile.flush()
            else:
                if is_gen and "application/json" in ctype.lower() and resp.status == 200:
                    raw_out = resp.read()
                    try:
                        obj = json.loads(raw_out)
                    except ValueError:
                        obj = None
                    if isinstance(obj, dict):
                        if isinstance(obj.get("timings"), dict):
                            with _LOCK:
                                _LAST_TIMINGS = dict(obj["timings"])
                        else:
                            usage = obj.get("usage")
                            if isinstance(usage, dict):
                                syn = _synthesize_timings(usage, t_start, None, time.perf_counter())
                                if syn is not None:
                                    with _LOCK:
                                        _LAST_TIMINGS = dict(syn)
                                    if is_chat:
                                        obj["timings"] = syn
                                        raw_out = json.dumps(obj, separators=(",", ":")).encode("utf-8")
                    self.wfile.write(raw_out)
                    self.wfile.flush()
                else:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # Client disconnected: immediately sever loopback socket so backend cancels the slot
            _close_conn(conn, resp_box[0])
        except Exception as exc:
            _close_conn(conn, resp_box[0])
            was_aborted = False
            if vm_req_id:
                with _LOCK:
                    was_aborted = bool((_ACTIVE.get(vm_req_id) or {}).get("aborted"))
            if not headers_sent:
                if was_aborted:
                    self._send_json(499, {"error": {"message": "Request aborted on VM proxy.",
                                                    "type": "task_aborted"}})
                else:
                    self._send_json(502, {"error": {"message": "backend error: %r" % exc,
                                                    "type": "upstream_error"}})
        finally:
            _close_conn(conn, resp_box[0])
            if is_gen:
                with _LOCK:
                    _ACTIVITY["in_flight"] = max(0, _ACTIVITY["in_flight"] - 1)
                    _ACTIVITY["last_request_at"] = time.time()
                    if vm_req_id:
                        _ACTIVE.pop(vm_req_id, None)

    do_GET = _forward
    do_POST = _forward
    do_PUT = _forward
    do_DELETE = _forward
    do_OPTIONS = _forward
    do_HEAD = _forward


class StatusProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    global BACKEND_HOST, BACKEND_PORT, API_KEY, NO_AUTH
    ap = argparse.ArgumentParser(description="ColabLLM VM /v1/status & streaming proxy")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--backend-host", default="127.0.0.1")
    ap.add_argument("--backend-port", type=int, default=8091)
    ap.add_argument("--key-file", default=os.environ.get("KEY_FILE", "/content/api-key.txt"))
    args = ap.parse_args()

    BACKEND_HOST = args.backend_host
    BACKEND_PORT = args.backend_port
    NO_AUTH = os.environ.get("COLABLLM_NO_AUTH", "0") == "1"
    if not NO_AUTH and args.key_file and os.path.exists(args.key_file):
        try:
            API_KEY = open(args.key_file, encoding="utf-8").read().strip() or None
        except OSError as exc:
            print("[status_proxy] could not read key file: %r" % exc, flush=True)

    srv = StatusProxyServer((args.host, args.port), ProxyHandler)
    print("[status_proxy] listening on %s:%d -> %s:%d (auth=%s)"
          % (args.host, args.port, BACKEND_HOST, BACKEND_PORT, bool(API_KEY and not NO_AUTH)),
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
