#!/usr/bin/env python3
"""The control plane behind the shell's right rail -- the real one.

The shell asks five questions and nothing else:

    status()                     what should the rail draw
    select(recipe, confirm)      start paying for a card
    cancel()                     forget a confirmation that was never given
    stop(reason)                 stop paying for a card
    couple()                     find the service that is running, and attach to it

Everything expensive lives behind that seam: the Colab CLI (native or in WSL),
the CU ledger, the confirmation gate, the idle auto-stop, and the endpoint the
chat page is proxied to once the box is up.

The Colab guide
    A new user has no Colab CLI and no sign-in, so the rail opens with a guide
    (frontend/colab_setup.py): install google-colab-cli, sign in with Google once
    (the CLI's own OAuth client, through a loopback redirect), then the balance.
    Nothing that needs Colab runs before that, and Start is refused until it is done.

Where it runs
    Everything that talks to Colab is Python, run with the CLI's own interpreter
    wherever the guide found it: natively -- Windows, macOS, Linux -- or inside WSL.
    scripts/provision.py does up / down / fetch / sessions through the CLI itself
    (scripts/colab_cmd.py: the `colab` command minus the Unix-only console that
    kills it on Windows), so no step needs bash, WSL, or GNU coreutils.

Why the confirmation gate
    Selecting a recipe is the moment billing starts. A bare click therefore
    returns `confirm_required` with the numbers (CU/h, ETA, cost of the load,
    what is left this month); only `confirm: true` starts the job.

Why an idle auto-stop, a keep-alive only while in use, and a stop on failure
    A100 High-RAM is 6.77 CU/h and the plan is ~200 CU/month, so 29.5 h. An
    idle session left open overnight is a month of work, so `idle_stop_min`
    (default 20) after the last chat request the VM is stopped and the reason
    is written into the ledger. The opposite failure is just as real: Colab
    never counts chat through the tunnel as use, and it reclaimed boxes whose
    service was up 22-25 minutes after their last kernel execution -- one of
    them 40 s after a successful keep-alive ping, so the ping alone is not use
    either. So while the box is in use -- a chat inside that idle window -- it
    is pinged every 3 minutes, and every 10 its kernel runs scripts/heartbeat.py
    (scripts/colab_keepalive.py --heartbeat): one line of the box's health,
    kept on the VM and here (~/.colabllm/heartbeat.jsonl), and the kernel use
    Colab counts. Never otherwise: no daemon, nothing that outlives this
    process, and an idle box is left to the idle stop or to Colab. A job that fails after `assign` is stopped too: `up` stops nothing
    on its way out, and a failed run whose VM keeps billing is worse than no
    run at all.

Coupling to a service that is already running
    A box can be up without this process having started it -- `up` by hand, a
    frontend restart, another tool. couple() finds it: `colab sessions` says
    whether our session is live, and the VM's own files say where the service
    is and what its key is. Those files come through `colab download` (the
    contents API), never `colab exec`: exec goes through the kernel and was
    seen to hang for minutes. Everything after that is HTTP through the tunnel
    -- /health every 20 s, /v1/status every 60 s (launch parameters, activity,
    and the box's VRAM/RAM/disk) -- so a coupled rail needs no Colab CLI on its hot
    path. When the tunnel stops answering the VM is asked again (a restarted
    serve.sh means a new quick-tunnel hostname), and when the session is gone
    its billing is closed.

    An adopted box is billed from the VM's own uptime, not from the moment we
    noticed it. Its idle auto-stop follows the server's request log when the
    server keeps one, because a client talking to the tunnel directly is
    activity this process never sees; a server that keeps no log gets no idle
    stop at all. Stopping a box someone is using is worse than showing its cost.

Adopt, never duplicate
    Provisioning goes through scripts/provision.py -> scripts/restore.py, which
    re-attaches to an existing assignment rather than creating a second one
    (that is what restore.py exists for: a pruned local session record once cost
    a duplicate VM).

Words are the shell's job
    The rail is drawn in English, Chinese or Japanese, so nothing here writes a
    sentence for it: `note` and `foot` are {"k": key, "a": args} and answers
    carry a `code`. shell.html owns every string in all three languages. Log
    lines stay raw -- they are what provision.py printed.

Rehearsal
    `fake=True` swaps provision.py for frontend/fake_provision.py, which
    emits the same log lines in ~24 s. That is how this file is exercised
    without a card: colabllm.py --fake-provision, or --mock with a ledger that is
    never written. COLABLLM_FAKE_VM_URL=<a local endpoint> makes the rehearsal
    VM "serve" there, so coupling, link loss and rediscovery can be rehearsed too.
"""
from __future__ import annotations

import collections
import ctypes
import http.client
import json
import math
import os
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

# --------------------------------------------------------------------------- #
# recipes                                                                     #
# --------------------------------------------------------------------------- #

# The registry (recipes.json, read through scripts/recipe.py) is the one list of
# what can run where: the rail offers exactly its entries, and a pick sends only the
# recipe id to provision.py, which resolves everything else from the same file. Each
# number carries {v, measured, src}, so the rail can tell a measurement from an
# estimate without a word of it living here.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recipe as registry  # noqa: E402
from colab_setup import ColabSetup  # noqa: E402

REGISTRY = registry.load()
RECIPES = registry.flat(REGISTRY)
GPUS = [{k: g.get(k) for k in ("id", "card", "accelerator", "variant", "shape", "vram_gb", "ram_gb",
                               "cu_per_hour", "facts")} for g in REGISTRY["gpus"]]
MODELS = [{k: m.get(k) for k in ("id", "name", "params", "quant", "native_ctx", "vision",
                                 "bytes", "uncensored")} for m in REGISTRY["models"]]

# --------------------------------------------------------------------------- #
# the provisioning stages, and how the rail should pace them                   #
# --------------------------------------------------------------------------- #

# (progress floor, progress ceiling) per stage, and the seconds it usually takes
STAGE_SPAN = {"requesting": (0.0, 8.0), "uploading": (8.0, 14.0),
              "bootstrapping": (14.0, 60.0), "loading": (60.0, 98.0)}
STAGE_SECS = {"requesting": 120.0, "uploading": 120.0,
              "bootstrapping": 330.0, "loading": 300.0}

# /content/STATUS stages (bootstrap.sh, then serve.sh) -> the rail stage they belong to
VM_STAGES = {"probing": "bootstrapping", "flushing": "bootstrapping",
             "runtime": "bootstrapping", "weights": "bootstrapping",
             "env": "bootstrapping", "bootstrapped": "bootstrapping",
             "loading": "loading", "ready": "loading",
             "serve_failed": "loading", "serve_timeout": "loading",
             "ready_no_tunnel": "loading"}
VM_ACTIVE_STAGES = frozenset({
    "probing", "flushing", "runtime", "weights", "env", "bootstrapped", "loading", "ready",
})
VM_FAIL_STAGES = frozenset({"serve_failed", "serve_timeout", "ready_no_tunnel"})
RESUME_POLL_S = 15.0

# stages only move forward, so a relayed `stage=probing` line cannot drag the
# rail back from loading to bootstrapping while progress stays at 60%
STAGE_ORDER = ["idle", "requesting", "uploading", "bootstrapping", "loading", "ready"]

# A ledger session no frontend closed is billed up to the last heartbeat plus this.
# An unattended VM was reclaimed within 25 minutes (2026-09-26), but Colab's
# documented idle limit is ~90: a ledger may overstate a dead session, never
# understate it (docs/RUNBOOK.md).
STALE_GRACE_S = 90 * 60

# coupling cadence: cheap HTTP through the tunnel, the Colab CLI only when that fails
LINK_EVERY_S = 20            # /health while an endpoint is live
STATUS_EVERY_S = 20          # /v1/status: launch, activity, VRAM/RAM/disk, the last reply's speed
LINK_FAILS_TO_ASK_VM = 3     # then ask the VM where the service is now
SESSIONS_EVERY_S = 300       # `colab sessions` while nothing is coupled
NO_ADOPT_AFTER_STOP_S = 120  # a box we just stopped is not re-adopted while it goes
BALANCE_EVERY_S = 300        # the account's real CU balance, from Colab
KEEPALIVE_EVERY_S = 180      # the ping while in use: cheap, and it heals the CLI's record
KEEPALIVE_FIRST_S = 30       # a fresh session's first ping, or a retry until one succeeds
# The heartbeat is the use Colab counts (scripts/heartbeat.py on the kernel). Boxes went
# 22-25 min after their last kernel execution, so every 10 min leaves room for a failure,
# which is retried a minute later.
HEARTBEAT_EVERY_S = 600
HEARTBEAT_RETRY_S = 60
HEARTBEAT_LOG_MAX = 2 * 2 ** 20  # ~/.colabllm/heartbeat.jsonl, then one .1 generation
# `colab sessions` has been seen to leave out a live box for a few seconds (the CLI then
# prunes its record: docs/MEASURED.md), so one listing without our box is not proof it
# is gone. Two, this far apart, are.
GONE_AFTER_S = 60

NO_ENDPOINT = {"base": None, "key": None, "key_pending": False}
# code: the last /health answer through the tunnel (None: no answer at all; 530 is
# Cloudflare with no connector, 502 a connector whose server does not answer)
NO_LINK = {"ok": None, "latency_ms": None, "fails": 0, "checked_at": None,
           "code": None, "ok_at": None, "down_since": None}
NO_HOLD = {"holding": False, "at": None, "ok": None, "err": None}
# at: the last heartbeat that came back; ok/err: the last attempt; data: its line
NO_BEAT = {"at": None, "ok": None, "err": None, "data": None, "tried_at": None}
ENDPOINT_ID = re.compile(r"^[A-Za-z0-9-]+$")

SESSION_LINE = re.compile(
    r"^\s*\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hw>[^|\n]+)"
    r"(?:\s*\|\s*Shape:\s*(?P<shape>[^|\n]+))?"
    r"(?:\s*\|\s*Variant:\s*(?P<variant>[^|\n]+))?", re.M)


def _note(key: str, **args) -> dict:
    """A sentence for the rail, as data -- shell.html words it in the viewer's language."""
    return {"k": key, "a": args}


def _sanitize(text: str) -> str:
    return text.replace("\x00", "").replace("\r", "")


def _wsl_path(win_path: str) -> str:
    """E:\\models\\colabllm -> /mnt/e/models/colabllm (WSL sees the same files)."""
    p = os.path.abspath(win_path).replace("\\", "/")
    m = re.match(r"^([A-Za-z]):/(.*)$", p)
    return "/mnt/%s/%s" % (m.group(1).lower(), m.group(2)) if m else p


def _root_of(base: str) -> str:
    """`http://host/v1` -> `http://host`.

    The rail shows the endpoint the way a human writes it (with /v1), but the
    proxy appends the *incoming* path, which already starts with /v1 -- so the
    base it forwards to must be the root, or every request becomes /v1/v1/...
    """
    trimmed = base.rstrip("/")
    return trimmed[:-3] if trimmed.endswith("/v1") else trimmed


def _is_loopback(url: str) -> bool:
    return (urllib.parse.urlsplit(url).hostname or "") in ("127.0.0.1", "localhost", "::1")


def _tunnel_view(st: dict) -> dict:
    """The rail's tunnel fold: is the public address answering, and when it is not,
    which part stopped. /health through the tunnel says *that* it stopped; a
    heartbeat taken since (over Colab's own channel, scripts/heartbeat.py) says
    *what*. Colab taking the machine back ends the session instead, with its own
    note, so it is not a cause here.

    state: none | checking | up | down. cause, while down: checking (no heartbeat
    since the first miss yet) | tunnel_process (cloudflared is not running on the
    box) | server (the model server is not answering there) | local_path (the
    address answers the box itself, so the way from here is the problem) |
    tunnel_edge (cloudflared runs but its address does not answer anyone) |
    vm_unreachable (the box does not answer over Colab either)."""
    link, hb = st.get("link") or {}, st.get("heartbeat") or {}
    base = (st.get("endpoint") or {}).get("base")
    if st.get("stage") not in ("ready", "attached") or not base:
        return {"state": "none"}
    view = {"url": _root_of(base), "latency_ms": link.get("latency_ms"),
            "checked_at": link.get("checked_at"), "ok_at": link.get("ok_at"),
            "fails": link.get("fails") or 0, "code": link.get("code"),
            "down_since": link.get("down_since"), "cause": None,
            "beat_at": hb.get("at"), "beat_err": hb.get("err") if hb.get("ok") is False else None,
            "beat": None}
    d = hb.get("data") or {}
    if d:
        sv, tn = d.get("server") or {}, d.get("tunnel") or {}
        view["beat"] = {"server_proc": sv.get("proc"), "server_health": sv.get("health"),
                        "tunnel_proc": tn.get("proc"), "public": tn.get("public"),
                        "public_ms": tn.get("ms")}
    if link.get("ok") is not False:
        view["state"] = "up" if link.get("ok") else "checking"
        return view
    view["state"] = "down"
    if st.get("stage") == "attached":
        return view                       # not our box: nothing to ask over Colab
    since = link.get("down_since") or 0
    if d and (hb.get("at") or 0) >= since:
        sv, tn = d.get("server") or {}, d.get("tunnel") or {}
        if tn.get("proc") is False:
            view["cause"] = "tunnel_process"
        elif sv.get("proc") is False or sv.get("health") != 200:
            view["cause"] = "server"
        elif tn.get("public") == 200:
            view["cause"] = "local_path"
        else:
            view["cause"] = "tunnel_edge"
    elif hb.get("ok") is False and (hb.get("tried_at") or 0) >= since:
        view["cause"] = "vm_unreachable"
    else:
        view["cause"] = "checking"
    return view


_DOH_CACHE: dict[str, tuple[str, float]] = {}
_DOH_LOCK = threading.Lock()
_DOH_TTL_S = 120.0


def _doh_resolve_trycloudflare(host: str, timeout: float = 4.0) -> str | None:
    """Resolve a fresh *.trycloudflare.com hostname via Cloudflare DoH (1.1.1.1) when the
    OS resolver has negative-cached NXDOMAIN during quick-tunnel DNS propagation."""
    h = (host or "").strip().lower().rstrip(".")
    if not h.endswith(".trycloudflare.com"):
        return None
    now = time.time()
    with _DOH_LOCK:
        hit = _DOH_CACHE.get(h)
        if hit and now - hit[1] < _DOH_TTL_S:
            return hit[0]
    req = urllib.request.Request(
        "https://1.1.1.1/dns-query?name=%s&type=A" % urllib.parse.quote(h),
        headers={"Accept": "application/dns-json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        for ans in data.get("Answer") or []:
            if ans.get("type") == 1 and ans.get("data"):
                ip = str(ans["data"]).strip()
                with _DOH_LOCK:
                    _DOH_CACHE[h] = (ip, time.time())
                return ip
    except Exception:
        return None
    return None


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that dials a DoH-resolved IP while keeping full TLS SNI + cert verification."""
    def __init__(self, host, port=None, resolved_ip: str | None = None, **kwargs):
        super().__init__(host, port=port, **kwargs)
        self._resolved_ip = resolved_ip

    def connect(self):
        if not self._resolved_ip:
            return super().connect()
        sock = socket.create_connection((self._resolved_ip, self.port), self.timeout, self.source_address)
        if self._tunnel_host:
            self.sock = sock
            self._tunnel()
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def __init__(self, resolved_ip: str, context=None):
        super().__init__(context=context)
        self._resolved_ip = resolved_ip

    def https_open(self, req):
        ip = self._resolved_ip
        return self.do_open(
            lambda host, **kw: _PinnedHTTPSConnection(host, resolved_ip=ip, **kw),
            req,
            context=self._context,
        )


def urlopen_with_doh(req, timeout: float = 10.0):
    """urllib.request.urlopen with Cloudflare 1.1.1.1 DoH fallback for *.trycloudflare.com
    hosts when the local OS DNS cache returns gaierror (NXDOMAIN negative cache)."""
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.URLError as exc:
        if not isinstance(getattr(exc, "reason", None), socket.gaierror):
            raise
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or "").lower()
        if parts.scheme != "https" or not host.endswith(".trycloudflare.com"):
            raise
        ip = _doh_resolve_trycloudflare(host)
        if not ip:
            raise
        opener = urllib.request.build_opener(_PinnedHTTPSHandler(ip, context=ssl.create_default_context()))
        return opener.open(req, timeout=timeout)


def _http_json(url: str, key: str | None = None, timeout: float = 10.0):
    """GET from the live endpoint -> (HTTP status or 0, parsed JSON or None, ms)."""
    req = urllib.request.Request(url)
    if key:
        req.add_header("Authorization", "Bearer " + key)
    t0 = time.time()
    try:
        with urlopen_with_doh(req, timeout=timeout) as r:
            body = r.read()
            ms = (time.time() - t0) * 1000.0
            try:
                return r.status, json.loads(body), ms
            except ValueError:
                return r.status, None, ms
    except urllib.error.HTTPError as e:
        return e.code, None, (time.time() - t0) * 1000.0
    except Exception:
        return 0, None, None


def _needs_sign_in(out: str) -> bool:
    """The Colab CLI stopped to ask for a sign-in (no token, or a dead one): with no
    terminal to answer it, the command failed -- and the Colab guide should know."""
    return "To authorize colab-cli" in out or "Enter the authorization code" in out


def _session_vram_gb(hardware: str, shape: str | None = None, endpoint: str | None = None) -> int | None:
    hw = (hardware or "").upper()
    sh = (shape or "").lower()
    ep = (endpoint or "").lower()
    if hw == "T4":
        return 16
    if hw == "L4":
        return 24
    if hw == "A100":
        return 80 if ("high" in sh or "hm" in sh or "-hm-" in ep) else 40
    if hw == "G4":
        return 96
    if hw == "H100":
        return 80
    if hw == "V6E1":
        return 32
    if hw == "V5E1":
        return 16
    return None


def _fitting_recipes(session: dict, recipes: list | None = None) -> list:
    """Runnable recipe IDs that fit a live Colab VM, exact-tier matches first."""
    recs = [r for r in (recipes if recipes is not None else RECIPES) if r.get("runnable")]
    hw = (session.get("hardware") or "").upper()
    sh = (session.get("shape") or "").lower()
    ep = (session.get("endpoint") or "").lower()
    variant = (session.get("variant") or ("TPU" if hw in ("V5E1", "V6E1") else "GPU")).upper()
    vram = _session_vram_gb(hw, sh, ep)
    if not vram or hw in ("NONE", "CPU"):
        return []
    is_hm = "high" in sh or "hm" in sh or "-hm-" in ep

    exact = []
    compatible = []
    for r in recs:
        r_var = (r.get("variant") or "GPU").upper()
        if r_var != variant:
            continue
        r_acc = (r.get("accelerator") or "").upper()
        r_vram = int(r.get("vram_gb") or 0)
        if r_vram > vram:
            continue
        # T4 (sm_75 Turing) needs T4-safe FP16/AWQ recipes; Ampere+/Blackwell/Hopper quants don't run on it
        if hw == "T4" and r_acc != "T4":
            continue
        # Blackwell-only NVFP4 checkpoints and Infernix/NInfer (sm_120a) require G4
        r_eng = str((r.get("env") or {}).get("ENGINE") or "").lower()
        if hw != "G4" and (r_eng in ("infernix", "ninfer") or (r_acc == "G4" and "nvfp4" in (r.get("id") or "").lower())):
            continue
        # vLLM QSA NVFP4 KV cache is SM89/90/100-only (not supported on G4 sm_120)
        r_kv = str((r.get("env") or {}).get("VLLM_KV_DTYPE") or "").lower()
        if hw == "G4" and r_kv == "nvfp4":
            continue
        if r_acc == hw:
            if hw == "A100":
                if (is_hm and r.get("shape") == "hm") or (not is_hm and r.get("shape") != "hm"):
                    exact.append(r)
                elif is_hm:
                    compatible.append(r)
            else:
                exact.append(r)
        else:
            compatible.append(r)
    exact.sort(key=lambda r: not bool(r.get("verified")))
    compatible.sort(key=lambda r: not bool(r.get("verified")))
    return [r["id"] for r in exact] + [r["id"] for r in compatible]


def _parse_sessions(out: str) -> list:
    """`colab sessions` prints `[name] endpoint | Hardware: A100 | Shape: High-RAM | Variant: GPU`.

    The old pattern only counted lines that *start* with an accelerator name, so
    a live A100 read as 0 billing instances -- the one number that must not lie.
    """
    found = []
    for m in SESSION_LINE.finditer(out):
        hw = m.group("hw").strip()
        shape = (m.group("shape") or "").strip() or None
        variant = (m.group("variant") or "").strip().upper() or ("TPU" if hw.upper() in ("V5E1", "V6E1") else "GPU")
        rec = {
            "name": m.group("name"),
            "endpoint": m.group("endpoint"),
            "hardware": hw,
            "shape": shape,
            "variant": variant,
        }
        rec["vram_gb"] = _session_vram_gb(hw, shape, rec["endpoint"])
        rec["fitting_recipes"] = _fitting_recipes(rec)
        found.append(rec)
    if not found:        # an older CLI printed one accelerator per line
        for m in re.finditer(r"^\s*(A100|T4|L4|H100|G4|V5E1|V6E1)\b", out, re.M):
            hw = m.group(1)
            variant = "TPU" if hw in ("V5E1", "V6E1") else "GPU"
            rec = {"name": None, "endpoint": None, "hardware": hw, "shape": None, "variant": variant}
            rec["vram_gb"] = _session_vram_gb(hw)
            rec["fitting_recipes"] = _fitting_recipes(rec)
            found.append(rec)
    return found


def _num(text: str):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None                      # nvidia-smi says "[N/A]"


def _local_machine(path: str) -> dict:
    """This PC, for an endpoint that runs on it (a local llama-server): the same
    shape api_server reports for its own box."""
    d = {"at": int(time.time()), "local": True, "gpu": None, "ram": None, "disk": None,
         "uptime_s": None}
    try:
        kwargs = {"creationflags": 0x08000000} if os.name == "nt" else {}
        row = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,"
             "temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, **kwargs).stdout.strip().splitlines()[0]
        name, used, total, util, temp, power = [x.strip() for x in row.split(",")]
        d["gpu"] = {"name": name, "used_mib": _num(used), "total_mib": _num(total),
                    "util_pct": _num(util), "temp_c": _num(temp), "power_w": _num(power)}
    except Exception:
        pass
    try:
        if os.name == "nt":
            class _MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = _MemoryStatus()
            ms.dwLength = ctypes.sizeof(ms)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            total, avail = ms.ullTotalPhys, ms.ullAvailPhys
        else:
            info = {}
            with open("/proc/meminfo") as fh:
                for line in fh:
                    k, _, v = line.partition(":")
                    info[k] = int(v.split()[0]) * 1024
            total, avail = info["MemTotal"], info["MemAvailable"]
        d["ram"] = {"used_gib": round((total - avail) / 2 ** 30, 1),
                    "total_gib": round(total / 2 ** 30, 1)}
    except Exception:
        pass
    try:
        du = shutil.disk_usage(path)
        d["disk"] = {"free_gib": round(du.free / 2 ** 30, 1), "total_gib": round(du.total / 2 ** 30, 1)}
    except Exception:
        pass
    return d


class Control:
    """status() / select() / cancel() / stop() / couple() -- the shell's whole contract."""

    def __init__(self, root: str, *, session: str = "colabllm", distro: str = "Ubuntu",
                 budget_cu: float = 200.0, idle_stop_min: int = 20,
                 max_session_h: float = 6.0, fake: bool = False,
                 state_dir: str | None = None, persist_ledger: bool = True,
                 external: str | None = None, external_key: str | None = None,
                 external_model: str | None = None, fake_colab: str | None = None,
                 verbose: bool = True, echo_logs: bool = True):
        self.root = os.path.abspath(root)
        self.session = session
        self.distro = distro
        self.fake = fake
        self.verbose = bool(verbose)
        self.echo_logs = bool(echo_logs)
        self.fake_vm = (os.environ.get("COLABLLM_FAKE_VM_URL") or "").rstrip("/") or None
        if not fake:
            self.fake_vm = None
        self.fake_vm_down = False
        # An endpoint that is already running -- a local llama-server, someone
        # else's box, anything OpenAI-compatible. Nothing here is billed and
        # nothing here is ever stopped automatically: we did not start it.
        self.external = external.rstrip("/") if external else None
        self.budget_cu = float(budget_cu)
        self.idle_stop_min = int(idle_stop_min)
        self.max_session_h = float(max_session_h)
        # A rehearsal must never write into the money ledger: without this, a
        # fake run that nobody stopped leaves an "open session" behind and the
        # rail charges CU for a VM that was never created.
        if state_dir:
            self.state_dir = state_dir
        elif fake:
            self.state_dir = os.path.join(self.root, ".tmp", "state-rehearsal")
        else:
            self.state_dir = os.path.join(os.path.expanduser("~"), ".colabllm")
        self.ledger_path = os.path.join(self.state_dir, "ledger.json")
        self.observed_rates_path = os.path.join(self.state_dir, "observed_rates.json")
        self.persist_ledger = persist_ledger
        self.observed_rates = self._load_observed_rates()
        self.local_key = self._local_key()

        self.lock = threading.RLock()
        self.log_cond = threading.Condition(self.lock)
        self.proc = None
        self.vm_req_procs = {}
        self.vm_req_cancels = set()
        self.vm_req_groups = {}
        self.vm_req_seq = 0
        self._alert_seq = 0
        self._alert_stop = threading.Event()
        self.job_recipe = None
        self.job_started = 0.0
        self.stage_started = 0.0
        self.last_activity = time.time()
        self.stop_wanted = False
        self.log = collections.deque(maxlen=400)
        self.log_entries = collections.deque(maxlen=2000)
        self.log_seq = 0
        self._last_balance_log = None
        # The Colab CLI -- is it here, is it signed in, as whom: the rail's Colab guide.
        # Its commands go through _wsl_run (late-bound: a test that swaps _wsl_run for
        # canned answers swaps these too). A rehearsal plays the guide from `fake_colab`.
        self.colab = ColabSetup(self.root, distro=distro,
                                fake=(fake_colab or "connected") if fake else None,
                                runner=lambda argv, timeout: self._wsl_run(argv, timeout),
                                log=self._log, on_connected=self._after_connect)
        self.started_here = False       # this process ran the job that holds the box
        self.reusing_vm = False         # job targets an already-live VM (hot-swap or resumed apply)
        self.saw_ready = False          # provision.py printed READY; awaiting tunnel verification
        self.charge_started = 0.0       # when this process took charge: job or adoption
        self.coupling = False
        self.no_adopt_until = 0.0
        self.server_last_request = 0.0  # from the server's own request log
        self.last_session_count = None
        # our assignment's endpoint, remembered from `colab sessions`: when the CLI
        # drops its local record the line reads `[?] <endpoint>`, and this is how
        # that line is still recognised as ours
        self.known_endpoint = None
        self.keepalive_busy = False
        self.sessions_failed = False
        self.absent_since = None        # first listing without our box, since the last with it
        self.downing = False            # `down` is running: nothing new may start meanwhile
        self.restarting_server = False  # `restart_server` is bouncing serve.sh on live VM
        self.active_tasks: dict[str, dict] = {}
        self.task_seq = 0
        # Bumped by every stop, job start and let-go: a coupling that began before one
        # of those must not write its (now stale) findings over what happened since.
        self.epoch = 0

        self.ledger = self._load_ledger()
        # An open session at startup was opened by a frontend that is gone: it
        # crashed or was closed with a box up, and that VM may still be billing.
        # If couple() then finds the box alive, it takes the entry over.
        self.stale = bool(self.ledger.get("open")) and not self.external
        # the endpoint that entry was for, so a `[?]` line for it is still ours
        open_op = self.ledger.get("open") or {}
        ep = open_op.get("endpoint")
        if ep and ENDPOINT_ID.match(ep):
            self.known_endpoint = ep
        saved_idle = open_op.get("idle_stop_min")
        if isinstance(saved_idle, int) and not isinstance(saved_idle, bool):
            max_idle_min = max(360, int(round(self.max_session_h * 60)))
            if 0 <= saved_idle <= max_idle_min:
                self.idle_stop_min = saved_idle
        gpus_live, recipes_live = self._catalog_with_observed_rates()
        self.state = {
            "stage": "idle",
            "progress": 0.0,
            "note": _note("idle.pick"),
            "foot": _note("foot.control"),
            "selected": None,
            "live_model": None,
            # live measurements, when something measures them; the reference
            # numbers live in `measured` and are never passed off as these
            "metrics": None,
            "recipes": recipes_live,
            "gpus": gpus_live,
            "models": MODELS,
            "vm_cu_rates": self._build_vm_cu_rates(),
            "os_alert": None,
            "budget_cu": self.budget_cu,
            "cu_used": 0.0,
            "cu_left": self.budget_cu,
            "session_hours": 0.0,
            "idle_stop_min": self.idle_stop_min,
            "idle_left_s": None,
            "idle_policy": "frontend",   # frontend | server | off
            "max_session_h": self.max_session_h,
            "endpoint": dict(NO_ENDPOINT),
            "adopted": False,
            "link": dict(NO_LINK),
            "server": None,              # the last /v1/status
            "server_at": None,
            "machine": None,             # VRAM / RAM / disk of the box serving the model
            "machine_at": None,
            "machine_source": None,      # server | local
            "vm": None,                  # our session is live, its service is not up
            "billing": {"count": None, "sessions": [], "raw": "", "checked_at": None,
                        "ok": None},
            # the keep-alive: held while the box is in use, and when Colab last heard it
            "keepalive": dict(NO_HOLD),
            "heartbeat": dict(NO_BEAT),
            # the account's real balance and burn rate, from Colab (scripts/colab_ccu.py):
            # it counts every session on the account, which a local ledger cannot
            "balance": None,
            "cli": {"wsl": distro, "colab": "unknown", "where": None, "root": _wsl_path(self.root),
                    "command": None, "checked_at": None},
            "confirm": None,
            "vm_request": None,
            "vm_requests": [],
            "fake": fake,
            "outgoing_model": None,
        }
        self._refresh_money()
        if self.external:
            with self.lock:
                self.state.update(
                    stage="attached", progress=100.0,
                    live_model=external_model or "external",
                    note=_note("attached"),
                    endpoint={"base": self.external, "key": external_key, "key_pending": False},
                    foot=_note("foot.external", base=self.external))
        elif self.stale:
            op = self.ledger["open"]
            with self.lock:
                self.state["note"] = _note("ledger.stale", recipe=op.get("recipe"),
                                           start=op.get("start"))
        threading.Thread(target=self._watch, daemon=True).start()
        threading.Thread(target=self._link_loop, daemon=True).start()
        threading.Thread(target=self._probe_cli, daemon=True).start()

    # ---- money ---------------------------------------------------------- #

    def _load_ledger(self) -> dict:
        empty = {"closed_cu": 0.0, "entries": [], "open": None}
        if not self.persist_ledger or not os.path.exists(self.ledger_path):
            return empty
        try:
            with open(self.ledger_path) as fh:
                led = json.load(fh)
            led.setdefault("closed_cu", 0.0)
            led.setdefault("entries", [])
            led.setdefault("open", None)
            return led
        except Exception as exc:
            # Starting from zero silently would forget an open session that may still
            # be billing: keep the file, and say so in the log.
            kept = "%s.corrupt-%d" % (self.ledger_path, int(time.time()))
            try:
                os.replace(self.ledger_path, kept)
            except OSError:
                kept = self.ledger_path
            self._log("!! ledger.json could not be read (%r); kept as %s -- check `colab "
                      "sessions` for a box that may still be billing" % (exc, kept))
            return empty

    def _save_ledger(self) -> None:
        if not self.persist_ledger:
            return
        # under the lock: several threads save, and they share one temporary file
        with self.lock:
            try:
                os.makedirs(self.state_dir, exist_ok=True)
                tmp = self.ledger_path + ".tmp"
                with open(tmp, "w") as fh:
                    json.dump(self.ledger, fh, indent=1)
                os.replace(tmp, self.ledger_path)
            except Exception as exc:
                self._log("!! ledger write failed: %r" % exc)

    def _open_session(self, recipe: dict, endpoint: str | None = None) -> None:
        with self.lock:
            if self.ledger.get("open") and not self.stale:
                return               # an adopted box: its entry already runs
            now = time.time()
            entry = {"start": now, "seen": now, "recipe": recipe["id"],
                     "cu_per_hour": recipe["cu_per_hour"],
                     "idle_stop_min": self.idle_stop_min}
            if endpoint and ENDPOINT_ID.match(endpoint):
                entry["endpoint"] = endpoint
            self.ledger["open"] = entry
        self._save_ledger()

    def _set_applying(self, recipe_id: str, endpoint: str | None, flush: bool,
                      phase: str, started_at: float | None = None) -> None:
        """Persist in-progress recipe apply metadata on ledger['open'] so a server
        restart can pick up provisioning or resume watching bootstrap/serve."""
        changed = False
        with self.lock:
            op = self.ledger.get("open")
            if op is not None:
                prev = op.get("applying") if isinstance(op.get("applying"), dict) else {}
                ep = endpoint if (endpoint and ENDPOINT_ID.match(endpoint)) else (op.get("endpoint") or prev.get("endpoint"))
                if ep and ENDPOINT_ID.match(ep):
                    op["endpoint"] = ep
                op["recipe"] = recipe_id
                op["applying"] = {
                    "recipe": recipe_id,
                    "endpoint": ep,
                    "flush": bool(flush),
                    "phase": phase,
                    "started_at": float(started_at or prev.get("started_at") or time.time()),
                }
                changed = True
        if changed:
            self._save_ledger()

    def _clear_applying(self) -> None:
        changed = False
        with self.lock:
            op = self.ledger.get("open")
            if op is not None and "applying" in op:
                op.pop("applying", None)
                changed = True
        if changed:
            self._save_ledger()

    def _billed_until(self, op: dict) -> float:
        """Now -- or, for a session no running frontend opened, the last heartbeat
        plus Colab's idle prune: the VM cannot have outlived that unattended, and a
        multi-day phantom would eat the whole month's budget."""
        now = time.time()
        if self.stale:
            return min(now, op.get("seen", op["start"]) + STALE_GRACE_S)
        return now

    def _close_session(self, reason: str, billed: bool = True) -> float:
        with self.lock:
            op = self.ledger.get("open")
            if not op:
                return 0.0
            end = self._billed_until(op)
            hours = max(0.0, end - op["start"]) / 3600.0
            cu = (hours * op["cu_per_hour"]) if billed else 0.0
            self.ledger["closed_cu"] = round(self.ledger.get("closed_cu", 0.0) + cu, 4)
            entry = {"start": op["start"], "end": end, "minutes": round(hours * 60, 1),
                     "cu": round(cu, 3), "recipe": op["recipe"],
                     "cu_per_hour": op["cu_per_hour"], "reason": reason}
            if op.get("adopted"):
                entry["adopted"] = True
                entry["start_from"] = op.get("start_from")
            self.ledger["entries"].append(entry)
            self.ledger["entries"] = self.ledger["entries"][-200:]
            self.ledger["open"] = None
            self.stale = False
        self._save_ledger()
        return cu

    def _refresh_money(self) -> None:
        op = self.ledger.get("open")
        used = float(self.ledger.get("closed_cu", 0.0))
        hours = 0.0
        if op:
            hours = max(0.0, self._billed_until(op) - op["start"]) / 3600.0
            used += hours * op["cu_per_hour"]
        with self.lock:
            self.state["cu_used"] = round(used, 3)
            self.state["cu_left"] = round(max(0.0, self.budget_cu - used), 2)
            self.state["session_hours"] = round(hours, 3)

    # ---- the contract ---------------------------------------------------- #

    def _parse_idle_stop_min(self, raw) -> tuple[int, str | None]:
        """Validate an optional idle auto-stop timeout in minutes.

        0 disables idle auto-stop (the max_session_h ceiling still applies);
        positive integers up to max(360, max_session_h * 60) set the idle window.
        """
        if raw is None or raw == "":
            return self.idle_stop_min, None
        if isinstance(raw, bool):
            return self.idle_stop_min, "bad_idle_stop"
        try:
            if isinstance(raw, str):
                s = raw.strip()
                if not s:
                    return self.idle_stop_min, None
                fval = float(s)
            elif isinstance(raw, (int, float)):
                fval = float(raw)
            else:
                return self.idle_stop_min, "bad_idle_stop"
            if not math.isfinite(fval) or int(fval) != fval:
                return self.idle_stop_min, "bad_idle_stop"
            mins = int(fval)
        except Exception:
            return self.idle_stop_min, "bad_idle_stop"
        max_min = max(360, int(round(self.max_session_h * 60)))
        if mins < 0 or mins > max_min:
            return self.idle_stop_min, "bad_idle_stop"
        return mins, None

    def _apply_idle_stop_min_locked(self, minutes: int) -> bool:
        """Update idle_stop_min under self.lock. Returns True if open ledger changed."""
        mins = int(minutes)
        self.idle_stop_min = mins
        self.state["idle_stop_min"] = mins
        led_changed = False
        op = self.ledger.get("open")
        if op is not None and op.get("idle_stop_min") != mins:
            op["idle_stop_min"] = mins
            led_changed = True
        if self.state["stage"] == "ready" and op is not None:
            idle = self._idle_now(time.time())
            self.state["idle_left_s"] = (None if idle is None or self.idle_stop_min <= 0
                                         else int(max(0, self.idle_stop_min * 60 - idle)))
        elif mins <= 0:
            self.state["idle_left_s"] = None
        return led_changed

    def _idle_now(self, now: float):
        """Seconds idle, or None when this box gets no idle stop."""
        if self.idle_stop_min <= 0:
            return None
        policy = self.state.get("idle_policy")
        if policy == "off":
            return None
        last = self.last_activity
        if policy == "server":
            last = max(last, self.server_last_request)
        return now - last

    def _in_use(self, now: float) -> bool:
        """A chat inside the idle-stop window: the only reason to hold the box.

        When idle_stop_min is 0 (disabled by the user), hold the VM alive via
        keepalive/heartbeat until manual stop or max_session_h.
        With a server log that is anyone's chat; without one (policy "off") it is
        chat through this frontend, the only traffic it can see -- a box nobody
        uses through us is then left to Colab rather than held for hours."""
        if self.idle_stop_min <= 0:
            return True
        last = self.last_activity
        if self.state.get("idle_policy") == "server":
            last = max(last, self.server_last_request)
        return now - last < self.idle_stop_min * 60

    def status(self) -> dict:
        self._refresh_money()
        with self.lock:
            # the idle countdown is read here too, not only in the watcher, so a
            # freshly-ready box does not show "—" for up to one watch tick
            if self.state["stage"] == "ready" and self.ledger.get("open"):
                idle = self._idle_now(time.time())
                self.state["idle_left_s"] = (None if idle is None
                                             else int(max(0, self.idle_stop_min * 60 - idle)))
            st = json.loads(json.dumps(self.state))
            op = self.ledger.get("open")
            st["ledger_open"] = op is not None
            st["coupling"] = self.coupling
            st["downing"] = self.downing
            st["restarting_server"] = self.restarting_server
            st["active_tasks_count"] = len(self.active_tasks)
            bal = self.state.get("balance") or {}
            # Colab's own rate when this box is the account's only assignment; the
            # recipe's figure otherwise (Colab's rate is for the whole account)
            rate = (bal.get("rate") if bal.get("rate") and bal.get("assignments") == 1
                    else (op or {}).get("cu_per_hour"))
            st["session_cu"] = round(self.state["session_hours"] * rate, 2) if op and rate else None
        # The VM key is ours to hold, not the browser's: the rail only needs to
        # know that there is one.
        st["endpoint"]["key"] = bool(st["endpoint"].get("key"))
        st["local_key"] = self.local_key         # not the VM's: see _local_key
        st["tunnel"] = _tunnel_view(st)
        with self.lock:
            st["log_tail"] = list(self.log)[-40:]
            st["log_seq"] = self.log_seq
            st["log_verbose"] = self.verbose
        st["colab"] = self.colab.snapshot()
        return st

    def _disk_check_for_recipe(self, recipe: dict, endpoint: str | None) -> dict:
        """Estimate disk space feasibility for running `recipe` on an existing VM."""
        w_fact = (recipe.get("facts") or {}).get("weights") or {}
        w_val = w_fact.get("v")
        if isinstance(w_val, (int, float)) and w_val > 0:
            weights_gib = round(float(w_val), 1)
        elif recipe.get("bytes"):
            weights_gib = round(float(recipe["bytes"]) / (1024 ** 3), 1)
        else:
            weights_gib = 0.0
        need_gib = round(weights_gib + 4.0, 1) if weights_gib > 0 else 4.0

        free_gib = None
        total_gib = None
        # Live disk telemetry comes from the currently attached/managed VM
        is_current = bool(endpoint and self.known_endpoint and endpoint == self.known_endpoint)
        if is_current or not self.known_endpoint:
            mach = self.state.get("machine") or {}
            disk = mach.get("disk") or {}
            if isinstance(disk.get("free_gib"), (int, float)):
                free_gib = round(float(disk["free_gib"]), 1)
            if isinstance(disk.get("total_gib"), (int, float)):
                total_gib = round(float(disk["total_gib"]), 1)
            if free_gib is None:
                hb = (self.state.get("heartbeat") or {}).get("data") or {}
                if isinstance(hb.get("disk_free_gib"), (int, float)):
                    free_gib = round(float(hb["disk_free_gib"]), 1)

        if free_gib is None:
            status = "unknown"
            fits_hotswap = None
            fits_after_flush = None
        else:
            fits_hotswap = free_gib >= need_gib
            # Flushing cached models leaves ~35 GiB for Colab OS + CUDA + Python libs
            usable_after_flush = max(free_gib, round(total_gib - 35.0, 1)) if total_gib else None
            fits_after_flush = (usable_after_flush >= need_gib) if usable_after_flush is not None else True
            if free_gib >= need_gib + 10.0:
                status = "ok"
            elif fits_hotswap:
                status = "tight"
            elif fits_after_flush:
                status = "flush_needed"
            else:
                status = "too_large"
        return {
            "weights_gib": weights_gib,
            "disk_need_gib": need_gib,
            "disk_free_gib": free_gib,
            "disk_total_gib": total_gib,
            "disk_fits": fits_hotswap,
            "disk_after_flush_fits": fits_after_flush,
            "disk_status": status,
        }

    def select(self, recipe_id: str, confirm: bool = False, endpoint: str | None = None,
               flush: bool = False, idle_stop_min=None) -> dict:
        recipe = next((r for r in RECIPES if r["id"] == recipe_id), None)
        if recipe is None:
            return {"ok": False, "code": "unknown_recipe"}
        ep = (endpoint or "").strip() or None
        if ep and not ENDPOINT_ID.match(ep):
            return {"ok": False, "code": "bad_endpoint"}
        if idle_stop_min is not None and idle_stop_min != "":
            parsed_idle, idle_err = self._parse_idle_stop_min(idle_stop_min)
            if idle_err:
                return {"ok": False, "code": idle_err}
            explicit_idle = parsed_idle
        else:
            explicit_idle = None
        # judged on an answer: a Start pressed while the first look is still out waits
        colab = self.colab.settled(15)
        led_changed = False
        with self.lock:
            stage = self.state["stage"]
            if stage == "attached":
                return {"ok": False, "code": "attached", "base": self.external}
            if stage in ("requesting", "uploading", "bootstrapping", "loading", "stopping") \
                    or self.coupling or self.downing:
                # downing: a failed run's box is still being stopped, and restore.py
                # could re-attach to it just before that stop lands
                return {"ok": False, "code": "busy", "stage": "stopping" if self.downing else stage}
            if ep is None and confirm and self.state.get("confirm"):
                # Carry over target endpoint from the pending confirmation card
                if self.state["confirm"].get("recipe") == recipe["id"]:
                    ep = self.state["confirm"].get("existing_endpoint")
            eff_idle = explicit_idle
            if eff_idle is None and confirm and self.state.get("confirm"):
                if self.state["confirm"].get("recipe") == recipe["id"]:
                    c_idle = self.state["confirm"].get("idle_stop_min")
                    if isinstance(c_idle, int) and not isinstance(c_idle, bool):
                        eff_idle = c_idle
            if eff_idle is None:
                eff_idle = self.idle_stop_min
            hotswap = bool(stage == "ready" and ep)
            if stage == "ready" and not hotswap:
                if self.state["live_model"] == recipe["model"] or self.state.get("adopted"):
                    return {"ok": True, "code": "already"}
                return {"ok": False, "code": "stop_first"}
            if self.ledger.get("open") and self.stale:
                # a session the last frontend never closed: stop (and account for)
                # it before a new one opens on top of it
                return {"ok": False, "code": "stale_ledger"}
            if not recipe["runnable"]:
                return {"ok": False, "code": "placeholder", "recipe": recipe["id"]}
            if colab["stage"] != "connected":
                # no CLI, or no sign-in: `up` would fail at its first Colab call
                return {"ok": False, "code": "colab_setup", "stage": colab["stage"]}
            live_sess = None
            if ep:
                live_sess = next(
                    (s for s in (self.state["billing"].get("sessions") or []) if s.get("endpoint") == ep),
                    None,
                )
            bal = self.state.get("balance") or {}
            left = bal["cu"] if bal.get("cu") is not None else self.state["cu_left"]
            need = round(recipe["cu_per_hour"] * ((recipe["eta_min"] + 5) / 60.0), 2)
            if left < max(3.0, need) and not ep:
                return {"ok": False, "code": "budget", "cu_left": round(left, 1),
                        "cu_need": round(need, 1)}
            disk_info = self._disk_check_for_recipe(recipe, ep) if ep else {}
            default_flush = bool(flush) or (not confirm and disk_info.get("disk_status") == "flush_needed")
            warn = {"recipe": recipe["id"], "card": recipe["card"], "model": recipe["model"],
                    "status": recipe["status"],
                    "chat_only": (recipe["facts"].get("responses_api") or {}).get("v") is False,
                    "rate_measured": bool((recipe["facts"].get("cu_per_hour") or {}).get("measured")),
                    "cu_per_hour": recipe["cu_per_hour"],
                    "usd_per_hour": round(recipe["cu_per_hour"] * 0.0999, 2),
                    "eta_min": recipe["eta_min"],
                    "cu_estimate": need,
                    "budget_cu": self.budget_cu,
                    "cu_left": round(left, 2),
                    "cu_left_after": round(left - need, 2),
                    "balance_real": bal.get("cu") is not None,
                    "idle_stop_min": eff_idle,
                    "max_session_h": self.max_session_h,
                    "existing_endpoint": ep,
                    "existing_hardware": (live_sess or {}).get("hardware"),
                    "reuses_vm": bool(ep),
                    "hotswap": hotswap,
                    "current_model": self.state.get("live_model") if hotswap else None,
                    "flush": default_flush,
                    **disk_info}
            if not confirm:
                self.state["confirm"] = warn
                self.emit("ctrl", "info", "select %s (%s · %s, %.2f CU/h%s) -> awaiting confirmation"
                          % (recipe["id"], recipe["card"], recipe["model"], recipe["cu_per_hour"],
                             (", existing VM " + ep) if ep else ""))
                return {"ok": True, "code": "confirm_required", "warning": warn}
            # taken before the lock is released: a second confirmed select (another
            # tab, a double click) must find the stage busy, not start a second VM
            led_changed = self._apply_idle_stop_min_locked(eff_idle)
            self.state.update(stage="requesting", confirm=None)
        if led_changed:
            self._save_ledger()
        idle_lbl = "off" if eff_idle <= 0 else ("%d min" % eff_idle)
        self.emit("ctrl", "info", "confirmed %s %s (%s · %s, %.2f CU/h, eta ~%d min, idle_stop=%s%s)"
                  % (("hotswap on " + ep) if hotswap else (("apply to " + ep) if ep else "start"),
                     recipe["id"], recipe["card"], recipe["model"],
                     recipe["cu_per_hour"], recipe["eta_min"], idle_lbl,
                     ", flush=1" if flush else ""))
        self.ack_alert()
        self._start_job(recipe, endpoint=ep, flush=bool(flush))
        return {"ok": True, "code": "started", "recipe": recipe["id"],
                "endpoint": ep, "hotswap": hotswap, "flush": bool(flush),
                "idle_stop_min": eff_idle}

    def cancel(self) -> dict:
        """Forget a pending confirmation. Nothing was started, so nothing is billed.

        The shell used to clear only its own copy, and the next poll brought the
        card straight back with every recipe button still disabled.
        """
        with self.lock:
            had = self.state.get("confirm")
            self.state["confirm"] = None
        if had:
            self.emit("ctrl", "info", "confirmation cancelled (%s)" % had.get("recipe", "?"))
        return {"ok": True, "code": "cancelled"}

    def stop(self, reason: str = "manual") -> dict:
        self.ack_alert()
        with self.lock:
            stage = self.state["stage"]
            if stage == "attached":
                self.state.update(stage="idle", progress=0.0, live_model=None, metrics=None,
                                  endpoint=dict(NO_ENDPOINT), link=dict(NO_LINK), server=None,
                                  machine=None, note=_note("detached"),
                                  foot=_note("foot.control"))
                self.emit("ctrl", "info", "detached external endpoint")
                return {"ok": True, "code": "detached"}
            if stage == "stopping":
                return {"ok": True, "code": "already_stopping"}
            open_entry = self.ledger.get("open") is not None
            ours_live = any(s.get("ours") for s in self.state["billing"].get("sessions") or [])
            if stage in ("idle", "stopped") and not (open_entry or ours_live):
                return {"ok": True, "code": "nothing_to_stop"}
            # `failed` gets here on purpose: _fail() already ran `down`, and this
            # is the manual retry for when the billing probe still shows a VM.
            running_job = stage in ("requesting", "uploading", "bootstrapping", "loading")
            if self.stale and open_entry and stage in ("idle", "stopped"):
                reason = "stale"
            self.state["stage"] = "stopping"
            self.state["note"] = _note("stopping", reason=reason)
            self.stop_wanted = True
            self.epoch += 1          # a coupling still in flight must not revive this box
            proc = self.proc
        cu = self._close_session(reason)
        self.emit("ctrl", "info", "stopping VM (reason=%s, was=%s, session=%.2f CU)"
                  % (reason, stage, cu))
        if running_job and proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        threading.Thread(target=self._do_stop, args=(reason, cu), daemon=True).start()
        return {"ok": True, "code": "stopping", "reason": reason, "cu": round(cu, 3)}

    def couple(self, why: str = "manual") -> dict:
        """Find the service on our live session and attach the rail to it.

        Also the rediscovery path: a ready rail whose tunnel stopped answering
        calls this to learn the new address (or that the VM is gone).
        """
        colab = None if self.fake else self.colab.settled(15)
        with self.lock:
            if self.coupling:
                return {"ok": True, "code": "coupling"}
            stage = self.state["stage"]
            if stage == "attached":
                return {"ok": False, "code": "attached", "base": self.external}
            if colab is not None and colab["stage"] != "connected":
                return {"ok": False, "code": "colab_setup", "stage": colab["stage"]}
            if stage in ("requesting", "uploading", "stopping"):
                return {"ok": False, "code": "busy", "stage": stage}
            if stage in ("bootstrapping", "loading") and why != "after_ready":
                return {"ok": False, "code": "busy", "stage": stage}
            self.coupling = True
            token = self.epoch
            before = self.state["note"]
            if stage in ("idle", "stopped", "failed") and why in ("manual", "startup"):
                self.state["note"] = _note("coupling")
        try:
            return self._couple(why, token)
        except Exception as exc:
            self._log("!! coupling failed: %r" % exc)
            return {"ok": False, "code": "error", "err": repr(exc)}
        finally:
            with self.lock:
                self.coupling = False
                # nothing found: put back what the rail said before (a stale-ledger
                # warning must survive a startup probe that finds no box)
                if (self.state.get("note") or {}).get("k") == "coupling":
                    self.state["note"] = before

    # ---- helpers the HTTP layer needs ------------------------------------ #

    @staticmethod
    def _machine_from_heartbeat(data: dict) -> dict | None:
        """Convert scripts/heartbeat.py JSON into the state['machine'] schema used by the UI."""
        if not isinstance(data, dict):
            return None
        raw_g = data.get("gpu")
        raw_ram = data.get("ram")
        disk_free = data.get("disk_free_gib")
        disk_total = data.get("disk_total_gib")
        if not raw_g and not raw_ram and disk_free is None:
            return None
        gpu = None
        if isinstance(raw_g, dict):
            gpu = {
                "name": raw_g.get("name") or "GPU",
                "used_mib": raw_g.get("mem_used_mib"),
                "total_mib": raw_g.get("mem_total_mib"),
                "util_pct": raw_g.get("util_pct"),
                "temp_c": raw_g.get("temp_c"),
                "power_w": raw_g.get("power_w"),
            }
        ram = dict(raw_ram) if isinstance(raw_ram, dict) else None
        disk = ({"free_gib": disk_free, "total_gib": disk_total}
                if disk_free is not None else None)
        return {"gpu": gpu, "ram": ram, "disk": disk, "local": False, "source": "heartbeat"}

    # ---- live inference tasks, llama-server slots, and server restart ---- #

    def register_task(self, method: str, path: str, model: str = "", stream: bool = False,
                      msgs: int = 0, tools: int = 0) -> str:
        with self.lock:
            self.task_seq += 1
            tid = "task-%d" % self.task_seq
            self.active_tasks[tid] = {
                "id": tid,
                "method": method,
                "path": path.split("?")[0],
                "model": model or (self.state.get("live_model") or ""),
                "stream": bool(stream),
                "msgs": int(msgs or 0),
                "tools": int(tools or 0),
                "started_at": time.time(),
                "chunks": 0,
                "bytes_out": 0,
                "phase": "waiting",
                "killing": False,
                "_abort": None,
            }
            return tid

    def attach_task_abort(self, task_id: str, abort_fn) -> None:
        fire = False
        with self.lock:
            t = self.active_tasks.get(task_id)
            if t is None:
                return
            t["_abort"] = abort_fn
            if t.get("killing"):
                fire = True
        if fire and callable(abort_fn):
            try:
                abort_fn()
            except Exception:
                pass

    def update_task(self, task_id: str, chunks: int | None = None,
                    bytes_out: int | None = None, phase: str | None = None) -> None:
        with self.lock:
            t = self.active_tasks.get(task_id)
            if t is None:
                return
            if chunks is not None:
                t["chunks"] = chunks
            if bytes_out is not None:
                t["bytes_out"] = bytes_out
            if phase is not None:
                t["phase"] = phase

    def is_task_killing(self, task_id: str) -> bool:
        with self.lock:
            t = self.active_tasks.get(task_id)
            return bool(t and t.get("killing"))

    def finish_task(self, task_id: str) -> None:
        with self.lock:
            self.active_tasks.pop(task_id, None)

    def kill_task(self, task_id: str) -> dict:
        tid = str(task_id or "").strip()
        abort_fn = None
        with self.lock:
            t = self.active_tasks.get(tid)
            if t is None:
                return {"ok": False, "code": "unknown_task", "id": tid}
            t["killing"] = True
            t["phase"] = "killing"
            abort_fn = t.get("_abort")
        if callable(abort_fn):
            try:
                abort_fn()
            except Exception:
                pass
        self.emit("proxy", "warn", "killed active task %s" % tid)
        return {"ok": True, "code": "task_killed", "id": tid}

    def _live_root(self) -> tuple[str | None, str | None]:
        """Return (root_url_without_v1, api_key) when stage is ready/attached, else (None, None)."""
        with self.lock:
            stage = self.state["stage"]
            ep = self.state["endpoint"]
            raw = ep.get("base") or ep.get("url") or (self.external if stage == "attached" else "") or ""
            key = ep.get("key")
        if stage not in ("ready", "attached") or not raw:
            return None, None
        return _root_of(raw), key

    def fetch_slots(self, timeout: float = 4.0) -> tuple[list[dict], bool]:
        """Query llama-server GET /slots when a live endpoint answers it; returns (slots, supported)."""
        root, key = self._live_root()
        if not root:
            return [], False
        code, body, _ = _http_json(root + "/slots", key, timeout=timeout)
        if code != 200 or not isinstance(body, list):
            return [], False
        out = []
        for s in body:
            if not isinstance(s, dict):
                continue
            nt_list = s.get("next_token")
            nt = nt_list[0] if isinstance(nt_list, list) and nt_list and isinstance(nt_list[0], dict) else {}
            out.append({
                "id": s.get("id"),
                "id_task": s.get("id_task"),
                "is_processing": bool(s.get("is_processing")),
                "n_ctx": s.get("n_ctx"),
                "n_prompt_tokens": s.get("n_prompt_tokens"),
                "n_prompt_tokens_processed": s.get("n_prompt_tokens_processed"),
                "n_decoded": nt.get("n_decoded"),
                "n_remain": nt.get("n_remain"),
                "speculative": bool(s.get("speculative")),
            })
        return out, True

    def get_tasks(self, include_slots: bool = True) -> dict:
        now = time.time()
        with self.lock:
            tasks = []
            for t in self.active_tasks.values():
                item = {k: v for k, v in t.items() if not k.startswith("_")}
                item["elapsed_s"] = round(max(0.0, now - float(t.get("started_at") or now)), 1)
                tasks.append(item)
            restarting = self.restarting_server
        tasks.sort(key=lambda x: x.get("started_at", 0))
        slots, slots_ok = self.fetch_slots() if include_slots else ([], False)
        return {
            "ok": True,
            "tasks": tasks,
            "slots": slots,
            "slots_supported": slots_ok,
            "restarting_server": restarting,
        }

    def erase_slot(self, slot_id) -> dict:
        if isinstance(slot_id, bool):
            return {"ok": False, "code": "bad_slot"}
        try:
            sid = int(slot_id)
        except Exception:
            return {"ok": False, "code": "bad_slot"}
        if sid < 0 or sid > 64:
            return {"ok": False, "code": "bad_slot"}
        root, key = self._live_root()
        if not root:
            return {"ok": False, "code": "not_ready"}
        req = urllib.request.Request(
            f"{root}/slots/{sid}?action=erase", data=b"{}", method="POST",
            headers={"Content-Type": "application/json"},
        )
        if key:
            req.add_header("Authorization", "Bearer " + key)
        try:
            with urlopen_with_doh(req, timeout=8.0) as r:
                raw = r.read().decode("utf-8", "replace")
                try:
                    detail = json.loads(raw)
                except ValueError:
                    detail = raw[:200]
                self.emit("ctrl", "info", "erased KV cache on slot %d" % sid)
                return {"ok": True, "code": "slot_erased", "slot": sid, "detail": detail}
        except urllib.error.HTTPError as e:
            return {"ok": False, "code": "slot_erase_failed", "status": e.code}
        except Exception as e:
            return {"ok": False, "code": "slot_erase_failed", "error": repr(e)}

    def abort_vm_tasks(self, vm_req_id: str | None = None) -> dict:
        """Ask VM-side status_proxy.py to close stuck loopback socket(s) to the model server."""
        root, key = self._live_root()
        if not root:
            return {"ok": False, "code": "not_ready"}
        payload = {"id": vm_req_id} if vm_req_id else {"all": True}
        req = urllib.request.Request(
            f"{root}/v1/colabllm/abort",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        if key:
            req.add_header("Authorization", "Bearer " + key)
        try:
            with urlopen_with_doh(req, timeout=8.0) as r:
                body = json.loads(r.read().decode("utf-8", "replace") or "{}")
            cnt = int(body.get("count") or 0)
            self.emit("ctrl", "warn", "aborted %d VM-side backend request(s)" % cnt)
            return {"ok": True, "code": "vm_tasks_aborted", "count": cnt, "aborted": body.get("aborted") or []}
        except urllib.error.HTTPError as e:
            if e.code in (404, 405):
                return {"ok": False, "code": "abort_unsupported"}
            return {"ok": False, "code": "abort_failed", "status": e.code}
        except Exception as e:
            return {"ok": False, "code": "abort_failed", "error": repr(e)}

    def restart_server(self) -> dict:
        """Restart the model server (serve.sh) on the live VM without re-downloading weights."""
        with self.lock:
            if self.state["stage"] != "ready":
                return {"ok": False, "code": "not_ready"}
            if self.external:
                return {"ok": False, "code": "attached"}
            if self.restarting_server or self.coupling or self.downing:
                return {"ok": False, "code": "busy"}
            self.restarting_server = True
            self.state["note"] = _note("stage.loading")
            aborts = [t.get("_abort") for t in self.active_tasks.values() if callable(t.get("_abort"))]
            for t in self.active_tasks.values():
                t["killing"] = True
                t["phase"] = "killing"
        for fn in aborts:
            try:
                fn()
            except Exception:
                pass
        self.emit("ctrl", "warn", "restarting model server on live VM (serve.sh, keeping cached weights)")
        threading.Thread(target=self._run_restart_server, daemon=True).start()
        return {"ok": True, "code": "server_restarting"}

    def _run_restart_server(self) -> None:
        try:
            if self.fake:
                time.sleep(0.5)
                return
            cmd = (
                "import subprocess; "
                "print(subprocess.run(\"nohup bash /content/serve.sh > /content/restart_serve.log 2>&1 & "
                "echo RESTARTING\", shell=True, capture_output=True, text=True).stdout)"
            )
            rc, out = self._wsl_run([self.colab.cli_exe or "colab", "exec", "-s", self.session,
                                     "--timeout", "60", cmd], timeout=75)
            if rc != 0:
                rc, out = self._wsl_run([self.colab.python or sys.executable,
                                         os.path.join(self.root, "scripts", "colab_cmd.py"),
                                         "exec", "-s", self.session, "--timeout", "60", cmd], timeout=75)
            self._log("[fe] restart_server launch rc=%s: %s" % (rc, (out or "").strip()[:160]))
            for _ in range(36):
                time.sleep(5.0)
                with self.lock:
                    if self.stop_wanted or self.downing:
                        return
                res = self.couple("restart_server")
                if res.get("ok"):
                    return
        except Exception as exc:
            self._log("!! restart_server failed: %r" % exc)
        finally:
            with self.lock:
                self.restarting_server = False

    def backend_base(self):
        with self.lock:
            stage = self.state["stage"]
            base = self.state["endpoint"].get("base")
        if self.fake and not self.fake_vm:
            # The rehearsal endpoint is a placeholder host, so keep talking to
            # --backend (the loopback stub) instead of trying to resolve it.
            return None
        if self.external and stage == "attached":
            return _root_of(self.external)
        return _root_of(base) if stage == "ready" and base else None

    def api_key(self):
        return self.state["endpoint"].get("key")

    def _local_key(self) -> str:
        """The key the rail offers to programs on this computer. Nothing checks it: the
        proxy puts the box's own key in place of whatever a local client sends, so any
        value works. It exists so that a client which insists on a key has one to paste,
        and it stays the same from one GPU to the next (~/.colabllm/local-key)."""
        path = os.path.join(self.state_dir, "local-key")
        try:
            with open(path, encoding="utf-8") as fh:
                key = fh.read().strip()
            if key:
                return key
        except OSError:
            pass
        key = "sk-local-" + secrets.token_hex(12)
        if self.persist_ledger:
            try:
                os.makedirs(self.state_dir, exist_ok=True)
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(key + "\n")
            except OSError:
                pass
        return key

    def reveal_key(self) -> dict:
        """The VM's key, for the person who pressed the rail's key button: to reach
        this GPU from another device, beside the tunnel address. Never part of
        status(), which the page polls every 1.5 s -- a key has no business sitting in
        a response nobody asked for -- and the chat here never needs it, since the
        proxy adds it to every request on the way out."""
        with self.lock:
            stage = self.state["stage"]
            ep = dict(self.state["endpoint"])
        if stage not in ("ready", "attached") or not ep.get("key"):
            return {"ok": False, "code": "no_key"}
        return {"ok": True, "code": "key", "key": ep["key"], "base": ep.get("base")}

    def server_info(self):
        with self.lock:
            return self.state.get("server")

    def note_outgoing_model(self, model) -> None:
        with self.lock:
            self.state["outgoing_model"] = model
            self.last_activity = time.time()

    def note_metrics(self, metrics: dict) -> None:
        """One measured turn from the proxy: the server's timings when it sends
        them, the proxy's own first-token time always."""
        with self.lock:
            self.state["metrics"] = dict(metrics, via="app")
        parts = []
        if metrics.get("ttft_s") is not None:
            parts.append("ttft=%.2fs" % metrics["ttft_s"])
        if metrics.get("prefill") is not None:
            parts.append("prefill=%.0ft/s" % metrics["prefill"])
        if metrics.get("decode") is not None:
            parts.append("decode=%.1ft/s" % metrics["decode"])
        p_tot = metrics.get("prompt_total")
        c_n = metrics.get("cache_n")
        o_n = metrics.get("predicted_n")
        if p_tot is not None or o_n is not None:
            tok = "%s->%s tok" % (p_tot if p_tot is not None else "?", o_n if o_n is not None else "?")
            if c_n:
                tok += " (%s cached)" % c_n
            parts.append(tok)
        if metrics.get("total_s") is not None:
            parts.append("total=%.2fs" % metrics["total_s"])
        if parts:
            self.emit("proxy", "info", "turn metrics: " + " · ".join(parts))

    def touch(self) -> None:
        """Any chat traffic counts as activity for the idle auto-stop."""
        self.last_activity = time.time()

    # ---- provisioning ---------------------------------------------------- #

    def _start_job(self, recipe: dict, endpoint: str | None = None, flush: bool = False) -> None:
        keep_open = False
        with self.lock:
            self.epoch += 1
            self.job_recipe = recipe
            self.job_started = time.time()
            self.stage_started = time.time()
            self.stop_wanted = False
            self.started_here = True
            self.reusing_vm = bool(endpoint)
            self.saw_ready = False
            self.fake_vm_down = False
            self.last_activity = time.time()
            if endpoint and ENDPOINT_ID.match(endpoint):
                if self.known_endpoint == endpoint and self.ledger.get("open"):
                    keep_open = True
                    self.ledger["open"]["recipe"] = recipe["id"]
                    self.ledger["open"]["model"] = recipe["model"]
                    self._save_ledger()
                self.known_endpoint = endpoint
            if not keep_open:
                self.charge_started = time.time()
            self.state.update(stage="requesting", progress=0.0,
                              note=_note("stage.requesting"), adopted=False, vm=None,
                              selected=recipe["id"], live_model=None, metrics=None,
                              confirm=None, endpoint=dict(NO_ENDPOINT), link=dict(NO_LINK),
                              foot=_note("foot.billing", card=recipe["card"],
                                         cuph=recipe["cu_per_hour"]))
        if not keep_open:
            self._open_session(recipe, endpoint=endpoint)
        self._set_applying(recipe["id"], endpoint, flush, "requesting", started_at=self.job_started)
        self._balance_soon()
        threading.Thread(target=self._beat, daemon=True).start()
        threading.Thread(target=self._run, args=(recipe, endpoint, flush), daemon=True).start()

    def _up_argv(self, recipe: dict, endpoint: str | None = None, flush: bool = False) -> list:
        # only the id: provision.py resolves the card, the model and every flag from
        # the same recipes.json, so the rail and a hand-run `up` cannot disagree. It
        # runs with the Colab CLI's interpreter, wherever the guide found it (natively,
        # or inside WSL): arguments, not environment, because nothing crosses into WSL
        args = ["up", "--session", self.session, "--recipe", recipe["id"]]
        if endpoint and ENDPOINT_ID.match(endpoint):
            args += ["--endpoint", endpoint]
        if flush:
            args += ["--flush"]
        return self.colab.script_argv("provision.py", args)

    def _spawn(self, recipe: dict, endpoint: str | None = None, flush: bool = False):
        if self.fake:
            argv = [sys.executable, os.path.join(self.root, "frontend", "fake_provision.py")]
            return subprocess.Popen(argv, cwd=self.root, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                    errors="replace", bufsize=1)
        argv = self._up_argv(recipe, endpoint=endpoint, flush=flush)
        env = dict(os.environ)
        env["WSL_UTF8"] = "1"        # wsl.exe otherwise prints UTF-16 for its own messages
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"   # every stage line as it happens, not at the end
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000000      # CREATE_NO_WINDOW
        with self.lock:
            self.state["cli"]["command"] = " ".join(argv)
        return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1,
                                env=env, **kwargs)

    def _run(self, recipe: dict, endpoint: str | None = None, flush: bool = False) -> None:
        reusing = bool(endpoint)
        try:
            proc = self._spawn(recipe, endpoint=endpoint, flush=flush)
        except Exception as exc:
            self._fail(_note("fail.spawn", err=repr(exc)), "could not launch: %r" % exc,
                       vm_possible=False)
            return
        self.proc = proc
        try:
            for raw in proc.stdout:
                self._absorb(_sanitize(raw))
            rc = proc.wait()
        except Exception as exc:
            self.proc = None
            try:
                proc.terminate()
            except Exception:
                pass
            self._fail(_note("fail.read", err=repr(exc)), "reading the job log failed: %r" % exc,
                       vm_possible=(not reusing))
            return
        self.proc = None

        if self.stop_wanted:
            return
        if rc == 0 and (self.saw_ready or self.state["stage"] == "ready"):
            self._after_ready(recipe)
            return
        if rc == 0:
            self._fail(_note("fail.noready"), "up exited 0 without READY",
                       vm_possible=(not reusing))
            return
        if rc == 5:
            self.colab.check()       # "cannot read assignments": most often a dead sign-in
        # 2-5 never got a box (0 CU billed by Colab) and restore.py already stopped an
        # unsuitable one (6); `down` is harmless for those and settles the question for all the rest.
        # On a hot-swap onto an existing live VM, never auto-terminate the user's VM on a download error.
        self._fail(_note("fail.exit", rc=rc), "up exited %s" % rc,
                   vm_possible=(not reusing), billed=(rc not in (2, 3, 4, 5)))

    def _after_ready(self, recipe: dict) -> None:
        """Couple to what `up` just brought up: the key and the published URL come
        from the VM's files, the rest over the tunnel -- the same path as adoption."""
        if self.fake and not self.fake_vm:
            with self.lock:
                self.state["stage"] = "ready"
                self.state["progress"] = 100.0
                self.state["endpoint"]["key"] = "sk-colabllm-rehearsal"
                self.state["endpoint"]["key_pending"] = False
                self.state["note"] = _note("ready")
            self._clear_applying()
            return
        with self.lock:
            self.state["endpoint"]["key_pending"] = True
        r = {"ok": False, "code": "unreachable"}
        for delay in (0, 3, 5, 8, 10, 12):
            if delay:
                if self.stop_wanted:
                    return
                time.sleep(delay)
                if self.stop_wanted:
                    return
            r = self.couple("after_ready")
            if r.get("code") == "coupled" or r.get("code") not in ("unreachable", "not_ready"):
                break
            self._log("[fe] waiting for tunnel DNS/edge to answer /health (%s) ..." % r.get("code"))
        with self.lock:
            self.state["endpoint"]["key_pending"] = False
            still_loading = self.state["stage"] == "loading" and not self.stop_wanted
            if r.get("code") != "coupled" and still_loading:
                self.state["stage"] = "ready"
                self.state["progress"] = 100.0
                self.state["link"]["ok"] = False
                self.state["note"] = _note("link.down", stage="ready")
        if r.get("code") != "coupled":
            self._clear_applying()
            self._log("!! READY, but the rail could not couple (%s) -- link loop will keep retrying"
                      % r.get("code"))

    def _run_down(self) -> None:
        if self.fake:
            out = "[down] rehearsal: no VM was ever created"
            self.fake_vm_down = True
        else:
            # our session by name -- the default is "colabllm", and a stop that names
            # the wrong session "works" while ours keeps billing -- and our endpoint, so
            # a record the CLI dropped is put back before the stop
            ep = self.known_endpoint
            args = ["down", "--session", self.session]
            if ep and ENDPOINT_ID.match(ep):
                args += ["--endpoint", ep]
            out = self._wsl_run(self.colab.script_argv("provision.py", args), timeout=300)
            if _needs_sign_in(out):
                # the one failure a retry cannot fix by itself: the VM may still bill
                self._log("!! the stop could not sign in to Colab -- connect again in the Colab "
                          "section, then press Stop again (until then the VM may still bill)")
                self.colab.check()
        for line in out.splitlines()[-6:]:
            self._log(line)

    def _let_go(self) -> None:
        """Forget the box: whatever held it (a job, an adoption) no longer does."""
        self.epoch += 1
        self.started_here = False
        self.reusing_vm = False
        self.charge_started = 0.0
        self.no_adopt_until = time.time() + NO_ADOPT_AFTER_STOP_S
        # known_endpoint stays: until Colab stops listing it, a `[?]` line with it is
        # still our box (and still billing), not someone else's
        self.state.update(adopted=False, endpoint=dict(NO_ENDPOINT), link=dict(NO_LINK),
                          server=None, machine=None, machine_source=None, vm=None,
                          idle_policy="frontend", live_model=None, keepalive=dict(NO_HOLD),
                          heartbeat=dict(NO_BEAT))

    def _do_stop(self, reason: str, cu: float) -> None:
        self._run_down()
        with self.lock:
            self._let_go()
            self.state.update(stage="stopped", progress=0.0,
                              note=_note("stopped", reason=reason, cu=round(cu, 2)),
                              foot=_note("foot.stopped", reason=reason))
        self.emit("ctrl", "info", "VM stopped (reason=%s, session=%.2f CU)" % (reason, cu))
        self._refresh_money()
        self._probe_sessions()
        self._balance_soon()

    def _fail(self, note: dict, why: str, vm_possible: bool = True, billed: bool = True) -> None:
        cu = self._close_session("failed", billed=billed)
        note["a"]["autostop"] = "running" if vm_possible else "none"
        with self.lock:
            self._let_go()
            self.state.update(stage="failed", note=note, metrics=None,
                              foot=_note("foot.failed", cu=round(cu, 2)))
        self._log("!! " + why)
        self._refresh_money()
        if not vm_possible:
            return
        # `up` stops nothing on its way out, so a failure after `assign` leaves a
        # VM billing behind a ledger entry that says it closed -- and the rail used
        # to refuse to stop a failed job at all.
        self._run_down_marked()
        with self.lock:
            if self.state["stage"] == "failed":
                self.state["note"]["a"]["autostop"] = "done"
        self._probe_sessions()

    def _vm_gone(self, token=None) -> None:
        """Our session vanished while coupled: Colab pruned it, or it was stopped
        somewhere else. Stop billing it here too -- and run the stop anyway: it is
        harmless for a box that is gone, and it settles one that only looked gone."""
        with self.lock:
            if token is not None and token != self.epoch:
                return                     # a stop or a new job got here first
        cu = self._close_session("vm_gone")
        with self.lock:
            self._let_go()
            self.state.update(stage="stopped", progress=0.0,
                              note=_note("vm.gone", cu=round(cu, 2)),
                              foot=_note("foot.stopped", reason="vm_gone"))
        self._log("[fe] our session is gone -- billing closed at %.2f CU" % cu)
        self._refresh_money()
        threading.Thread(target=self._run_down_marked, daemon=True).start()

    def _run_down_marked(self) -> None:
        """`down`, with new starts refused while it runs: restore.py could re-attach
        to the very box this is stopping, and the stop would then kill the new job."""
        with self.lock:
            self.downing = True
        try:
            self._run_down()
        finally:
            with self.lock:
                self.downing = False

    def _wsl_run(self, argv: list, timeout: float = 120.0) -> str:
        cmd_disp = " ".join(os.path.basename(a) if i == 0 else str(a) for i, a in enumerate(argv))
        self.emit("colab", "debug", "exec: %s (timeout=%.0fs)" % (cmd_disp[:180], timeout))
        t0 = time.time()
        try:
            env = dict(os.environ)
            env["WSL_UTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"   # the Colab CLI's own python, run natively
            kwargs = {"creationflags": 0x08000000} if os.name == "nt" else {}
            res = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", timeout=timeout, env=env, **kwargs)
            out = _sanitize((res.stdout or "") + (res.stderr or ""))
            dt = time.time() - t0
            lines = [ln for ln in out.splitlines() if ln.strip()]
            lvl = "warn" if res.returncode else "debug"
            self.emit("colab", lvl, "exec done rc=%d %.2fs (%d lines): %s"
                      % (res.returncode, dt, len(lines), cmd_disp[:120]))
            return out
        except Exception as exc:
            self.emit("colab", "error", "exec failed %.2fs: %r (%s)"
                      % (time.time() - t0, exc, cmd_disp[:120]))
            return "!! %r" % exc

    # ---- coupling -------------------------------------------------------- #

    def _download(self, remote: str, timeout: float = 100.0):
        """One small file from the VM through the contents API -> its text, or None.

        Never `colab exec`: that goes through the kernel and was seen to hang for
        minutes. `provision.py fetch` uses the contents API (`colab download`).
        """
        out = self._wsl_run(self.colab.script_argv(
            "provision.py", ["fetch", self.session, remote, str(int(timeout) - 10)]), timeout=timeout)
        m = re.search(r"__BEGIN__\n(.*?)\n?__END__", out, re.S)
        return m.group(1).strip() if m else None

    def _discover(self) -> dict:
        """Where the service is, what its key is, and what the VM says it is doing.

        serve.sh writes all of it into /content/endpoint.json, one download; a VM
        set up by an older serve.sh has /content/STATUS and api-key.txt instead.
        """
        if self.fake:
            if not self.fake_vm or self.fake_vm_down:
                return {}
            return {"url": self.fake_vm, "key": "sk-colabllm-rehearsal", "stage": "ready"}
        found = {}
        text = self._download("/content/endpoint.json")
        if text:
            try:
                ep = json.loads(text)
                found.update(url=ep.get("url"), key=ep.get("key"), stage="ready",
                             recipe=ep.get("recipe"))
            except ValueError:
                pass
        if not found.get("url") or not found.get("key"):
            status = self._download("/content/STATUS") or ""
            m = re.search(r"stage=(\S+)", status)
            found["stage"] = m.group(1) if m else (status.strip()[:60] or None)
            found["status_raw"] = status.strip()[:240] or None
            m = re.search(r"url=(\S+)", status)
            if m:
                found["url"] = m.group(1)
            if found.get("url") and not found.get("key"):
                found["key"] = (self._download("/content/api-key.txt") or "").strip() or None
            if not found.get("recipe"):
                env_txt = self._download("/content/colabllm_env.sh", timeout=45) or ""
                rm = re.search(r"""(?:^|\n)\s*(?:export\s+)?RECIPE=['"]?([A-Za-z0-9._/-]+)['"]?""", env_txt)
                if rm:
                    found["recipe"] = rm.group(1)
        return found

    def _vm_stage_now(self):
        """What STATUS says right now (endpoint.json can outlive a restart)."""
        if self.fake:
            return "ready" if self.fake_vm and not self.fake_vm_down else None
        m = re.search(r"stage=(\S+)", self._download("/content/STATUS") or "")
        return m.group(1) if m else None

    def _recipe_for(self, ours: dict | None, server: dict | None, hint: str | None = None) -> dict:
        """Which recipe an adopted box runs: the server says so (RECIPE, reported in
        /v1/status and endpoint.json); an older server is judged by its card."""
        named = (server or {}).get("recipe") or hint
        found = next((r for r in RECIPES if r["id"] == named), None)
        if found:
            return found
        runnable = [r for r in RECIPES if r["runnable"]]
        total = ((((server or {}).get("machine") or {}).get("gpu")) or {}).get("total_mib")
        if total:
            fits = [r for r in runnable if r["vram_gb"] * 1024 * 0.9 <= total]
            if fits:
                return max(fits, key=lambda r: r["vram_gb"])
        endpoint = ((ours or {}).get("endpoint") or "").lower()
        hardware = ((ours or {}).get("hardware") or "").upper()
        if hardware == "A100" and endpoint:
            # Colab names a High-RAM machine -hm-: that is the 80 GB card, the only one
            # drawn with that shape; any other A100 is the standard 40 GB one. (This
            # used to fall back to the first recipe, which was right only while the
            # 80 GB one came first.)
            want = ((lambda r: r.get("shape") == "hm") if "-hm-" in endpoint
                    else (lambda r: r["vram_gb"] == 40))
            return next((r for r in runnable if r.get("accelerator", "").upper() == "A100" and want(r)), runnable[0])
        if hardware:
            matched = next((r for r in runnable if (r.get("accelerator") or "").upper() == hardware), None)
            if matched:
                return matched
        return runnable[0]

    def _ensure_charge(self, ours: dict | None, server: dict | None, token=None, hint: str | None = None):
        """A box we did not start has been billing since before we saw it: open
        its ledger entry from the VM's own uptime (at least the server's), not from
        the moment we noticed it -- but never from before the last entry closed,
        or the same hours are billed twice. None when a stop or a new job has
        happened since this coupling began (token): then nothing is written."""
        now = time.time()
        machine = (server or {}).get("machine") or {}
        # the VM's own uptime when the server reports it (capped at Colab's 24 h
        # runtime limit), else at least as long as the server has been up
        age = min(machine.get("uptime_s") or (server or {}).get("uptime_s") or 0, 24 * 3600)
        source = ("vm_uptime" if machine.get("uptime_s")
                  else "server_uptime" if age else "adoption")
        with self.lock:
            open_hint = (self.ledger.get("open") or {}).get("recipe")
        recipe = self._recipe_for(ours, server, hint=hint or (None if server else open_hint))
        with self.lock:
            if token is not None and token != self.epoch:
                return None
            op = self.ledger.get("open")
            # A stale entry is a previous VM's when this box is younger than it, or
            # when its last heartbeat is older than any unattended box can live
            # (with no uptime to go by, taking it over would bill days as "now").
            previous_vm = bool(op and self.stale and (
                (age and op["start"] < now - age - 600)
                or now - op.get("seen", op["start"]) > STALE_GRACE_S))
        if previous_vm:
            self._close_session("stale")       # a previous VM's entry; this one is new
        with self.lock:
            if token is not None and token != self.epoch:
                return None
            entries = self.ledger.get("entries") or []
            floor = max((e.get("end") or 0) for e in entries[-5:]) if entries else 0
            start = max(now - age, floor)
            op = self.ledger.get("open")
            if op:
                self.stale = False             # it is this box: keep its entry going
                op["seen"] = now
                if hint and any(r["id"] == hint for r in RECIPES):
                    op["recipe"] = recipe["id"]
                    op["cu_per_hour"] = recipe["cu_per_hour"]
                if op.get("adopted") and op.get("start_from") in ("adoption", "server_uptime") \
                        and age and start < op["start"] and source != op.get("start_from"):
                    op["start"], op["start_from"] = start, source      # learned its age
            else:
                self.ledger["open"] = {"start": start, "seen": now, "recipe": recipe["id"],
                                       "cu_per_hour": recipe["cu_per_hour"], "adopted": True,
                                       "start_from": source if start == now - age else "last_entry",
                                       "endpoint": self.known_endpoint}
            if not self.charge_started:
                self.charge_started = now
        self._save_ledger()
        return recipe

    def _learn_endpoint(self, ep) -> None:
        """Our assignment's endpoint, remembered here and in the open ledger entry,
        so a `[?]` line for it is still ours -- after a frontend restart too."""
        if not ep or not ENDPOINT_ID.match(ep):
            return
        with self.lock:
            changed = self.known_endpoint != ep
            self.known_endpoint = ep
            op = self.ledger.get("open")
            if op is not None and op.get("endpoint") != ep:
                op["endpoint"] = ep
                changed = True
        if changed:
            self._save_ledger()

    def _couple(self, why: str, token=None) -> dict:
        self.emit("ctrl", "debug", "couple(%s): probing sessions" % why)
        sessions = self._probe_sessions()
        if sessions is None:
            # `colab sessions` itself failed (the CLI, auth, network): that says nothing
            # about the VM, and a box that is serving must not be written off on it
            self.emit("ctrl", "warn", "couple(%s): session probe failed" % why)
            return {"ok": False, "code": "probe_failed"}
        ours = next((s for s in sessions if s.get("ours")), None)
        with self.lock:
            stage = self.state["stage"]
            gone = (self.absent_since is not None
                    and time.time() - self.absent_since >= GONE_AFTER_S)
            open_entry = self.ledger.get("open") is not None
        if ours is None:
            self.emit("ctrl", "debug", "couple(%s): no active session for %s (total=%d)"
                      % (why, self.session, len(sessions)))
            # once is not proof (the listing flakes); twice, a minute apart, is
            if gone and stage == "ready":
                self._vm_gone(token)
            elif gone and open_entry and stage in ("idle", "stopped", "failed"):
                # an entry opened for a box that never answered, or one the last
                # frontend left open: the box is gone, so is its billing
                with self.lock:
                    if token is not None and token != self.epoch:
                        return {"ok": False, "code": "not_live"}
                    reason = "stale" if self.stale else "vm_gone"
                cu = self._close_session(reason)
                self._log("[fe] Colab lists no box on %s: closed its ledger entry at %.2f CU"
                          % (self.session, cu))
                self._refresh_money()
            return {"ok": False, "code": "not_live"}
        if why in ("probe", "startup") and time.time() < self.no_adopt_until:
            self.emit("ctrl", "debug", "couple(%s): cooling after recent stop" % why)
            return {"ok": False, "code": "cooling"}      # a box we just stopped
        if ours.get("name") != self.session:
            # the CLI dropped its record of our box: every `colab download -s` fails
            # until it is back, so put it back first (no ping -- coupling is not use)
            self.emit("ctrl", "info", "couple(%s): re-attaching dropped CLI record" % why)
            self._keep_alive(ping=False)
        found = self._discover()
        url, key = (found.get("url") or "").rstrip("/"), found.get("key")
        self.emit("ctrl", "debug", "couple(%s): discovered url=%s stage=%s key=%s"
                  % (why, url or "none", found.get("stage") or "?", "yes" if key else "no"))
        code, ms = 0, None
        if url and key:
            code, _, ms = _http_json(url + "/health", timeout=10)
            self.emit("link", "debug" if code == 200 else "warn",
                      "couple(%s): GET %s/health -> %s (%s)"
                      % (why, url, code or "no-answer", ("%.0fms" % ms) if ms is not None else "-"))
        if code != 200:
            vm_stage = found.get("stage")
            if url and key and vm_stage == "ready":
                vm_stage = self._vm_stage_now() or vm_stage
            if url and key:
                # A fresh quick-tunnel hostname can fail its first lookup: keep what
                # the VM told us, so the link loop recovers by itself once it
                # resolves, instead of a READY rail that holds no key.
                with self.lock:
                    if self.state["stage"] in ("ready", "loading") and (token is None or token == self.epoch):
                        self.state["endpoint"].update(base=url + "/v1", key=key, key_pending=False)
            with self.lock:
                cur_stage = self.state["stage"]
                op = self.ledger.get("open") or {}
                applying = dict(op.get("applying")) if isinstance(op.get("applying"), dict) else None
                open_recipe = op.get("recipe")
            now = time.time()
            app_age = (now - float(applying.get("started_at") or 0)) if applying else None
            app_ep = (applying or {}).get("endpoint")
            app_ep_ok = (not app_ep) or (app_ep == ours.get("endpoint"))
            if cur_stage in ("idle", "stopped", "failed"):
                if vm_stage in VM_ACTIVE_STAGES or (
                    vm_stage is None and applying and app_ep_ok
                    and applying.get("phase") in ("bootstrapping", "loading")
                    and app_age is not None and app_age < 120 * 60
                ):
                    hint = found.get("recipe") or (applying or {}).get("recipe") or open_recipe
                    recipe = self._ensure_charge(ours, None, token, hint=hint)
                    if recipe is None:
                        return {"ok": False, "code": "superseded"}
                    resumed = self._resume_apply(
                        ours, recipe, vm_stage or (applying or {}).get("phase") or "probing",
                        found=found, token=token, started_at=(applying or {}).get("started_at"),
                    )
                    if resumed:
                        return {"ok": True, "code": "resumed", "stage": resumed, "recipe": recipe["id"]}
                elif (
                    vm_stage is None and not found.get("status_raw")
                    and applying and app_ep_ok
                    and applying.get("phase") in ("requesting", "uploading")
                    and app_age is not None and app_age < 30 * 60
                ):
                    rid = applying.get("recipe")
                    recipe = next((r for r in RECIPES if r["id"] == rid and r.get("runnable")), None)
                    if recipe is not None:
                        self._log("[fe] server restarted during %s of %s on %s -- resuming apply"
                                  % (applying.get("phase"), recipe["id"], ours.get("endpoint") or self.session))
                        ep_target = ours.get("endpoint") or app_ep
                        flush_flag = bool(applying.get("flush"))
                        def _restart_interrupted():
                            with self.lock:
                                if token is not None and token != self.epoch:
                                    return
                                if self.state["stage"] not in ("idle", "stopped", "failed"):
                                    return
                            self._start_job(recipe, endpoint=ep_target, flush=flush_flag)
                        threading.Thread(target=_restart_interrupted, daemon=True).start()
                        return {"ok": True, "code": "restarted_apply", "recipe": recipe["id"]}
            if vm_stage in VM_FAIL_STAGES:
                self._clear_applying()
            self._note_vm(ours, vm_stage, reachable_url=None, token=token, hint=found.get("recipe"))
            return {"ok": False, "code": "unreachable" if url and key else "not_ready",
                    "stage": vm_stage}
        mcode, models, mms = _http_json(url + "/v1/models", key)
        ids = [m.get("id") for m in (models or {}).get("data") or []] if mcode == 200 else []
        scode, server, sms = _http_json(url + "/v1/status", key, timeout=15)
        self.emit("link", "debug", "couple(%s): /v1/models=%s (%s) /v1/status=%s (%.0fms)"
                  % (why, mcode, ",".join(ids) or "-", scode, sms or 0))
        server = server if scode == 200 and isinstance(server, dict) else None
        if server is not None and not server.get("recipe") and found.get("recipe"):
            server["recipe"] = found["recipe"]            # serve.sh wrote it down
        if not self._take_charge(ours, url, key, ids, server, ms, why, token):
            return {"ok": False, "code": "superseded"}
        return {"ok": True, "code": "coupled", "url": url}

    def _note_vm(self, ours: dict, vm_stage, reachable_url, token=None, hint: str | None = None) -> None:
        """Our session is live but nothing answers: say what the VM is doing, and
        keep its cost on the rail -- it bills whether or not anything answers."""
        if self._ensure_charge(ours, None, token, hint=hint) is None:
            return                         # a stop or a new job got here first
        with self.lock:
            if self.state["stage"] not in ("bootstrapping", "loading"):
                self.state["vm"] = {"session": ours["name"], "hardware": ours["hardware"],
                                    "stage": vm_stage}
            if self.state["stage"] == "ready":
                self.state["link"]["ok"] = False
                self.state["note"] = _note("link.down", stage=vm_stage or "?")
            elif self.state["stage"] in ("idle", "stopped", "failed"):
                self.state["note"] = _note("vm.live", session=ours["name"],
                                           stage=vm_stage or "?")

    def _recipe_wait_min(self, recipe: dict | None) -> float:
        if not recipe:
            return 75.0
        env = recipe.get("env") or {}
        if env.get("ENGINE") == "maya":
            return 125.0
        if env.get("ENGINE") == "llamacpp":
            return 95.0
        if str(env.get("STRATA_BUILD") or "") == "1" or (recipe.get("variant") or "GPU").upper() == "TPU":
            return 85.0
        return 75.0

    def _resume_apply(self, ours: dict, recipe: dict, vm_stage: str, found: dict | None = None,
                      token=None, started_at: float | None = None) -> str | None:
        """Re-attach the rail to an in-progress bootstrap.sh / serve.sh already running on
        the Colab VM (e.g. after a local server restart)."""
        rail = VM_STAGES.get(vm_stage, "bootstrapping")
        floor = STAGE_SPAN.get(rail, (14.0, 60.0))[0]
        now = time.time()
        with self.lock:
            if token is not None and token != self.epoch:
                return None
            if self.state["stage"] not in ("idle", "stopped", "failed"):
                return None
            self.epoch += 1
            watch_token = self.epoch
            self.job_recipe = recipe
            self.job_started = float(started_at) if started_at else now
            self.stage_started = now
            self.stop_wanted = False
            self.reusing_vm = True
            self.started_here = False
            self.last_activity = now
            self.stale = False
            ep_url = (found or {}).get("url")
            self.state.update(
                stage=rail, progress=floor,
                note=_note("vm", vm=vm_stage),
                adopted=False, vm=None,
                selected=recipe["id"], live_model=None, metrics=None,
                confirm=None,
                endpoint=dict(NO_ENDPOINT, base=(ep_url.rstrip("/") + "/v1") if ep_url else None),
                link=dict(NO_LINK),
                foot=_note("foot.billing", card=recipe["card"], cuph=recipe["cu_per_hour"]),
            )
        self._set_applying(recipe["id"], ours.get("endpoint"), False, rail, started_at=self.job_started)
        self._log("[fe] resumed applying %s on %s (VM stage: %s -> %s)"
                  % (recipe["id"], ours.get("endpoint") or self.session, vm_stage, rail))
        threading.Thread(target=self._beat, daemon=True).start()
        threading.Thread(target=self._resume_watch, args=(recipe, ours, watch_token), daemon=True).start()
        return rail

    def _resume_watch(self, recipe: dict, ours: dict, watch_token: int) -> None:
        """Poll /content/STATUS via the Contents API until a resumed bootstrap/serve
        reaches READY or fails, keeping the Colab kernel alive on long builds."""
        wait_min = self._recipe_wait_min(recipe)
        deadline = max(self.job_started + wait_min * 60.0, time.time() + 15.0 * 60.0)
        last_vm_st = None
        last_beat_at = time.time()
        misses = 0

        def _aborted() -> bool:
            with self.lock:
                return (self.stop_wanted or self.epoch != watch_token
                        or self.state["stage"] not in ("bootstrapping", "loading"))

        while time.time() < deadline:
            if _aborted():
                return
            now = time.time()
            # Keep the Colab kernel alive during long resumed builds (e.g. Strata/Maya > 20 min)
            if not self.fake and now - last_beat_at >= HEARTBEAT_EVERY_S:
                last_beat_at = now
                threading.Thread(target=self._keep_alive, kwargs={"ping": True, "heartbeat": True},
                                 daemon=True).start()
            status_txt = None
            if self.fake:
                disc = self._discover()
                if disc.get("stage"):
                    status_txt = "stage=" + str(disc["stage"]) + ((" url=" + disc["url"]) if disc.get("url") else "")
            else:
                status_txt = self._download("/content/STATUS", timeout=45)
            if _aborted():
                return
            if status_txt:
                misses = 0
                m = re.search(r"stage=(\S+)", status_txt)
                u = re.search(r"\burl=(https?://\S+)", status_txt)
                if u:
                    with self.lock:
                        if self.epoch == watch_token:
                            self.state["endpoint"]["base"] = u.group(1).rstrip("/") + "/v1"
                vm_st = m.group(1) if m else ""
                if vm_st == "ready":
                    self._set_stage("loading", _note("vm", vm="ready"))
                    r = self.couple("after_ready")
                    if r.get("code") == "coupled":
                        self._clear_applying()
                        return
                    self.emit("ctrl", "debug", "resumed watch: stage=ready, waiting for tunnel (%s)" % r.get("code"))
                elif vm_st in VM_FAIL_STAGES:
                    log_file = "/content/tunnel.log" if vm_st == "ready_no_tunnel" else "/content/serve.log"
                    if not self.fake:
                        tail_txt = self._download(log_file, timeout=45) or ""
                        for ln in tail_txt.splitlines()[-20:]:
                            self._log("  " + ln)
                    self._clear_applying()
                    self._fail(_note("raw", text="VM reported stage=" + vm_st),
                               "resumed apply failed (stage=%s)" % vm_st, vm_possible=False)
                    return
                elif vm_st in VM_STAGES:
                    rail = VM_STAGES[vm_st]
                    self._set_stage(rail, _note("vm", vm=vm_st))
                    if vm_st != last_vm_st:
                        last_vm_st = vm_st
                        self._log("[up] stage: stage=%s" % vm_st)
                elif not m:
                    boot_txt = "" if self.fake else (self._download("/content/bootstrap.log", timeout=45) or "")
                    if "BOOTSTRAP_FAILED" in boot_txt:
                        for ln in boot_txt.splitlines()[-20:]:
                            self._log("  " + ln)
                        first = (status_txt.strip().splitlines() or ["bootstrap failed"])[0][:180]
                        self._clear_applying()
                        self._fail(_note("raw", text=first), "resumed bootstrap failed: " + first,
                                   vm_possible=False)
                        return
            else:
                misses += 1
                if not self.fake:
                    ep_txt = self._download("/content/endpoint.json", timeout=30)
                    if ep_txt:
                        try:
                            ep_data = json.loads(ep_txt)
                            if ep_data.get("url") and ep_data.get("key"):
                                self._set_stage("loading", _note("vm", vm="ready"))
                                r = self.couple("after_ready")
                                if r.get("code") == "coupled":
                                    self._clear_applying()
                                    return
                        except ValueError:
                            pass
                if misses >= 4:
                    sessions = self._probe_sessions()
                    if sessions is not None and not any(s.get("ours") for s in sessions):
                        self._clear_applying()
                        self._vm_gone(watch_token)
                        return
                    misses = 0
            sleep_until = time.time() + RESUME_POLL_S
            while time.time() < sleep_until:
                if _aborted():
                    return
                time.sleep(min(1.0, max(0.05, sleep_until - time.time())))
        if not _aborted():
            self._clear_applying()
            self._fail(_note("fail.exit", rc=7), "resumed apply timed out after %.0f min" % wait_min,
                       vm_possible=False)

    def _take_charge(self, ours, url, key, ids, server, ms, why, token=None) -> bool:
        recipe = self._ensure_charge(ours, server, token, hint=(server or {}).get("recipe"))
        if recipe is None:
            return False                   # a stop or a new job got here first
        now = time.time()
        with self.lock:
            if token is not None and token != self.epoch:
                return False
            old = self.state["endpoint"].get("base")
            prev_stage = self.state["stage"]
            adopted = not self.started_here
            moved = bool(old) and old != url + "/v1"
            self.reusing_vm = False
            self.state.update(
                stage="ready", progress=100.0, selected=recipe["id"],
                live_model=(ids[0] if ids else recipe["model"]), adopted=adopted,
                vm=None, confirm=None,
                endpoint={"base": url + "/v1", "key": key, "key_pending": False},
                link=dict(NO_LINK, ok=True, latency_ms=round(ms) if ms else None,
                          checked_at=now, code=200, ok_at=now))
            if moved:
                self.state["note"] = _note("link.moved")
            elif adopted:
                self.state["note"] = _note("coupled", session=ours["name"])
            else:
                self.state["note"] = _note("ready")
            if adopted:
                self.state["foot"] = _note("foot.adopted", session=ours["name"],
                                           card=recipe["card"])
            if why != "rediscover":
                self.last_activity = max(self.last_activity, now)   # a fresh idle clock
            live_m = self.state["live_model"]
        self._clear_applying()
        self._absorb_server(server, url)
        if why != "rediscover":
            self._balance_soon()
        if moved:
            self._log("[fe] tunnel moved: %s -> %s" % (_root_of(old), url))
        self._log("[fe] coupled to %s (%s)" % (url, "adopted" if adopted else why))
        if why != "rediscover" and prev_stage in ("requesting", "uploading", "bootstrapping", "loading"):
            self._start_os_alert(
                "recipe_ready",
                "ColabLLM · Model ready",
                "%s on %s is ready to chat." % (live_m or recipe["model"], recipe["card"]),
            )
        return True

    def _absorb_server(self, server, root) -> None:
        """/v1/status -> the rail's server truth, the box's resources, idle policy."""
        now = time.time()
        machine = (server or {}).get("machine")
        local = None
        if not machine and root and _is_loopback(root):
            local = _local_machine(self.root)     # the endpoint runs on this PC
        with self.lock:
            if server is not None:
                self.state["server"], self.state["server_at"] = server, now
            if machine:
                self.state.update(machine=machine, machine_at=now, machine_source="server")
            elif local:
                self.state.update(machine=local, machine_at=now, machine_source="local")
            # The speed rail's last reply, whoever sent it: the proxy times only what
            # passes through it, while Codex, ModelDock or another device may go
            # straight to the tunnel. The server times every request; its last one
            # wins when it is newer than what the proxy saw (a reply the proxy did
            # see is recognised by its token counts, and keeps the proxy's first-token time).
            lt = (server or {}).get("last_timings") or {}
            cur = self.state.get("metrics") or {}
            lt_total = (lt.get("prompt_n") or 0) + (lt.get("cache_n") or 0)
            seen = (cur.get("via") == "app" and lt.get("at")
                    and cur.get("predicted_n") == lt.get("predicted_n")
                    and (cur.get("prompt_n") == lt.get("prompt_n") or cur.get("prompt_total") == lt_total)
                    and abs(float(cur.get("at") or 0) - float(lt["at"])) < 60)
            if seen and (cur.get("prefill") is None or cur.get("decode") is None):
                # a Responses turn through the proxy: its first token timed here, its
                # rates only the server knows (they are not in that dialect's stream)
                self.state["metrics"] = dict(cur, source="server",
                                             prefill=lt.get("prompt_per_second"),
                                             decode=lt.get("predicted_per_second"),
                                             cache_n=lt.get("cache_n"), prompt_total=lt_total)
            elif lt.get("at") and not seen and float(lt["at"]) > float(cur.get("at") or 0) - 2:
                p_n, c_n = lt.get("prompt_n") or 0, lt.get("cache_n") or 0
                ms = (lt.get("prompt_ms") or 0) + (lt.get("predicted_ms") or 0)
                self.state["metrics"] = {
                    "at": float(lt["at"]), "source": "server", "via": "direct",
                    "ttft_s": None, "total_s": round(ms / 1000.0, 2) if ms else None,
                    "prefill": lt.get("prompt_per_second"), "decode": lt.get("predicted_per_second"),
                    "prompt_n": p_n, "prompt_total": p_n + c_n, "cache_n": c_n,
                    "predicted_n": lt.get("predicted_n")}
            act = (server or {}).get("activity")
            if act is not None:
                self.state["idle_policy"] = "server"
                last = act.get("last_request_at") or 0
                if act.get("in_flight"):
                    last = now
                self.server_last_request = max(self.server_last_request, float(last))
            elif server is not None and self.state["stage"] == "ready":
                # no request log: an adopted box gets no idle stop, ours is judged
                # by this frontend's own traffic
                self.state["idle_policy"] = "off" if self.state.get("adopted") else "frontend"

    def _link_loop(self) -> None:
        """While an endpoint is live: /health and /v1/status every 20 s. Plain HTTP
        through the tunnel -- no Colab CLI on this path, except the one heartbeat a
        first miss asks for."""
        mem = {"last_status": 0.0, "keyless": 0}
        while True:
            time.sleep(LINK_EVERY_S)
            self._link_tick(mem)

    def _link_tick(self, mem: dict) -> None:
        """One check of the tunnel; `mem` carries the loop's memory between ticks."""
        with self.lock:
            stage = self.state["stage"]
            base = self.state["endpoint"].get("base")
            key = self.state["endpoint"].get("key")
            busy = self.coupling
        if stage not in ("ready", "attached") or not base or busy:
            return
        if self.fake and not self.fake_vm:
            return                            # the rehearsal host is a placeholder
        root = _root_of(base)
        code, _, ms = _http_json(root + "/health", timeout=10)
        now = time.time()
        with self.lock:
            link = self.state["link"]
            was_down = link.get("ok") is False
            link["checked_at"] = now
            if code == 200:
                link.update(ok=True, latency_ms=round(ms) if ms else None, fails=0,
                            code=200, ok_at=now, down_since=None)
                if was_down and (self.state.get("note") or {}).get("k") == "link.down":
                    self.state["note"] = _note("ready")
            else:
                link.update(ok=False, fails=int(link.get("fails") or 0) + 1, code=code,
                            down_since=link.get("down_since") or now)
            fails = link["fails"]
            beat_tried = self.state["heartbeat"].get("tried_at") or 0
        # The first miss: ask the box itself, over Colab's channel rather than the
        # tunnel, which part stopped -- the tunnel, the model server, or the machine
        # (a heartbeat that finds no assignment says the last, and rediscovers).
        if code != 200 and fails == 1 and stage == "ready" and not self.fake \
                and now - beat_tried >= HEARTBEAT_RETRY_S:
            threading.Thread(target=self._keep_alive, kwargs={"heartbeat": True},
                             daemon=True).start()
        if code == 200:
            self.emit("link", "debug", "GET %s/health -> 200 (%.0fms)" % (root, ms or 0))
            if was_down:
                self._log("[fe] %s answers again" % root)
            # healthy but keyless: every chat would get a 401 while the idle clock
            # and the keep-alive hold the box. Ask the VM for the key again.
            keyless = mem["keyless"] = (mem["keyless"] + 1 if stage == "ready" and not key
                                        and not self.fake else 0)
            if keyless == 1 or (keyless and keyless % 6 == 0):
                self._log("[fe] %s answers, but the rail holds no key -- asking the VM" % root)
                threading.Thread(target=self.couple, args=("rediscover",), daemon=True).start()
            with self.lock:
                _eng = ((self.state.get("machine") or {}).get("engram")) or {}
                _engram_warming = _eng.get("state") == "warming"
            _status_every = 6.0 if _engram_warming else STATUS_EVERY_S
            if now - mem["last_status"] >= _status_every:
                mem["last_status"] = now
                scode, server, sms = _http_json(root + "/v1/status", key, timeout=15)
                if scode == 200 and isinstance(server, dict):
                    self._absorb_server(server, root)
                    g = ((server.get("machine") or {}).get("gpu")) or {}
                    eng = ((server.get("machine") or {}).get("engram")) or {}
                    act = server.get("activity") or {}
                    eng_s = (", engram=%s(%s%%)" % (eng.get("state"), eng.get("pct"))) if eng else ""
                    self.emit("link", "debug",
                              "GET %s/v1/status -> 200 (%.0fms, vram=%s/%s MiB, util=%s%%, in_flight=%s%s)"
                              % (root, sms or 0, g.get("used_mib", "?"), g.get("total_mib", "?"),
                                 g.get("util_pct", "?"), act.get("in_flight", "?"), eng_s))
                elif scode in (404, 405):
                    self._absorb_server(None, root)   # not ours: local probe if loopback
                    # Engines without /v1/status (llama.cpp, vLLM) get machine stats via heartbeat.py
                    with self.lock:
                        need_hb = (stage == "ready" and not self.external
                                   and self.state.get("machine") is None
                                   and not self.keepalive_busy
                                   and time.time() - (self.state["heartbeat"].get("tried_at") or 0) >= 30)
                    if need_hb:
                        threading.Thread(target=self._keep_alive,
                                         kwargs={"ping": True, "heartbeat": True},
                                         daemon=True).start()
                else:
                    self.emit("link", "warn", "GET %s/v1/status -> %s" % (root, scode or "no-answer"))
            return
        self.emit("link", "warn", "GET %s/health -> %s (fails=%d)"
                  % (root, code or "no-answer", fails))
        # ask the VM after three misses, then once a minute: a restarted serve.sh
        # is back with a new hostname a few minutes later, and the rail should
        # follow it without anyone pressing Reconnect
        if stage == "ready" and (fails == LINK_FAILS_TO_ASK_VM
                                 or (fails > LINK_FAILS_TO_ASK_VM and fails % 3 == 0)):
            with self.lock:
                self.state["note"] = _note("link.down", stage="?")
            self._log("[fe] %s stopped answering (%d checks) -- asking the VM where it is"
                      % (root, fails))
            threading.Thread(target=self.couple, args=("rediscover",), daemon=True).start()

    # ---- structured verbose logging & log lines -> stages ---------------- #

    _VM_LOG_FILES = {
        "bootstrap": "/content/bootstrap.log",
        "serve": "/content/serve.log",
        "tunnel": "/content/tunnel.log",
    }
    _SECRET_KEY_RE = re.compile(r"sk-colabllm-[A-Za-z0-9_-]+")

    def _scrub(self, text: str) -> str:
        """Never leak the live VM API key into logs or terminal output."""
        key = self.state.get("endpoint", {}).get("key")
        if key and isinstance(key, str) and len(key) >= 8 and key in text:
            text = text.replace(key, "[REDACTED]")
        return self._SECRET_KEY_RE.sub("[REDACTED]", text)

    def fetch_vm_log(self, file_key: str = "bootstrap", tail: int = 1000) -> dict:
        """Fetch /content/bootstrap.log, /content/serve.log, or /content/tunnel.log
        from the active Colab VM via `provision.py fetch` (Contents API, never blocks kernel)."""
        key = str(file_key or "bootstrap").strip().lower()
        rpath = self._VM_LOG_FILES.get(key)
        if not rpath:
            return {"ok": False, "code": "bad_file", "err": "unknown log file"}
        stage = self.state.get("stage")
        if self.fake:
            sample = {
                "bootstrap": [
                    "[boot 09:05:10] image probe (variant=GPU)",
                    "  NVIDIA A100-SXM4-40GB, 570.124.06, 8.0",
                    "[boot 09:05:14] downloading weights -> /content/models/rehearsal",
                    "Fetching 12 files: 100%|██████████| 12/12 [00:42<00:00]",
                    "[boot 09:05:56] wrote /content/colabllm.env (rehearsal)",
                    "BOOTSTRAP_OK",
                ],
                "serve": [
                    "[serve 09:06:01] starting model server on loopback :8090",
                    "Loading safetensors checkpoint shards: 100% Completed",
                    "[serve 09:06:28] ready: https://rehearsal.trycloudflare.com",
                ],
                "tunnel": [
                    "INF Registered tunnel connection connIndex=0",
                    "INF +----------------------------------------------------+",
                    "INF |  https://rehearsal.trycloudflare.com               |",
                    "INF +----------------------------------------------------+",
                ],
            }[key]
            return {
                "ok": True, "file": key, "path": rpath,
                "lines": sample[-tail:], "total_lines": len(sample),
                "truncated": len(sample) > tail, "fetched_at": time.time(),
                "stage": stage,
            }
        if not self.colab.ready():
            return {"ok": False, "code": "colab_setup", "file": key, "path": rpath,
                    "err": "Colab CLI is not connected."}
        out = self._wsl_run(self.colab.script_argv("provision.py", ["fetch", self.session, rpath, "35"]), timeout=50)
        if "__BEGIN__" not in out:
            err = (out.strip().splitlines() or ["log file not available yet"])[-1][:200]
            return {
                "ok": False, "code": "not_found", "file": key, "path": rpath,
                "lines": [], "total_lines": 0, "fetched_at": time.time(),
                "stage": stage, "err": self._scrub(err),
            }
        body = out.split("__BEGIN__", 1)[1]
        if "__END__" in body:
            body = body.rsplit("__END__", 1)[0]
        body = self._scrub(body.strip("\r\n"))
        all_lines = body.splitlines()
        shown = all_lines[-tail:] if len(all_lines) > tail else all_lines
        return {
            "ok": True, "file": key, "path": rpath,
            "lines": shown, "total_lines": len(all_lines),
            "truncated": len(all_lines) > tail,
            "fetched_at": time.time(), "stage": stage,
        }

    @staticmethod
    def _infer_cat_level(line: str) -> tuple[str, str]:
        s = line.strip()
        lvl = "error" if s.startswith("!!") else "info"
        low = s.lower()
        if "[colab]" in low or "colab_auth" in low:
            cat = "colab"
        elif any(tag in low for tag in ("[up", "[restore]", "[down]", "[bootstrap", "[serve",
                                        "stage=", "cloudflared", "tunnel")):
            cat = "vm"
        elif "[proxy]" in low:
            cat = "proxy"
        elif "[cfg]" in low:
            cat = "cfg"
        else:
            cat = "ctrl"
        return cat, lvl

    def emit(self, cat: str, level: str, msg: str) -> None:
        """Append one or more timestamped lines to the log buffer, wake SSE streams,
        and echo per line to stderr so the server terminal stays verbose."""
        if msg is None:
            return
        text = self._scrub(_sanitize(str(msg)))
        lines = text.splitlines() or [""]
        echo_lines = []
        with self.lock:
            if level == "debug" and not self.verbose:
                return
            for raw_line in lines:
                line = raw_line.rstrip()
                if not line:
                    continue
                now = time.time()
                ts_str = time.strftime("%H:%M:%S", time.localtime(now)) + (".%03d" % int((now % 1) * 1000))
                self.log_seq += 1
                entry = {
                    "seq": self.log_seq,
                    "ts": round(now, 3),
                    "time": ts_str,
                    "cat": cat,
                    "level": level,
                    "msg": line,
                }
                self.log_entries.append(entry)
                self.log.append(line)
                if self.echo_logs:
                    tag = ("ERR  " if level == "error" else "WARN " if level == "warn"
                           else "DBG  " if level == "debug" else "")
                    echo_lines.append("%s [%-5s] %s%s\n" % (ts_str, cat, tag, line))
            self.log_cond.notify_all()
        if echo_lines and sys.stderr is not None:
            try:
                sys.stderr.write("".join(echo_lines))
                sys.stderr.flush()
            except Exception:
                pass

    def _log(self, line: str) -> None:
        cat, level = self._infer_cat_level(line)
        self.emit(cat, level, line)

    def logs(self, since: int = 0, limit: int = 400, cat: str | None = None,
             level: str | None = None, q: str | None = None) -> dict:
        lvl_rank = {"debug": 0, "info": 1, "warn": 2, "error": 3}
        min_rank = lvl_rank.get((level or "").lower(), 0)
        want_cat = (cat or "").lower().strip()
        needle = (q or "").lower().strip()
        with self.lock:
            items = [e for e in self.log_entries if e["seq"] > since]
            next_seq = self.log_seq
            total = len(self.log_entries)
            verbose = self.verbose
        if want_cat and want_cat != "all":
            items = [e for e in items if e["cat"] == want_cat]
        if min_rank > 0:
            items = [e for e in items if lvl_rank.get(e["level"], 1) >= min_rank]
        if needle:
            items = [e for e in items if needle in e["msg"].lower() or needle in e["cat"].lower()]
        if limit and len(items) > limit:
            items = items[-limit:]
        return {"lines": items, "next_seq": next_seq, "total": total, "verbose": verbose}

    def wait_logs(self, since: int, timeout: float = 15.0) -> list[dict]:
        """Block until log entries newer than `since` arrive or `timeout` elapses."""
        deadline = time.time() + timeout
        with self.lock:
            while self.log_seq <= since:
                rem = deadline - time.time()
                if rem <= 0:
                    return []
                self.log_cond.wait(rem)
            return [e for e in self.log_entries if e["seq"] > since]

    def clear_logs(self) -> dict:
        with self.lock:
            self.log_entries.clear()
            self.log.clear()
        self.emit("ctrl", "info", "log buffer cleared")
        return {"ok": True, "code": "logs_cleared"}

    def set_verbose(self, enabled: bool) -> dict:
        with self.lock:
            self.verbose = bool(enabled)
        self.emit("ctrl", "info", "verbose logging %s" % ("enabled" if self.verbose else "disabled"))
        return {"ok": True, "verbose": self.verbose}

    def _set_stage(self, stage: str, note=None) -> None:
        changed = None
        save_led = False
        with self.lock:
            cur = self.state["stage"]
            # a late log line must not revive a job that is stopping or over
            if cur in ("stopping", "stopped", "failed"):
                return
            if cur == "ready" and stage != "ready":
                return
            if (cur in STAGE_ORDER and stage in STAGE_ORDER
                    and STAGE_ORDER.index(stage) < STAGE_ORDER.index(cur)):
                return
            if cur != stage:
                self.stage_started = time.time()
                changed = (cur, stage)
            floor = STAGE_SPAN.get(stage, (100.0, 100.0))[0]
            self.state["stage"] = stage
            self.state["progress"] = max(self.state["progress"], floor)
            if note:
                self.state["note"] = note
            op = self.ledger.get("open")
            if op is not None and isinstance(op.get("applying"), dict):
                if stage == "ready":
                    op.pop("applying", None)
                    save_led = True
                elif stage in ("uploading", "bootstrapping", "loading") and op["applying"].get("phase") != stage:
                    op["applying"]["phase"] = stage
                    save_led = True
        if save_led:
            self._save_ledger()
        if changed:
            self.emit("ctrl", "info", "stage: %s -> %s" % changed)

    def _absorb(self, raw: str) -> None:
        line = raw.strip()
        if not line:
            return
        self._log(line)
        if "restoring/creating the " in line or "attaching to existing Colab VM" in line:
            return self._set_stage("requesting", _note("stage.requesting"))
        m = re.search(r"\[restore\] box: (.+)", line)
        if m:
            return self._set_stage("requesting", _note("box", box=m.group(1)))
        m = re.search(r"\[restore\] ready: session '([^']+)' -> (\S+)", line)
        if m:
            if m.group(1) == self.session:
                self._learn_endpoint(m.group(2))   # before any `colab sessions` has run
            return
        if "uploading the toolkit" in line:
            return self._set_stage("uploading", _note("stage.uploading"))
        if "bootstrapping (runtime" in line:
            return self._set_stage("bootstrapping", _note("stage.bootstrapping"))
        if "waiting up to" in line:
            return self._set_stage("bootstrapping", _note("waiting"))
        if re.search(r"\] READY$", line):
            with self.lock:
                self.saw_ready = True
                self.state["progress"] = 99.0
                # a fresh idle clock: the idle stop counts from the job's start until
                # now, and a load slower than the idle window (a first pull, a slow
                # mirror) was stopped by the first watch tick after it came up
                self.last_activity = time.time()
                if self.job_recipe:
                    # the rail shows this; it is the model the recipe asked for
                    self.state["live_model"] = self.job_recipe["model"]
                    self.state["selected"] = self.job_recipe["id"]
            # Stay in `loading` at 99% until _after_ready() confirms the tunnel answers 200.
            return self._set_stage("loading", _note("ready.fetching"))
        m = re.search(r"stage:\s+stage=(\w+)", line)
        if m:
            # serve.sh writes the published address into STATUS -- the quick
            # tunnel's hostname, or PUBLIC_URL for a named tunnel -- so it is read
            # here as well as from the trycloudflare pattern below.
            u = re.search(r"\burl=(https?://\S+)", line)
            if u:
                with self.lock:
                    self.state["endpoint"]["base"] = u.group(1).rstrip("/") + "/v1"
            rail = VM_STAGES.get(m.group(1))
            if rail:
                return self._set_stage(rail, _note("vm", vm=m.group(1)))
            return
        m = re.search(r"gpu_MiB:\s+([\d.]+),\s*([\d.]+)", line)
        if m:
            with self.lock:
                if self.state["stage"] not in ("stopping", "stopped", "failed"):
                    self.state["note"] = _note("vram", used=m.group(1), total=m.group(2))
            return
        m = re.search(r"(https://[a-z0-9-]+\.trycloudflare\.com)", line)
        if m:
            with self.lock:
                self.state["endpoint"]["base"] = m.group(1) + "/v1"
            return
        if "!!" in line or "BOOTSTRAP_FAILED" in line:
            with self.lock:
                if self.state["stage"] not in ("stopping", "stopped", "failed"):
                    self.state["note"] = _note("raw", text=line)

    # ---- background loops ------------------------------------------------- #

    def _beat(self) -> None:
        """Time-based floor for the bar: `up` sleeps 45 s between status lines."""
        while True:
            time.sleep(2.0)
            with self.lock:
                stage = self.state["stage"]
                if stage in ("ready", "failed", "stopped", "idle", "stopping"):
                    return
                floor, ceil = STAGE_SPAN.get(stage, (0.0, 0.0))
                elapsed = time.time() - self.stage_started
                grown = floor + (ceil - floor) * min(
                    1.0, elapsed / STAGE_SECS.get(stage, 120.0))
                self.state["progress"] = round(max(self.state["progress"], grown), 1)
                max_s = self._recipe_wait_min(self.job_recipe) * 60.0
                overdue = (not self.reusing_vm) and (time.time() - self.job_started > max_s)
            if overdue:
                self._log("[fe] job ran past %.0f min -- stopping" % (max_s / 60.0))
                self.stop("job_timeout")
                return

    def _watch(self) -> None:
        last_probe = time.time()             # _probe_cli does the first one
        last_balance = time.time()
        last_hold = 0.0
        while True:
            time.sleep(5.0)
            self._refresh_money()
            now = time.time()
            if now - last_balance > BALANCE_EVERY_S:
                last_balance = now
                if self.colab.ready():
                    self._balance_soon()
            with self.lock:
                stage = self.state["stage"]
                op = self.ledger.get("open")
                idle = self._idle_now(now) if stage == "ready" and op else None
                self.state["idle_left_s"] = (None if idle is None
                                             else int(max(0, self.idle_stop_min * 60 - idle)))
                holding = stage == "ready" and bool(op) and self._in_use(now)
                self.state["keepalive"]["holding"] = holding
                hold_every = (KEEPALIVE_EVERY_S if self.state["keepalive"].get("at")
                              else KEEPALIVE_FIRST_S)
                beat_due = self._beat_due(now, holding)
                in_charge_h = (now - self.charge_started) / 3600.0 if self.charge_started else 0.0
                # The ledger's `seen` mark: if this process dies with a box up, the next
                # one bills that session up to here plus Colab's idle prune, not to "now".
                if op and not self.stale and now - op.get("seen", 0) > 60:
                    op["seen"] = now
                    self._save_ledger()
                busy = self.coupling
            if stage == "ready" and op:
                if idle is not None and self.idle_stop_min > 0 and idle > self.idle_stop_min * 60:
                    self._log("[fe] idle for %d min -- stopping the VM" % int(idle / 60))
                    self.stop("idle")
                elif in_charge_h > self.max_session_h:
                    self._log("[fe] in charge for %.1f h -- stopping the VM" % in_charge_h)
                    self.stop("max_hours")
                elif holding and (now - last_hold >= hold_every or beat_due):
                    last_hold = now
                    threading.Thread(target=self._keep_alive, kwargs={"heartbeat": beat_due},
                                     daemon=True).start()
            elif stage in ("idle", "stopped", "failed") and not busy \
                    and now - last_probe > SESSIONS_EVERY_S and self._colab_ops():
                last_probe = now
                threading.Thread(target=self.couple, args=("probe",), daemon=True).start()

    def _beat_due(self, now: float, holding: bool) -> bool:
        """Whether this hold tick carries a heartbeat: every HEARTBEAT_EVERY_S while
        the box is in use, and a failed one again after HEARTBEAT_RETRY_S. The
        caller holds the lock."""
        hb = self.state["heartbeat"]
        return holding and now - (hb.get("tried_at") or 0) >= HEARTBEAT_RETRY_S and (
            hb.get("ok") is not True or now - (hb.get("at") or 0) >= HEARTBEAT_EVERY_S)

    def _keep_alive(self, ping: bool = True, heartbeat: bool = False) -> None:
        """Tell Colab the box is in use, and put back the CLI's record of it if the
        CLI dropped it (scripts/colab_keepalive.py). ping=False only does the
        second: coupling needs the record, and is not use.

        heartbeat=True also runs scripts/heartbeat.py on the box's kernel: the use
        Colab counts -- the ping alone did not hold a box (on 2026-09-26 one was
        reclaimed 40 s after a successful ping, 22 min after its last kernel
        execution) -- and one line of the box's health, which is kept here too.
        It goes over Colab's own channel, so it still answers when the tunnel does
        not, and says which part stopped."""
        beat = heartbeat and ping
        with self.lock:
            if self.keepalive_busy:
                return
            self.keepalive_busy = True
            endpoint = self.known_endpoint
            stage = self.state["stage"]
            if beat:
                self.state["heartbeat"]["tried_at"] = time.time()
        try:
            if self.fake:
                out = "KEEPALIVE ok %s" % (endpoint or "rehearsal-a100-hm-0")
                if beat:
                    out += "\nHEARTBEAT " + json.dumps(self._fake_beat())
            else:
                args = (([] if ping else ["--no-ping"]) + (["--heartbeat"] if beat else [])
                        + [self.session])
                if endpoint and ENDPOINT_ID.match(endpoint):
                    args.append(endpoint)
                # with the CLI's own interpreter, wherever the Colab guide found it
                out = self.colab.run_script("colab_keepalive.py", args, timeout=90)
            # `KEEPALIVE ok <endpoint>[ reattached]` | `KEEPALIVE_GONE` | `KEEPALIVE_ERROR <why>`
            m = re.search(r"^KEEPALIVE( ok|_GONE|_ERROR)\b[ \t]*(.*)$", out, re.M)
            kind = m.group(1).strip() if m else "_ERROR"
            rest = (m.group(2) if m else (out.strip().splitlines() or ["no answer"])[-1]).strip()
            # `HEARTBEAT <json>` | `HEARTBEAT_ERROR <why>`, after an ok when one was asked for
            data, beat_err = None, None
            if beat and kind == "ok":
                h = re.search(r"^HEARTBEAT(_ERROR)?[ \t]+(.*)$", out, re.M)
                if h is None:
                    beat_err = "no answer"
                elif h.group(1):
                    beat_err = (h.group(2).strip() or "?")[:160]
                else:
                    try:
                        data = json.loads(h.group(2))
                    except ValueError:
                        data = None
                    if not isinstance(data, dict):
                        data, beat_err = None, "an unreadable heartbeat"
            now = time.time()
            with self.lock:
                # a box that stopped while the call was out gets no hold painted on it
                current = self.state["stage"] == stage
                hold = self.state["keepalive"]
                before = (hold.get("ok"), hold.get("err"))
                hb = self.state["heartbeat"]
                beat_before = hb.get("err")
                if kind == "ok":
                    if ping and current:
                        hold.update(ok=True, err=None, at=now)
                    if beat and current:
                        if data is not None:
                            hb.update(at=now, ok=True, err=None, data=data)
                            if self.state.get("machine_source") != "server":
                                hb_mach = self._machine_from_heartbeat(data)
                                if hb_mach:
                                    self.state.update(machine=hb_mach, machine_at=now,
                                                      machine_source="heartbeat")
                        else:
                            hb.update(ok=False, err=beat_err)
                elif current:
                    hold.update(ok=False, err="gone" if kind == "_GONE" else rest[:160])
                after = (hold.get("ok"), hold.get("err"))
            if kind == "ok" and rest.split():
                self._learn_endpoint(rest.split()[0])
            if kind == "ok" and rest.endswith(" reattached"):
                self._log("[fe] the CLI had dropped its record of %s; registered it again (%s)"
                          % (self.session, rest.split()[0]))
            if kind == "_GONE":
                self._log("[fe] Colab lists no assignment for %s -- the VM is gone" % self.session)
                if ping and stage == "ready" and current:
                    threading.Thread(target=self.couple, args=("rediscover",), daemon=True).start()
            elif kind == "_ERROR" and after != before:
                self._log("!! keep-alive failed: %s" % rest[:160])
            elif kind == "ok" and ping and current and before[0] is not True:
                self._log("[fe] keep-alive: Colab holds %s while it is in use" % self.session)
            if beat and kind == "ok" and current:
                self._keep_beat(now, data, beat_err)
                if data is not None:
                    g = data.get("gpu") or {}
                    sv = data.get("server") or {}
                    tn = data.get("tunnel") or {}
                    self.emit("link", "debug",
                              "heartbeat ok: gpu=%s%% %sC server=%s tunnel=%s took=%sms"
                              % (g.get("util_pct", "?"), g.get("temp_c", "?"),
                                 sv.get("health", "?"), tn.get("public", "?"),
                                 data.get("took_ms", "?")))
                if beat_err != beat_before:
                    # said once per change: a kernel that stops answering is the box
                    # Colab reclaims in ~20 min, whatever the ping says
                    self._log("!! heartbeat failed: %s -- Colab may reclaim the box" % beat_err
                              if beat_err else "[fe] heartbeat answers again")
        finally:
            with self.lock:
                self.keepalive_busy = False

    def _keep_beat(self, now: float, data, err) -> None:
        """Every heartbeat, and every failed one, onto ~/.colabllm/heartbeat.jsonl: a
        reclaimed VM takes its own copy with it, and the next post-mortem starts here."""
        if not self.persist_ledger or self.fake:
            return
        path = os.path.join(self.state_dir, "heartbeat.jsonl")
        row = {"recv": round(now, 1), "session": self.session,
               "endpoint": self.known_endpoint, "ok": data is not None}
        row.update(data if data is not None else {"error": err})
        try:
            os.makedirs(self.state_dir, exist_ok=True)
            if os.path.exists(path) and os.path.getsize(path) > HEARTBEAT_LOG_MAX:
                os.replace(path, path + ".1")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        except OSError as exc:
            self._log("!! could not keep the heartbeat: %r" % exc)

    def _fake_beat(self) -> dict:
        """What the rehearsal's box says: an A100 at rest, everything answering."""
        return {"at": int(time.time()), "uptime_s": 600,
                "gpu": {"util_pct": 0.0, "mem_used_mib": 74000.0, "mem_total_mib": 81920.0,
                        "temp_c": 34.0, "power_w": 60.0},
                "ram": {"used_gib": 93.0, "total_gib": 167.1}, "disk_free_gib": 86.0,
                "server": {"proc": True, "health": 200, "ms": 2, "requests": 0, "in_flight": 0},
                "tunnel": {"proc": True, "url": None, "public": 200, "ms": 180}, "took_ms": 900}

    def _probe_balance(self) -> None:
        """The account's real compute-unit balance and burn rate, from Colab itself."""
        if self.fake or not self.colab.ready():
            return
        out = self.colab.run_script("colab_ccu.py", timeout=90)
        m = re.search(r"^CCU (\{.*\})\s*$", out, re.M)
        if not m:
            self._log("!! balance probe failed: %s" % (out.strip().splitlines() or ["?"])[-1][:160])
            return
        data = json.loads(m.group(1))
        cu = data.get("balance")
        rate = data.get("rate_per_hour")
        assigns = data.get("assignments")
        with self.lock:
            self.state["balance"] = {"cu": cu, "rate": rate,
                                     "assignments": assigns,
                                     "checked_at": time.time()}
            sig = (round(cu, 2) if isinstance(cu, (int, float)) else cu, rate, assigns)
            changed = sig != self._last_balance_log
            self._last_balance_log = sig
            self._record_observed_rate_locked()
        self.emit("money", "info" if changed else "debug",
                  "balance: %s CU (rate=%s/h, assignments=%s)"
                  % (("%.2f" % cu) if isinstance(cu, (int, float)) else cu, rate, assigns))

    def _balance_soon(self) -> None:
        threading.Thread(target=self._probe_balance, daemon=True).start()

    def terminate_session(self, endpoint: str) -> dict:
        """Unassign a specific live Colab VM by endpoint ID."""
        self.ack_alert()
        ep = (endpoint or "").strip()
        if not ep or not ENDPOINT_ID.match(ep):
            return {"ok": False, "code": "bad_endpoint"}
        if not self.fake and not self.colab.ready():
            return {"ok": False, "code": "colab_setup", "stage": self.colab.snapshot().get("stage")}
        self.emit("colab", "info", "terminating Colab VM %s" % ep)
        if self.fake:
            out = "TERMINATED " + ep
            if ep == "rehearsal-a100-hm-0":
                self.fake_vm_down = True
        else:
            out = self.colab.run_script("colab_vm.py", ["terminate", "--endpoint", ep], timeout=120)
        ok = ("TERMINATED " + ep) in out
        if not ok:
            err = (out.strip().splitlines() or ["terminate failed"])[-1][:200]
            self.emit("colab", "error", "terminate %s failed: %s" % (ep, err))
            return {"ok": False, "code": "terminate_failed", "err": err}
        was_ours = False
        with self.lock:
            was_ours = (ep == self.known_endpoint)
            if was_ours:
                self.known_endpoint = None
        if was_ours:
            cu = self._close_session("manual")
            with self.lock:
                self._let_go()
                self.state.update(stage="stopped", progress=0.0,
                                  note=_note("stopped", reason="manual", cu=round(cu, 2)),
                                  foot=_note("foot.stopped", reason="manual"))
            self._refresh_money()
        sessions = self._probe_sessions() or []
        self._probe_balance()
        self.emit("colab", "info", "terminated Colab VM %s (remaining=%d)" % (ep, len(sessions)))
        return {"ok": True, "code": "vm_terminated", "endpoint": ep, "remaining": len(sessions)}

    _VM_SINGLE_SHAPE = frozenset({"L4", "G4", "H100", "V5E1", "V6E1"})
    _VM_FALLBACK_CU = {
        ("T4", "st"): 1.17,
        ("T4", "hm"): 1.87,
        ("L4", "st"): 1.80,
        ("A100", "st"): 8.16,
        ("A100", "hm"): 10.99,
        ("G4", "st"): 11.20,
        ("H100", "st"): 18.00,
        ("V5E1", "st"): 2.95,
        ("V6E1", "st"): 4.05,
        ("NONE", "st"): 0.08,
        ("NONE", "hm"): 0.14,
    }

    def _load_observed_rates(self) -> dict:
        if not self.persist_ledger or self.fake:
            return {}
        try:
            with open(self.observed_rates_path, encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                out = {}
                for k, v in raw.items():
                    if isinstance(v, dict) and isinstance(v.get("cu_per_hour"), (int, float)) and v["cu_per_hour"] > 0:
                        out[str(k)] = dict(v)
                return out
        except Exception:
            pass
        return {}

    def _save_observed_rates(self) -> None:
        if not self.persist_ledger or self.fake:
            return
        try:
            os.makedirs(self.state_dir, exist_ok=True)
            tmp = self.observed_rates_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.observed_rates, fh, indent=2, sort_keys=True)
            os.replace(tmp, self.observed_rates_path)
        except Exception:
            pass

    def _norm_vm_key(self, acc: str, shape: str) -> tuple[str, str]:
        a = str(acc or "NONE").strip().upper()
        if a == "CPU":
            a = "NONE"
        s = "hm" if str(shape or "st").strip().lower() in ("hm", "high", "high_ram", "high-ram") else "st"
        if a in self._VM_SINGLE_SHAPE:
            s = "st"
        return a, s

    def _vm_cu_rate_info(self, acc: str, shape: str) -> dict:
        a, s = self._norm_vm_key(acc, shape)
        key = "%s:%s" % (a, s)
        obs = self.observed_rates.get(key)
        if obs and isinstance(obs.get("cu_per_hour"), (int, float)) and obs["cu_per_hour"] > 0:
            return {
                "cu_per_hour": round(float(obs["cu_per_hour"]), 2),
                "measured": True,
                "source": "live",
                "at": obs.get("at"),
            }
        for g in REGISTRY["gpus"]:
            ga, gs = self._norm_vm_key(g.get("accelerator", ""), g.get("shape", "st"))
            if ga == a and gs == s:
                f = (g.get("facts") or {}).get("cu_per_hour") or {}
                measured = bool(f.get("measured"))
                return {
                    "cu_per_hour": round(float(g["cu_per_hour"]), 2),
                    "measured": measured,
                    "source": "measured" if measured else "estimated",
                }
        cu = self._VM_FALLBACK_CU.get((a, s), 0.14 if s == "hm" else 0.08)
        return {"cu_per_hour": round(float(cu), 2), "measured": False, "source": "estimated"}

    def _build_vm_cu_rates(self) -> dict:
        keys = (
            ("T4", "st"), ("T4", "hm"), ("L4", "st"),
            ("A100", "st"), ("A100", "hm"), ("G4", "st"), ("H100", "st"),
            ("V5E1", "st"), ("V6E1", "st"), ("NONE", "st"), ("NONE", "hm"),
        )
        return {"%s:%s" % (a, s): self._vm_cu_rate_info(a, s) for a, s in keys}

    def _catalog_with_observed_rates(self) -> tuple[list[dict], list[dict]]:
        """Return copies of GPUS and RECIPES with any live-observed ccu-info CU/h rates
        applied so the Pareto chart, GPU cards, and recipe picker always reflect real billing."""
        if not self.observed_rates:
            return GPUS, RECIPES
        gpu_rate_by_id = {}
        gpus_out = []
        for g in GPUS:
            a, s = self._norm_vm_key(g.get("accelerator", ""), g.get("shape", "st"))
            obs = self.observed_rates.get("%s:%s" % (a, s))
            if obs and isinstance(obs.get("cu_per_hour"), (int, float)) and obs["cu_per_hour"] > 0:
                cu = round(float(obs["cu_per_hour"]), 2)
                g2 = dict(g)
                g2["cu_per_hour"] = cu
                facts = dict(g.get("facts") or {})
                facts["cu_per_hour"] = {
                    "v": cu,
                    "measured": True,
                    "src": "Live Colab /tun/m/ccu-info consumptionRateHourly observed on this account",
                }
                g2["facts"] = facts
                gpus_out.append(g2)
                gpu_rate_by_id[g["id"]] = cu
            else:
                gpus_out.append(g)
        if not gpu_rate_by_id:
            return GPUS, RECIPES
        recipes_out = []
        for r in RECIPES:
            cu = gpu_rate_by_id.get(r.get("gpu"))
            if cu is not None:
                r2 = dict(r)
                r2["cu_per_hour"] = cu
                facts = dict(r.get("facts") or {})
                facts["cu_per_hour"] = {
                    "v": cu,
                    "measured": True,
                    "src": "Live Colab /tun/m/ccu-info consumptionRateHourly observed on this account",
                }
                r2["facts"] = facts
                recipes_out.append(r2)
            else:
                recipes_out.append(r)
        return gpus_out, recipes_out

    def _record_observed_rate_locked(self) -> None:
        """Learn the exact live CU/h for a (hardware, shape) pair whenever Colab reports
        a single active assignment via /tun/m/ccu-info. Caller holds self.lock."""
        if self.fake:
            return
        bal = self.state.get("balance") or {}
        bill = self.state.get("billing") or {}
        sessions = bill.get("sessions") or []
        rate = bal.get("rate")
        if bal.get("assignments") != 1 or len(sessions) != 1 or not isinstance(rate, (int, float)) or rate <= 0:
            return
        sess = sessions[0]
        hw = str(sess.get("hardware") or "").strip().upper()
        if not hw or hw == "?":
            return
        sh_raw = str(sess.get("shape") or "st")
        a, s = self._norm_vm_key(hw, "hm" if sh_raw.lower().startswith("high") else "st")
        key = "%s:%s" % (a, s)
        r_val = round(float(rate), 2)
        prev = self.observed_rates.get(key)
        self.observed_rates[key] = {
            "cu_per_hour": r_val,
            "at": int(time.time()),
            "endpoint": sess.get("endpoint"),
        }
        self.state["vm_cu_rates"] = self._build_vm_cu_rates()
        gpus_live, recipes_live = self._catalog_with_observed_rates()
        self.state["gpus"] = gpus_live
        self.state["recipes"] = recipes_live
        sess["cu_per_hour"] = r_val
        sess["cu_measured"] = True
        if not prev or prev.get("cu_per_hour") != r_val:
            self._save_observed_rates()

    def _play_os_sound_once(self) -> bool:
        """Play a short OS notification chime (non-blocking). Immune to browser
        background-tab throttling and autoplay suspension."""
        try:
            if sys.platform == "darwin":
                afplay = shutil.which("afplay") or ("/usr/bin/afplay" if os.path.exists("/usr/bin/afplay") else None)
                if not afplay:
                    return False
                for snd in ("/System/Library/Sounds/Glass.aiff", "/System/Library/Sounds/Ping.aiff"):
                    if os.path.exists(snd):
                        subprocess.Popen([afplay, snd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        return True
                return False
            if os.name == "nt":
                import winsound
                winsound.MessageBeep(winsound.MB_OK)
                return True
            paplay = shutil.which("paplay")
            if paplay:
                for snd in ("/usr/share/sounds/freedesktop/stereo/complete.oga",
                            "/usr/share/sounds/freedesktop/stereo/bell.oga"):
                    if os.path.exists(snd):
                        subprocess.Popen([paplay, snd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        return True
        except Exception:
            pass
        return False

    def _has_os_audio(self) -> bool:
        if sys.platform == "darwin":
            return bool(shutil.which("afplay") or os.path.exists("/usr/bin/afplay"))
        if os.name == "nt":
            return True
        return bool(shutil.which("paplay"))

    def _send_os_notification(self, title: str, body: str) -> None:
        try:
            if sys.platform == "darwin":
                osa = shutil.which("osascript") or ("/usr/bin/osascript" if os.path.exists("/usr/bin/osascript") else None)
                if osa:
                    script = "display notification %s with title %s" % (json.dumps(body), json.dumps(title))
                    subprocess.Popen([osa, "-e", script], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif sys.platform.startswith("linux"):
                ns = shutil.which("notify-send")
                if ns:
                    subprocess.Popen([ns, title, body], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    def _start_os_alert(self, kind: str, title: str, body: str) -> None:
        """Start a repeating 5s native OS ping + notification until ack_alert() is called
        (or 10 min safety cap). Disabled in rehearsal/unit tests."""
        if self.fake or not self.persist_ledger:
            return
        os_audio = self._has_os_audio()
        with self.lock:
            self._alert_stop.set()
            stop_ev = threading.Event()
            self._alert_stop = stop_ev
            self._alert_seq += 1
            alert_id = "alert-%d" % self._alert_seq
            self.state["os_alert"] = {
                "id": alert_id,
                "kind": kind,
                "title": title,
                "body": body,
                "os_audio": os_audio,
                "at": time.time(),
            }
        self._send_os_notification(title, body)
        if not os_audio:
            return

        def _loop():
            for _ in range(120):   # up to 10 min (120 * 5s)
                if stop_ev.is_set():
                    return
                self._play_os_sound_once()
                if stop_ev.wait(5.0):
                    return
            with self.lock:
                if (self.state.get("os_alert") or {}).get("id") == alert_id:
                    self.state["os_alert"] = None

        threading.Thread(target=_loop, daemon=True, name="colabllm-os-alert").start()

    def ack_alert(self, alert_id: str | None = None) -> dict:
        """Stop any active repeating OS alert chime (called when the user interacts with the page)."""
        with self.lock:
            cur = self.state.get("os_alert")
            if alert_id and cur and cur.get("id") != alert_id:
                return {"ok": True, "cleared": False}
            self._alert_stop.set()
            was = cur is not None
            self.state["os_alert"] = None
        return {"ok": True, "cleared": was}

    def _estimate_vm_cu(self, acc: str, shape: str) -> float:
        return self._vm_cu_rate_info(acc, shape)["cu_per_hour"]

    def _parse_vm_target(self, raw: dict, defaults: dict) -> tuple[dict | None, str | None]:
        acc = str(raw.get("accelerator") or defaults.get("accelerator") or "T4").strip().upper()
        if acc == "CPU":
            acc = "NONE"
        valid_accs = {"T4", "L4", "A100", "G4", "H100", "V5E1", "V6E1", "NONE"}
        if acc not in valid_accs:
            return None, "bad_accelerator"
        variant = "DEFAULT" if acc == "NONE" else ("TPU" if acc in ("V5E1", "V6E1") else "GPU")
        raw_shape = str(raw.get("shape") or defaults.get("shape") or "st").strip().lower()
        shape = "hm" if raw_shape in ("hm", "high", "high_ram", "high-ram") else "st"
        if acc in ("L4", "G4", "H100", "V5E1", "V6E1"):
            shape = "st"
        try:
            raw_retries = raw.get("retries")
            if raw_retries is None:
                raw_retries = defaults.get("retries")
            if raw_retries is None:
                raw_retries = 10
            retries = max(0, min(1000, int(raw_retries)))
            backoff_s = max(1.0, min(600.0, float(raw.get("backoff_s", defaults.get("backoff_s", 15)))))
            max_backoff_s = max(backoff_s, min(600.0, float(
                raw.get("max_backoff_s", defaults.get("max_backoff_s", 60))
            )))
            def_rt = defaults.get("read_timeout_s")
            if def_rt is None:
                def_rt = 360 if variant == "TPU" else 180
            read_timeout_s = max(15.0, min(600.0, float(raw.get("read_timeout_s", def_rt))))
        except (TypeError, ValueError):
            return None, "bad_retry_policy"
        raw_bm = str(raw.get("backoff_mode") or defaults.get("backoff_mode") or "exponential").lower()
        backoff_mode = "fixed" if raw_bm == "fixed" else "exponential"
        cu_info = self._vm_cu_rate_info(acc, shape)
        cu_h = cu_info["cu_per_hour"]
        return {
            "accelerator": acc, "variant": variant, "shape": shape,
            "cu_per_hour": cu_h, "cu_measured": cu_info["measured"],
            "cu_source": cu_info["source"],
            "usd_per_hour": round(cu_h * 0.0999, 2),
            "retries": retries, "backoff_s": backoff_s, "max_backoff_s": max_backoff_s,
            "backoff_mode": backoff_mode, "read_timeout_s": int(read_timeout_s),
        }, None

    def _sync_vm_request_primary(self) -> None:
        """Keep legacy `state['vm_request']` pointing at the latest running or most recent strategy. Caller holds lock."""
        reqs = self.state.get("vm_requests") or []
        running = next((r for r in reqs if r.get("status") == "running"), None)
        self.state["vm_request"] = running or (reqs[0] if reqs else None)

    def _find_vm_req(self, req_id: str) -> dict | None:
        for r in (self.state.get("vm_requests") or []):
            if r.get("id") == req_id:
                return r
        return None

    def _terminate_req_procs(self, procs: list) -> None:
        for proc in procs:
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass

    def request_vm(self, body: dict, confirm: bool = False) -> dict:
        """Request one or more Colab VMs with custom retry strategies (race, waterfall, or independent).

        Requires explicit confirm=True before starting any Colab assign calls.
        """
        raw_targets = body.get("targets")
        if isinstance(raw_targets, list) and raw_targets:
            target_inputs = raw_targets[:6]
        else:
            target_inputs = [body]

        defaults = {
            "retries": body.get("retries", 10),
            "backoff_s": body.get("backoff_s", 15),
            "max_backoff_s": body.get("max_backoff_s", 60),
            "backoff_mode": body.get("backoff_mode", "exponential"),
            "read_timeout_s": body.get("read_timeout_s"),
        }
        targets = []
        seen_keys = set()
        for raw_t in target_inputs:
            if not isinstance(raw_t, dict):
                return {"ok": False, "code": "bad_accelerator"}
            spec, err = self._parse_vm_target(raw_t, defaults)
            if err:
                return {"ok": False, "code": err}
            key = (spec["accelerator"], spec["shape"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            targets.append(spec)
        if not targets:
            return {"ok": False, "code": "bad_accelerator"}

        raw_mode = str(body.get("mode") or "race").strip().lower()
        mode = raw_mode if raw_mode in ("race", "waterfall", "independent") else "race"
        if "auto_cancel_others" in body:
            auto_cancel = bool(body.get("auto_cancel_others"))
        else:
            auto_cancel = (mode != "independent")
        if mode == "waterfall":
            auto_cancel = True

        idle_stop_min, idle_err = self._parse_idle_stop_min(body.get("idle_stop_min"))
        if idle_err:
            return {"ok": False, "code": idle_err}

        if not self.fake and not self.colab.ready():
            return {"ok": False, "code": "colab_setup", "stage": self.colab.snapshot().get("stage")}

        new_runners = 1 if mode == "waterfall" else len(targets)
        with self.lock:
            active_n = sum(1 for r in (self.state.get("vm_requests") or []) if r.get("status") == "running")
            if active_n + new_runners > 6:
                return {"ok": False, "code": "too_many_requests", "active": active_n, "limit": 6}

        cus = [t["cu_per_hour"] for t in targets]
        first = targets[0]
        warn = dict(
            first,
            mode=mode,
            auto_cancel_others=auto_cancel,
            targets=targets,
            idle_stop_min=idle_stop_min,
            max_session_h=self.max_session_h,
            min_cu_per_hour=round(min(cus), 2),
            max_cu_per_hour=round(max(cus), 2),
            total_cu_per_hour=round(sum(cus), 2),
            max_usd_per_hour=round(max(cus) * 0.0999, 2),
            total_usd_per_hour=round(sum(cus) * 0.0999, 2),
        )
        if not confirm:
            return {"ok": True, "code": "confirm_required", "warning": warn}

        now = time.time()
        started = []
        led_changed = False
        with self.lock:
            led_changed = self._apply_idle_stop_min_locked(idle_stop_min)
            self.vm_req_seq += 1
            group_id = "grp-%d-%s" % (self.vm_req_seq, secrets.token_hex(3))
            self.vm_req_groups[group_id] = {
                "mode": mode,
                "auto_cancel_others": auto_cancel,
                "winner_id": None,
                "winner_acc": None,
            }
            if mode == "waterfall":
                self.vm_req_seq += 1
                req_id = "req-%d-%s" % (self.vm_req_seq, secrets.token_hex(3))
                entry = dict(
                    first,
                    id=req_id, group_id=group_id, mode="waterfall",
                    auto_cancel_others=True,
                    idle_stop_min=idle_stop_min,
                    targets=list(targets), active_target_idx=0,
                    status="running", attempt=0, max_attempts=first["retries"],
                    delay_s=None, last_error=None, endpoint=None, granted_shape=None,
                    started_at=now, finished_at=None,
                )
                self.state["vm_requests"].insert(0, entry)
                started.append((entry, list(targets)))
            else:
                for spec in targets:
                    self.vm_req_seq += 1
                    req_id = "req-%d-%s" % (self.vm_req_seq, secrets.token_hex(3))
                    entry = dict(
                        spec,
                        id=req_id, group_id=group_id, mode=mode,
                        auto_cancel_others=auto_cancel,
                        idle_stop_min=idle_stop_min,
                        targets=[spec], active_target_idx=0,
                        status="running", attempt=0, max_attempts=spec["retries"],
                        delay_s=None, last_error=None, endpoint=None, granted_shape=None,
                        started_at=now, finished_at=None,
                    )
                    self.state["vm_requests"].insert(0, entry)
                    started.append((entry, [spec]))
            # Keep most recent 12 entries (always retaining all running entries)
            reqs = self.state["vm_requests"]
            running_list = [r for r in reqs if r.get("status") == "running"]
            done_list = [r for r in reqs if r.get("status") != "running"][:max(0, 12 - len(running_list))]
            self.state["vm_requests"] = running_list + done_list
            self._sync_vm_request_primary()

        if led_changed:
            self._save_ledger()
        label = " -> ".join("%s(%s)" % (t["accelerator"], t["shape"]) for t in targets)
        retries_lbl = "unlimited" if first["retries"] == 0 else str(first["retries"])
        idle_lbl = "off" if idle_stop_min <= 0 else ("%d min" % idle_stop_min)
        self.emit("colab", "info",
                  "custom VM strategy started [%s, auto_cancel=%s]: %s (retries=%s, backoff=%gs/%gs %s, idle_stop=%s)"
                  % (mode, auto_cancel, label, retries_lbl, first["backoff_s"],
                     first["max_backoff_s"], first["backoff_mode"], idle_lbl))
        for entry, runner_targets in started:
            threading.Thread(
                target=self._run_vm_request,
                args=(entry["id"], entry["group_id"], entry["mode"], runner_targets),
                daemon=True,
            ).start()
        return {
            "ok": True,
            "code": "vm_request_started",
            "group_id": group_id,
            "mode": mode,
            "idle_stop_min": idle_stop_min,
            "request": dict(started[0][0]),
            "requests": [dict(e) for e, _ in started],
        }

    def cancel_vm_request(self, req_id: str | None = None) -> dict:
        procs = []
        cancelled_ids = []
        now = time.time()
        with self.lock:
            for r in (self.state.get("vm_requests") or []):
                if r.get("status") != "running":
                    continue
                if req_id and req_id != "all" and r.get("id") != req_id:
                    continue
                rid = r["id"]
                self.vm_req_cancels.add(rid)
                r["status"] = "cancelled"
                r["delay_s"] = None
                r["finished_at"] = now
                cancelled_ids.append(rid)
                proc = self.vm_req_procs.pop(rid, None)
                if proc is not None:
                    procs.append(proc)
            self._sync_vm_request_primary()
        if not cancelled_ids:
            return {"ok": True, "code": "nothing_to_cancel"}
        self._terminate_req_procs(procs)
        self.emit("colab", "info", "cancelled %d custom VM request(s): %s"
                  % (len(cancelled_ids), ", ".join(cancelled_ids)))
        return {"ok": True, "code": "vm_request_cancelled", "cancelled": cancelled_ids}

    def dismiss_vm_request(self, req_id: str | None = None) -> dict:
        dismissed_ids = []
        with self.lock:
            reqs = self.state.get("vm_requests") or []
            kept = []
            for r in reqs:
                rid = r.get("id")
                is_finished = r.get("status") != "running"
                matches = not req_id or req_id == "all" or rid == req_id
                if is_finished and matches:
                    dismissed_ids.append(rid or str(r.get("finished_at") or ""))
                else:
                    kept.append(r)
            self.state["vm_requests"] = kept
            self._sync_vm_request_primary()
        return {"ok": True, "code": "vm_request_dismissed", "dismissed": dismissed_ids}

    def _claim_group_win(self, req_id: str, group_id: str, acc: str, ep: str) -> tuple[bool, list]:
        """Claim a VM win for `req_id`. Returns (keep_vm, sibling_procs_to_terminate)."""
        procs = []
        now = time.time()
        with self.lock:
            grp = self.vm_req_groups.get(group_id) or {}
            if not grp.get("auto_cancel_others"):
                return True, []
            if grp.get("winner_id") and grp["winner_id"] != req_id:
                return False, []
            grp["winner_id"] = req_id
            grp["winner_acc"] = acc
            for r in (self.state.get("vm_requests") or []):
                if r.get("group_id") == group_id and r.get("id") != req_id and r.get("status") == "running":
                    sib_id = r["id"]
                    self.vm_req_cancels.add(sib_id)
                    r["status"] = "cancelled"
                    r["delay_s"] = None
                    r["last_error"] = "Cancelled — %s assigned first (%s)" % (acc, ep)
                    r["finished_at"] = now
                    p = self.vm_req_procs.pop(sib_id, None)
                    if p is not None:
                        procs.append(p)
            self._sync_vm_request_primary()
        return True, procs

    def _run_vm_request(self, req_id: str, group_id: str, mode: str, targets: list[dict]) -> None:
        primary = targets[0]
        if self.fake:
            # Stagger slightly by accelerator order in rehearsal so race winners are deterministic
            delay_s = 0.25 + 0.08 * (len(primary["accelerator"]) % 3)
            time.sleep(delay_s)
            with self.lock:
                if req_id in self.vm_req_cancels:
                    return
            ep = "rehearsal-%s-%s-%s" % (primary["accelerator"].lower(), primary["shape"], req_id[-4:])
            keep, sib_procs = self._claim_group_win(req_id, group_id, primary["accelerator"], ep)
            self._terminate_req_procs(sib_procs)
            if not keep:
                with self.lock:
                    req = self._find_vm_req(req_id)
                    if req:
                        req.update(status="cancelled", delay_s=None,
                                   last_error="Auto-released duplicate race win",
                                   finished_at=time.time())
                        self._sync_vm_request_primary()
                return
            with self.lock:
                req = self._find_vm_req(req_id)
                if req:
                    req.update(status="succeeded", attempt=1, endpoint=ep,
                               accelerator=primary["accelerator"], shape=primary["shape"],
                               granted_shape="HIGH_RAM" if primary["shape"] == "hm" else "STANDARD",
                               delay_s=None, last_error=None, finished_at=time.time())
                sess = {
                    "name": "?", "endpoint": ep, "hardware": primary["accelerator"],
                    "shape": "High-RAM" if primary["shape"] == "hm" else "Standard",
                    "variant": primary["variant"],
                }
                sess["vram_gb"] = _session_vram_gb(sess["hardware"], sess["shape"], ep)
                sess["fitting_recipes"] = _fitting_recipes(sess)
                cur_s = list(self.state["billing"].get("sessions") or [])
                cur_s.append(sess)
                self.state["billing"].update(count=len(cur_s), sessions=cur_s,
                                             checked_at=time.time(), ok=True)
                self._sync_vm_request_primary()
            self.emit("colab", "info", "rehearsal custom VM assigned [%s]: %s" % (req_id, ep))
            return

        cli_args = [
            "request",
            "--retries", str(primary["retries"]),
            "--backoff", str(primary["backoff_s"]),
            "--max-backoff", str(primary["max_backoff_s"]),
            "--backoff-mode", primary["backoff_mode"],
            "--read-timeout", str(primary["read_timeout_s"]),
        ]
        if len(targets) > 1 or mode == "waterfall":
            cli_args += ["--targets-json", json.dumps([
                {"accelerator": t["accelerator"], "variant": t["variant"],
                 "shape": t["shape"], "read_timeout_s": t["read_timeout_s"]}
                for t in targets
            ])]
        else:
            cli_args += [
                "--accelerator", primary["accelerator"],
                "--variant", primary["variant"],
                "--shape", primary["shape"],
            ]
        argv = self.colab.script_argv("colab_vm.py", cli_args)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        kwargs = {"creationflags": 0x08000000} if os.name == "nt" else {}
        try:
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                                    errors="replace", bufsize=1, env=env, **kwargs)
        except Exception as exc:
            with self.lock:
                req = self._find_vm_req(req_id)
                if req:
                    req.update(status="failed", last_error=repr(exc), finished_at=time.time())
                self._sync_vm_request_primary()
            self.emit("colab", "error", "custom VM request spawn failed [%s]: %r" % (req_id, exc))
            return
        with self.lock:
            if req_id in self.vm_req_cancels:
                self._terminate_req_procs([proc])
                return
            self.vm_req_procs[req_id] = proc
        got_ok = False
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("REQ_ATTEMPT "):
                    try:
                        d = json.loads(line[len("REQ_ATTEMPT "):])
                        with self.lock:
                            req = self._find_vm_req(req_id)
                            if req and req.get("status") == "running":
                                req.update(
                                    attempt=d.get("attempt", 1),
                                    active_target_idx=d.get("target_idx", 0),
                                    accelerator=d.get("accelerator", req["accelerator"]),
                                    shape=d.get("shape", req["shape"]),
                                    delay_s=None,
                                )
                        max_lbl = "∞" if d.get("max_attempts") == 0 else d.get("max_attempts")
                        self.emit("colab", "info", "custom VM [%s] attempt %s/%s (%s %s, timeout=%ss)"
                                  % (req_id, d.get("attempt"), max_lbl,
                                     d.get("accelerator"), d.get("shape"), d.get("read_timeout")))
                    except Exception:
                        pass
                elif line.startswith("REQ_WAIT "):
                    try:
                        d = json.loads(line[len("REQ_WAIT "):])
                        with self.lock:
                            req = self._find_vm_req(req_id)
                            if req and req.get("status") == "running":
                                req.update(delay_s=d.get("delay_s"), last_error=d.get("error"))
                        max_lbl = "∞" if d.get("max_attempts") == 0 else d.get("max_attempts")
                        self.emit("colab", "warn", "custom VM [%s] %s attempt %s/%s failed, retrying in %ss: %s"
                                  % (req_id, d.get("accelerator") or primary["accelerator"],
                                     d.get("attempt"), max_lbl, d.get("delay_s"), d.get("error")))
                    except Exception:
                        pass
                elif line.startswith("REQ_OK "):
                    try:
                        d = json.loads(line[len("REQ_OK "):])
                        ep = d.get("endpoint") or ""
                        won_acc = d.get("accelerator") or primary["accelerator"]
                        keep, sib_procs = self._claim_group_win(req_id, group_id, won_acc, ep)
                        self._terminate_req_procs(sib_procs)
                        if not keep and ep:
                            self.emit("colab", "warn",
                                      "race duplicate VM %s (%s) auto-terminated to prevent double billing"
                                      % (ep, won_acc))
                            with self.lock:
                                req = self._find_vm_req(req_id)
                                if req:
                                    req.update(status="cancelled", delay_s=None,
                                               last_error="Auto-released duplicate race win (%s)" % ep,
                                               finished_at=time.time())
                                self._sync_vm_request_primary()
                            threading.Thread(target=self.terminate_session, args=(ep,), daemon=True).start()
                            continue
                        got_ok = True
                        with self.lock:
                            req = self._find_vm_req(req_id)
                            if req:
                                req.update(status="succeeded", endpoint=ep,
                                           accelerator=won_acc,
                                           shape=d.get("shape") or req["shape"],
                                           granted_shape=d.get("granted_shape"), delay_s=None,
                                           last_error=None, finished_at=time.time())
                            self._sync_vm_request_primary()
                        self.emit("colab", "info", "custom VM assigned [%s]: %s (%s %s)"
                                  % (req_id, ep, won_acc, d.get("granted_shape")))
                        self._start_os_alert(
                            "vm_acquired",
                            "ColabLLM · VM acquired (%s)" % won_acc,
                            "%s is live and billing — pick a recipe in ColabLLM." % ep,
                        )
                    except Exception:
                        pass
                elif line.startswith("REQ_FAIL "):
                    err = line[len("REQ_FAIL "):].strip()
                    with self.lock:
                        req = self._find_vm_req(req_id)
                        if req and req.get("status") == "running":
                            req.update(status="failed", last_error=err, delay_s=None,
                                       finished_at=time.time())
                        self._sync_vm_request_primary()
                    self.emit("colab", "error", "custom VM request failed [%s]: %s" % (req_id, err))
                elif line.startswith("REQ_CANCELLED"):
                    with self.lock:
                        req = self._find_vm_req(req_id)
                        if req and req.get("status") == "running":
                            req.update(status="cancelled", delay_s=None, finished_at=time.time())
                        self._sync_vm_request_primary()
                else:
                    self.emit("colab", "debug", "[vm-req %s] %s" % (req_id, line))
            proc.wait()
        finally:
            with self.lock:
                if self.vm_req_procs.get(req_id) is proc:
                    self.vm_req_procs.pop(req_id, None)
                req = self._find_vm_req(req_id)
                if req and req.get("status") == "running":
                    req.update(
                        status="cancelled" if req_id in self.vm_req_cancels else ("succeeded" if got_ok else "failed"),
                        delay_s=None, finished_at=time.time(),
                    )
                self._sync_vm_request_primary()
        if got_ok:
            self._probe_sessions()
            self._probe_balance()

    def refresh_sessions(self) -> dict:
        """Fetch live Colab assignments + balance right now (manual Refresh button)."""
        if not self.fake and not self.colab.ready():
            return {"ok": False, "code": "colab_setup", "stage": self.colab.snapshot().get("stage")}
        self.emit("colab", "info", "refreshing live Colab sessions & balance")
        sessions = self._probe_sessions()
        self._probe_balance()
        if sessions is None:
            return {"ok": False, "code": "probe_failed"}
        if any(s.get("ours") for s in sessions):
            with self.lock:
                st_stage = self.state["stage"]
            if st_stage in ("idle", "stopped", "failed"):
                threading.Thread(target=self.couple, args=("manual",), daemon=True).start()
        with self.lock:
            bal = dict(self.state.get("balance") or {})
        return {"ok": True, "code": "sessions_refreshed", "count": len(sessions),
                "sessions": sessions, "balance": bal}

    def _probe_sessions(self):
        """What the server says is billing, parsed properly, with ours marked --
        or None when `colab sessions` did not answer, which is not "none"."""
        if self.fake:
            live = bool(self.fake_vm) and not self.fake_vm_down
            sessions = ([{"name": self.session, "endpoint": "rehearsal-a100-hm-0",
                          "hardware": "A100"}] if live else [])
            raw = ("rehearsal: a fake VM serving at %s" % self.fake_vm) if live else "rehearsal: no VM"
            answered = True
        else:
            out = self._wsl_run(self.colab.script_argv("provision.py", ["sessions"]), timeout=120)
            if _needs_sign_in(out) and self.colab.ready():
                self._log("!! Colab asked for a sign-in: the saved one no longer works -- see the Colab section")
                self.colab.check()
            sessions = _parse_sessions(out)
            raw = "\n".join(out.splitlines()[-6:])
            answered = bool(sessions) or "No active sessions found" in out
        if not answered:
            # keep the last answer on the rail: a count of 0 here would be a lie
            with self.lock:
                self.state["billing"].update(raw=raw, checked_at=time.time(), ok=False)
                first = not self.sessions_failed
                self.sessions_failed = True
            if first:
                self._log("!! `colab sessions` did not answer: %s"
                          % ((raw.strip().splitlines() or ["?"])[-1][:160]))
            return None
        now = time.time()
        named_ep = None
        with self.lock:
            self.sessions_failed = False
            for s in sessions:
                named = s.get("name") == self.session
                # `[?]`: the CLI lost its record of the box, not the box
                s["ours"] = named or (s.get("name") in (None, "?") and bool(s.get("endpoint"))
                                      and s.get("endpoint") == self.known_endpoint)
                if named and s.get("endpoint"):
                    named_ep = s["endpoint"]
                sh_k = "hm" if str(s.get("shape") or "").lower().startswith("high") else "st"
                ri = self._vm_cu_rate_info(s.get("hardware") or "NONE", sh_k)
                s["cu_per_hour"] = ri["cu_per_hour"]
                s["cu_measured"] = ri["measured"]
            if any(s["ours"] for s in sessions):
                self.absent_since = None
            elif self.absent_since is None:
                self.absent_since = now
            elif now - self.absent_since >= GONE_AFTER_S:
                # missing from two listings a minute apart: gone, not a flake. Only
                # now is the endpoint forgotten -- one miss must leave a `[?]` line
                # for it recognisable as ours
                self.known_endpoint = None
            self.state["billing"] = {"count": len(sessions), "sessions": sessions, "raw": raw,
                                     "checked_at": now, "ok": True}
            self._record_observed_rate_locked()
            changed = self.last_session_count != len(sessions)
            self.last_session_count = len(sessions)
        if named_ep:
            self._learn_endpoint(named_ep)
        if changed and sessions:
            self._log("[fe] server says %d assignment(s) are billing: %s"
                      % (len(sessions), ", ".join("%s (%s)" % (s.get("name"), s.get("hardware"))
                                                  for s in sessions)))
        else:
            self.emit("colab", "debug", "sessions probe: %d active" % len(sessions))
        return sessions

    def _probe_cli(self) -> None:
        """Startup: where the Colab CLI is and whom it is signed in as (the rail's
        Colab guide), then -- once it can reach Colab -- the rest of the startup."""
        self.emit("colab", "debug", "probing Colab CLI installation and sign-in")
        snap = self.colab.probe()
        self._sync_cli(snap)
        if snap["stage"] != "connected":
            self._log("[colab] %s -- the Colab section at the top of the rail has the next step"
                      % snap["stage"])
            return
        self.emit("colab", "info", "ready: where=%s version=%s account=%s verified=%s"
                  % (snap.get("where"), snap.get("version"), snap.get("account") or "?",
                     snap.get("verified")))
        self._after_connect()

    def _after_connect(self) -> None:
        """The CLI can reach Colab (at startup, or the moment the guide finishes): read
        the balance, and look for a box that is already up."""
        self._sync_cli(self.colab.snapshot())
        self._balance_soon()
        if self.external:
            self._probe_sessions()
            return
        # A box may already be up (started by hand, or before this process): take
        # it over instead of showing "no card" beside a VM that bills.
        self.couple("startup")

    def _colab_ops(self) -> bool:
        """Can anything that asks Colab run (sessions, the VM's files, up, down)?"""
        return self.colab.ready()

    def _sync_cli(self, snap: dict) -> None:
        with self.lock:
            self.state["cli"].update(
                colab="rehearsal" if self.fake else
                ("ok" if snap["stage"] == "connected" else
                 "missing" if snap["stage"] in ("missing", "installing", "install_failed", "no_python")
                 else "unknown" if snap["stage"] == "checking" else "signed_out"),
                where=snap.get("where"), checked_at=time.time())

    # ---- the Colab guide's buttons ----------------------------------------- #

    def colab_install(self) -> dict:
        return self.colab.install()

    def colab_connect(self) -> dict:
        return self.colab.connect()

    def colab_cancel(self) -> dict:
        return self.colab.cancel()

    def colab_check(self) -> dict:
        return self.colab.check()

    def colab_disconnect(self) -> dict:
        """Sign out -- unless a card is billing: without the token nothing here could
        stop it any more, and it would bill until Colab reclaims it."""
        with self.lock:
            stage = self.state["stage"]
            billing = (stage in ("requesting", "uploading", "bootstrapping", "loading",
                                 "ready", "stopping")
                       or self.ledger.get("open") is not None or self.downing
                       or any(s.get("ours") for s in self.state["billing"].get("sessions") or []))
        if billing:
            return {"ok": False, "code": "colab_stop_first"}
        return self.colab.disconnect()
