#!/usr/bin/env python3
"""Colab VM direct operations: terminate any live assignment, or request a custom VM with a custom retry policy.

Run with the Colab CLI's own Python interpreter:
    ~/.local/share/uv/tools/google-colab-cli/bin/python scripts/colab_vm.py terminate --endpoint <ep>
    ~/.local/share/uv/tools/google-colab-cli/bin/python scripts/colab_vm.py request \
        --accelerator A100 --shape hm --retries 10 --backoff 15 --max-backoff 60 \
        --backoff-mode exponential --read-timeout 180
"""
from __future__ import annotations

import argparse
import glob
import inspect
import json
import os
import re
import signal
import sys
import time
import uuid

TPU_ACCELERATORS = frozenset({"V5E1", "V6E1"})
SINGLE_SHAPE_ACCELERATORS = frozenset({"L4", "G4", "H100", "V5E1", "V6E1"})
STOP_REQUESTED = False


def _clean_error_body(body: str, limit: int = 160) -> str:
    """Strip HTML tags/scripts from Colab error pages so logs show the real reason."""
    if not body:
        return ""
    txt = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", body, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = " ".join(txt.split())
    return txt[:limit]


def _on_term(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def _import_colab_cli():
    for cand in glob.glob(os.path.expanduser(
            "~/.local/share/uv/tools/google-colab-cli/lib/python3*/site-packages")):
        if cand not in sys.path:
            sys.path.insert(0, cand)
    from colab_cli import client as C
    from colab_cli.common import state
    from colab_cli.utils import get_status_code
    return C, state, get_status_code


def compute_delay(attempt: int, backoff: float, max_backoff: float, mode: str) -> float:
    """Delay in seconds after 0-based `attempt` fails."""
    base = max(1.0, float(backoff))
    cap = max(base, float(max_backoff))
    if mode == "fixed":
        return min(cap, base)
    exp = min(30, max(0, int(attempt)))
    return min(cap, base * (2 ** exp))


def infer_variant(accelerator: str, explicit: str | None = None) -> str:
    acc = (accelerator or "").upper()
    if explicit and explicit.upper() in ("GPU", "TPU", "DEFAULT"):
        return explicit.upper()
    if acc in ("NONE", "CPU", ""):
        return "DEFAULT"
    if acc in TPU_ACCELERATORS:
        return "TPU"
    return "GPU"


def cmd_terminate(args) -> int:
    ep = (args.endpoint or "").strip()
    if not ep:
        print("TERMINATE_ERROR missing endpoint", flush=True)
        return 2
    try:
        _, state, _ = _import_colab_cli()
        state.client.unassign(ep)
        # Clean up any local session record pointing at this endpoint
        try:
            for name, rec in list(state.store.list().items()):
                if getattr(rec, "endpoint", None) == ep:
                    state.store.remove(name)
        except Exception:
            pass
        print("TERMINATED " + ep, flush=True)
        return 0
    except Exception as exc:
        print("TERMINATE_ERROR %s: %s" % (type(exc).__name__, exc), flush=True)
        return 1


def _normalize_target(raw: dict, default_timeout: float) -> dict:
    acc_name = str(raw.get("accelerator") or "T4").strip().upper()
    if acc_name == "CPU":
        acc_name = "NONE"
    vname = infer_variant(acc_name, raw.get("variant"))
    raw_shape = str(raw.get("shape") or "st").strip().lower()
    shape_code = (
        "hm"
        if (raw_shape in ("hm", "high", "high_ram", "high-ram")
            and acc_name not in SINGLE_SHAPE_ACCELERATORS and vname != "TPU")
        else "st"
    )
    rt = max(15.0, min(600.0, float(raw.get("read_timeout_s", default_timeout))))
    return {"accelerator": acc_name, "variant": vname, "shape": shape_code, "read_timeout_s": int(rt)}


def _attempt_assign(C, state, get_status_code, native_shape: bool, target: dict):
    """Run a single assign attempt for one target. Returns (ok_dict, None) or (None, (err_msg, retryable, rc))."""
    import requests

    acc_name = target["accelerator"]
    vname = target["variant"]
    shape_code = target["shape"]
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = str(int(target["read_timeout_s"]))
    acc = getattr(C.Accelerator, acc_name, None)
    if acc is None:
        return None, ("unknown accelerator %s" % acc_name, False, 2)
    variant_enum = getattr(C.Variant, vname, C.Variant.GPU)

    orig = C.Client._build_assign_url
    if not native_shape:
        from urllib.parse import urljoin

        def _build(self, notebook_hash, variant=None, accelerator=None, shape=None):
            url = urljoin(self.colab_domain, "%s/assign" % C.TUN_ENDPOINT)
            params = {"nbh": C.uuid_to_web_safe_base64(notebook_hash)}
            if variant:
                params["variant"] = variant.value
            if accelerator:
                params["accelerator"] = accelerator.value
            if shape_code == "hm":
                params["shape"] = "hm"
            return requests.Request("GET", url, params=params).prepare().url

        C.Client._build_assign_url = _build

    try:
        kwargs = {"variant": variant_enum, "accelerator": acc}
        if native_shape:
            kwargs["shape"] = C.Shape.HIGH_RAM if shape_code == "hm" else None
        res = state.client.assign(uuid.uuid4(), **kwargs)
        granted = "?"
        try:
            for a in state.client.list_assignments():
                if a.endpoint == res.endpoint:
                    granted = str(getattr(getattr(a, "machine_shape", None), "name", "?"))
        except Exception:
            pass
        return {
            "endpoint": res.endpoint,
            "accelerator": acc_name,
            "variant": vname,
            "shape": shape_code,
            "granted_shape": granted,
        }, None
    except C.TooManyAssignmentsError as exc:
        return None, ("HTTP 412 too many active assignments: %s" % exc, False, 3)
    except Exception as exc:
        status = get_status_code(exc) if isinstance(exc, C.ColabRequestError) else None
        body = _clean_error_body(getattr(exc, "response_body", None) or "")
        snippet = (" body=" + body) if body else ""
        err_msg = "%s: %s%s%s" % (
            type(exc).__name__, exc,
            (" [HTTP %s]" % status) if status else "",
            snippet,
        )
        retryable = (
            isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError))
            or status in (429, 500, 502, 503, 504)
        )
        return None, (err_msg, retryable, 4)
    finally:
        if not native_shape:
            C.Client._build_assign_url = orig


def _sleep_interruptible(delay: float) -> bool:
    """Sleep up to `delay` seconds in 0.5s slices; returns True if STOP_REQUESTED."""
    end_at = time.time() + delay
    while time.time() < end_at:
        if STOP_REQUESTED:
            return True
        time.sleep(min(0.5, max(0.05, end_at - time.time())))
    return STOP_REQUESTED


def cmd_request(args) -> int:
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    retries = max(0, min(1000, int(args.retries)))
    backoff = max(1.0, min(600.0, float(args.backoff)))
    max_backoff = max(backoff, min(600.0, float(args.max_backoff)))
    mode = "fixed" if args.backoff_mode == "fixed" else "exponential"
    read_timeout = max(15.0, min(600.0, float(args.read_timeout)))

    if getattr(args, "targets_json", None):
        try:
            raw_targets = json.loads(args.targets_json)
            if not isinstance(raw_targets, list) or not raw_targets:
                raise ValueError("empty targets")
            targets = [_normalize_target(t, read_timeout) for t in raw_targets[:8]]
        except Exception as exc:
            print("REQ_FAIL bad --targets-json: %s" % exc, flush=True)
            return 2
    else:
        targets = [_normalize_target({
            "accelerator": args.accelerator,
            "variant": args.variant,
            "shape": args.shape,
            "read_timeout_s": read_timeout,
        }, read_timeout)]

    # Our outer loop owns retries so we control custom policy, live progress, and cancel.
    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = str(int(read_timeout))

    try:
        C, state, get_status_code = _import_colab_cli()
    except Exception as exc:
        print("REQ_FAIL cannot import google-colab-cli: %r" % exc, flush=True)
        return 2

    assign_sig = inspect.signature(state.client.assign)
    native_shape = "shape" in assign_sig.parameters and hasattr(C, "Shape")

    last_err = "exhausted retries"
    attempt = 0
    while retries == 0 or attempt < retries:
        if STOP_REQUESTED:
            print("REQ_CANCELLED", flush=True)
            return 130
        any_retryable = False
        for t_idx, target in enumerate(targets):
            if STOP_REQUESTED:
                print("REQ_CANCELLED", flush=True)
                return 130
            print("REQ_ATTEMPT " + json.dumps({
                "attempt": attempt + 1, "max_attempts": retries,
                "target_idx": t_idx, "target_total": len(targets),
                "accelerator": target["accelerator"], "variant": target["variant"],
                "shape": target["shape"], "read_timeout": int(target["read_timeout_s"]),
            }), flush=True)

            ok, err = _attempt_assign(C, state, get_status_code, native_shape, target)
            if ok is not None:
                ok["target_idx"] = t_idx
                print("REQ_OK " + json.dumps(ok), flush=True)
                return 0
            err_msg, retryable, rc = err
            last_err = err_msg
            if rc == 3:
                # HTTP 412 too many active assignments applies across the whole account
                print("REQ_FAIL " + err_msg, flush=True)
                return 3
            if retryable:
                any_retryable = True
            has_next_target = (t_idx + 1) < len(targets)
            if has_next_target:
                print("REQ_WAIT " + json.dumps({
                    "attempt": attempt + 1, "max_attempts": retries,
                    "target_idx": t_idx, "target_total": len(targets),
                    "accelerator": target["accelerator"], "shape": target["shape"],
                    "delay_s": 1.0, "error": err_msg[:220],
                }), flush=True)
                if _sleep_interruptible(1.0):
                    print("REQ_CANCELLED", flush=True)
                    return 130

        if not any_retryable or (retries > 0 and attempt + 1 >= retries) or STOP_REQUESTED:
            print("REQ_FAIL " + last_err, flush=True)
            return 130 if STOP_REQUESTED else 4

        delay = compute_delay(attempt, backoff, max_backoff, mode)
        print("REQ_WAIT " + json.dumps({
            "attempt": attempt + 1, "max_attempts": retries,
            "target_idx": len(targets) - 1, "target_total": len(targets),
            "accelerator": targets[-1]["accelerator"], "shape": targets[-1]["shape"],
            "delay_s": round(delay, 1), "error": last_err[:220],
        }), flush=True)
        if _sleep_interruptible(delay):
            print("REQ_CANCELLED", flush=True)
            return 130
        attempt += 1

    print("REQ_FAIL " + last_err, flush=True)
    return 4


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Colab VM terminate & custom request helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    term = sub.add_parser("terminate")
    term.add_argument("--endpoint", required=True)

    req = sub.add_parser("request")
    req.add_argument("--accelerator", default="T4")
    req.add_argument("--variant", default=None)
    req.add_argument("--shape", choices=["st", "hm"], default="st")
    req.add_argument("--targets-json", default=None, help="JSON list of ordered targets for priority waterfall")
    req.add_argument("--retries", type=int, default=10)
    req.add_argument("--backoff", type=float, default=15.0)
    req.add_argument("--max-backoff", type=float, default=60.0)
    req.add_argument("--backoff-mode", choices=["exponential", "fixed"], default="exponential")
    req.add_argument("--read-timeout", type=float, default=180.0)

    args = ap.parse_args(argv)
    if args.cmd == "terminate":
        return cmd_terminate(args)
    return cmd_request(args)


if __name__ == "__main__":
    sys.exit(main())
