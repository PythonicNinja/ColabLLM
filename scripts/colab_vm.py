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
import signal
import sys
import time
import uuid

TPU_ACCELERATORS = frozenset({"V5E1", "V6E1"})
SINGLE_SHAPE_ACCELERATORS = frozenset({"L4", "G4", "H100", "V5E1", "V6E1"})
STOP_REQUESTED = False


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
    return min(cap, base * (2 ** max(0, int(attempt))))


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


def cmd_request(args) -> int:
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    acc_name = (args.accelerator or "T4").upper()
    if acc_name == "CPU":
        acc_name = "NONE"
    vname = infer_variant(acc_name, args.variant)
    shape_code = "hm" if (args.shape == "hm" and acc_name not in SINGLE_SHAPE_ACCELERATORS and vname != "TPU") else "st"
    retries = max(1, min(60, int(args.retries)))
    backoff = max(1.0, min(600.0, float(args.backoff)))
    max_backoff = max(backoff, min(600.0, float(args.max_backoff)))
    mode = "fixed" if args.backoff_mode == "fixed" else "exponential"
    read_timeout = max(15.0, min(600.0, float(args.read_timeout)))

    # Our outer loop owns retries so we control custom policy, live progress, and cancel.
    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = str(int(read_timeout))

    try:
        C, state, get_status_code = _import_colab_cli()
    except Exception as exc:
        print("REQ_FAIL cannot import google-colab-cli: %r" % exc, flush=True)
        return 2

    acc = getattr(C.Accelerator, acc_name, None)
    if acc is None:
        print("REQ_FAIL unknown accelerator %s" % acc_name, flush=True)
        return 2
    variant_enum = getattr(C.Variant, vname, C.Variant.GPU)
    assign_sig = inspect.signature(state.client.assign)
    native_shape = "shape" in assign_sig.parameters and hasattr(C, "Shape")

    import requests

    for attempt in range(retries):
        if STOP_REQUESTED:
            print("REQ_CANCELLED", flush=True)
            return 130
        print("REQ_ATTEMPT " + json.dumps({
            "attempt": attempt + 1, "max_attempts": retries,
            "accelerator": acc_name, "variant": vname, "shape": shape_code,
            "read_timeout": int(read_timeout),
        }), flush=True)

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
            print("REQ_OK " + json.dumps({
                "endpoint": res.endpoint,
                "accelerator": acc_name,
                "variant": vname,
                "shape": shape_code,
                "granted_shape": granted,
            }), flush=True)
            return 0
        except C.TooManyAssignmentsError as exc:
            print("REQ_FAIL HTTP 412 too many active assignments: %s" % exc, flush=True)
            return 3
        except Exception as exc:
            status = get_status_code(exc) if isinstance(exc, C.ColabRequestError) else None
            body = (getattr(exc, "response_body", None) or "").strip()
            snippet = (" body=" + " ".join(body.split())[:160]) if body else ""
            err_msg = "%s: %s%s%s" % (
                type(exc).__name__, exc,
                (" [HTTP %s]" % status) if status else "",
                snippet,
            )
            retryable = (
                isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError))
                or status in (429, 500, 502, 503, 504)
            )
            if not retryable or attempt + 1 >= retries or STOP_REQUESTED:
                print("REQ_FAIL " + err_msg, flush=True)
                return 130 if STOP_REQUESTED else 4
            delay = compute_delay(attempt, backoff, max_backoff, mode)
            print("REQ_WAIT " + json.dumps({
                "attempt": attempt + 1, "max_attempts": retries,
                "delay_s": round(delay, 1), "error": err_msg[:220],
            }), flush=True)
            # Sleep in 0.5s slices so cancel (SIGTERM) responds immediately
            end_at = time.time() + delay
            while time.time() < end_at:
                if STOP_REQUESTED:
                    print("REQ_CANCELLED", flush=True)
                    return 130
                time.sleep(min(0.5, max(0.05, end_at - time.time())))
        finally:
            if not native_shape:
                C.Client._build_assign_url = orig

    print("REQ_FAIL exhausted retries", flush=True)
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
    req.add_argument("--accelerator", required=True)
    req.add_argument("--variant", default=None)
    req.add_argument("--shape", choices=["st", "hm"], default="st")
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
