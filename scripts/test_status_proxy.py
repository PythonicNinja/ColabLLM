"""Offline unit tests for scripts/status_proxy.py (VM /v1/status shim & instant abort)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import provision  # noqa: E402


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StatusProxyTests(unittest.TestCase):
    def test_status_proxy_in_kit(self) -> None:
        self.assertIn("status_proxy.py", provision.KIT)

    def test_status_auth_sse_passthrough_and_instant_abort(self) -> None:
        backend_disconnected = threading.Event()
        stream_started = threading.Event()

        class MockBackend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/slots":
                    body = json.dumps([{"id": 0, "is_processing": False, "n_ctx": 131072}]).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b"{}"
                payload = json.loads(raw or b"{}")
                if self.path == "/v1/chat/completions":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if payload.get("hang"):
                        stream_started.set()
                        try:
                            for i in range(200):
                                self.wfile.write(f'data: {{"i":{i}}}\n\n'.encode())
                                self.wfile.flush()
                                time.sleep(0.05)
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            backend_disconnected.set()
                        return
                    for tok in ("hello", " world"):
                        self.wfile.write(f'data: {{"tok":"{tok}"}}\n\n'.encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                self.send_response(404)
                self.end_headers()

        backend_port = _free_port()
        proxy_port = _free_port()
        backend = ThreadingHTTPServer(("127.0.0.1", backend_port), MockBackend)
        backend.daemon_threads = True
        b_thread = threading.Thread(target=backend.serve_forever, daemon=True)
        b_thread.start()

        with tempfile.TemporaryDirectory() as tmp:
            secret = "sk-colabllm-testproxykey12345"
            key_file = Path(tmp) / "api-key.txt"
            key_file.write_text(secret, encoding="utf-8")
            env = os.environ.copy()
            env.update({
                "ENGINE": "llamacpp",
                "MODEL_ID": "deepseek-v4.1-flash-coder",
                "RECIPE": "g4/deepseek-v41-flash-coder",
                "LLAMACPP_CONTEXT": "131072",
                "LLAMACPP_SLOTS": "2",
                "LLAMACPP_VISION": "1",
            })
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "status_proxy.py"),
                 "--port", str(proxy_port), "--backend-port", str(backend_port),
                 "--key-file", str(key_file)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            base = f"http://127.0.0.1:{proxy_port}"
            try:
                for _ in range(40):
                    try:
                        with urllib.request.urlopen(base + "/health", timeout=1) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(0.05)
                else:
                    self.fail("status_proxy did not become healthy")

                # 1. /v1/status requires Bearer auth
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(base + "/v1/status", timeout=3)
                self.assertEqual(ctx.exception.code, 401)

                # 2. /v1/status returns schema with machine, context, concurrency, activity
                req = urllib.request.Request(
                    base + "/v1/status", headers={"Authorization": "Bearer " + secret}
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    st = json.loads(r.read())
                self.assertEqual(st["service"], "colabllm")
                self.assertEqual(st["model"], "deepseek-v4.1-flash-coder")
                self.assertEqual(st["context"]["max_positions"], 131072)
                self.assertEqual(st["concurrency"]["serving"], 2)
                self.assertTrue(st["vision"]["available"])
                self.assertIn("machine", st)
                self.assertIsNotNone(st["machine"]["disk"])

                # 3. /slots passes through transparently
                with urllib.request.urlopen(base + "/slots", timeout=3) as r:
                    slots = json.loads(r.read())
                self.assertEqual(slots[0]["n_ctx"], 131072)

                # 4. SSE streaming pass-through increments activity.requests
                chat_req = urllib.request.Request(
                    base + "/v1/chat/completions",
                    data=json.dumps({"stream": True}).encode(),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer " + secret},
                )
                with urllib.request.urlopen(chat_req, timeout=5) as r:
                    self.assertIn("no-cache", r.headers.get("Cache-Control", ""))
                    body = r.read().decode("utf-8")
                self.assertIn("hello", body)
                self.assertIn("[DONE]", body)

                with urllib.request.urlopen(req, timeout=5) as r:
                    st2 = json.loads(r.read())
                self.assertEqual(st2["activity"]["requests"], 1)
                self.assertEqual(st2["activity"]["in_flight"], 0)

                # 5. Instant VM-side abort severs in-flight streaming connection to backend
                def hold_stream():
                    hreq = urllib.request.Request(
                        base + "/v1/chat/completions",
                        data=json.dumps({"stream": True, "hang": True}).encode(),
                        headers={"Content-Type": "application/json", "Authorization": "Bearer " + secret},
                    )
                    try:
                        with urllib.request.urlopen(hreq, timeout=10) as hr:
                            hr.read()
                    except Exception:
                        pass

                t_hold = threading.Thread(target=hold_stream, daemon=True)
                t_hold.start()
                self.assertTrue(stream_started.wait(3.0), "hanging stream did not start")

                ab_req = urllib.request.Request(
                    base + "/v1/colabllm/abort",
                    data=b'{"all": true}',
                    headers={"Content-Type": "application/json", "Authorization": "Bearer " + secret},
                )
                with urllib.request.urlopen(ab_req, timeout=3) as ar:
                    ab = json.loads(ar.read())
                self.assertTrue(ab["ok"])
                self.assertEqual(ab["count"], 1)
                self.assertTrue(backend_disconnected.wait(2.0), "backend did not see disconnect on abort")
                t_hold.join(2.0)
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                proc.stdout.close()
                proc.stderr.close()
                backend.shutdown()
                backend.server_close()

    def test_probe_engram_states(self) -> None:
        import status_proxy as sp

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            eng = tmp_p / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
            # Create a sparse 2 GiB file so stat().st_size is realistic without using disk
            with open(eng, "wb") as fh:
                fh.truncate(2 * 1024 ** 3)
            state_file = tmp_p / "engram-warm.json"
            log_file = tmp_p / "llamacpp-warm.log"

            orig_state = sp.ENGRAM_STATE_FILE
            orig_log = sp.ENGRAM_WARM_LOG
            orig_find = sp._find_dd_pid
            orig_pos = sp._read_dd_pos
            orig_env = {k: os.environ.get(k) for k in ("MODEL_DIR", "LLAMACPP_ENGRAM_FILE")}
            try:
                sp.ENGRAM_STATE_FILE = str(state_file)
                sp.ENGRAM_WARM_LOG = str(log_file)
                os.environ["MODEL_DIR"] = str(tmp_p)
                os.environ["LLAMACPP_ENGRAM_FILE"] = eng.name

                # 1. Cold (no state file, no dd, no log)
                sp._find_dd_pid = lambda path, hint_pid=None: (None, "")
                cold = sp.probe_engram(now=1000.0)
                self.assertEqual(cold["state"], "cold")
                self.assertFalse(cold["done"])
                self.assertEqual(cold["total_gib"], 2.0)

                # 2. Warming (active dd reading at 50%)
                state_file.write_text(json.dumps({
                    "state": "warming", "file": str(eng), "started_at": 990, "pid": 4242, "method": "O_DIRECT",
                }))
                sp._find_dd_pid = lambda path, hint_pid=None: (4242, "O_DIRECT")
                sp._read_dd_pos = lambda pid: 1024 ** 3
                warm_in_prog = sp.probe_engram(now=1000.0)
                self.assertEqual(warm_in_prog["state"], "warming")
                self.assertFalse(warm_in_prog["done"])
                self.assertEqual(warm_in_prog["pct"], 50.0)
                self.assertEqual(warm_in_prog["warmed_gib"], 1.0)
                self.assertGreater(warm_in_prog["rate_mbs"], 0)
                self.assertGreater(warm_in_prog["eta_s"], 0)

                # 3. Warm / Done
                sp._find_dd_pid = lambda path, hint_pid=None: (None, "")
                state_file.write_text(json.dumps({
                    "state": "warm", "file": str(eng), "elapsed_s": 120, "method": "O_DIRECT",
                }))
                done = sp.probe_engram(now=1120.0)
                self.assertEqual(done["state"], "warm")
                self.assertTrue(done["done"])
                self.assertEqual(done["pct"], 100.0)
                self.assertEqual(done["elapsed_s"], 120)

                # 4. Skipped (low RAM headroom)
                state_file.write_text(json.dumps({
                    "state": "skipped", "file": str(eng), "need_gib": 114, "avail_gib": 98, "reason": "low_ram",
                }))
                skipped = sp.probe_engram(now=1125.0)
                self.assertEqual(skipped["state"], "skipped")
                self.assertFalse(skipped["done"])
                self.assertEqual(skipped["need_gib"], 114)
                self.assertEqual(skipped["avail_gib"], 98)

                # 5. Fallback log parsing when state_file is absent
                state_file.unlink()
                log_file.write_text("[warm 15:09:11] warmed 103 GiB Engram into RAM cache in 412s\n")
                from_log = sp.probe_engram(now=1200.0)
                self.assertEqual(from_log["state"], "warm")
                self.assertTrue(from_log["done"])
                self.assertEqual(from_log["elapsed_s"], 412)
            finally:
                sp.ENGRAM_STATE_FILE = orig_state
                sp.ENGRAM_WARM_LOG = orig_log
                sp._find_dd_pid = orig_find
                sp._read_dd_pos = orig_pos
                for k, v in orig_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_vllm_timings_synthesis_and_include_usage_injection(self) -> None:
        received_payloads: list[dict] = []

        class MockVllm(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n) if n else b"{}")
                received_payloads.append(payload)
                if self.path == "/v1/chat/completions":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    chunks = [
                        {"id": "c1", "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
                        {"id": "c1", "choices": [{"index": 0, "delta": {"reasoning": "think"}, "finish_reason": None}]},
                        {"id": "c1", "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
                        {"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    ]
                    if (payload.get("stream_options") or {}).get("include_usage"):
                        chunks.append({
                            "id": "c1",
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 120,
                                "prompt_tokens_details": {"cached_tokens": 40},
                                "completion_tokens": 50,
                                "total_tokens": 170,
                            },
                        })
                    for i, ch in enumerate(chunks):
                        if i in (1, 2):
                            time.sleep(0.02)
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                self.send_response(404)
                self.end_headers()

        backend_port = _free_port()
        proxy_port = _free_port()
        backend = ThreadingHTTPServer(("127.0.0.1", backend_port), MockVllm)
        backend.daemon_threads = True
        threading.Thread(target=backend.serve_forever, daemon=True).start()

        with tempfile.TemporaryDirectory() as tmp:
            secret = "sk-colabllm-vllmtimingstest123"
            key_file = Path(tmp) / "api-key.txt"
            key_file.write_text(secret, encoding="utf-8")
            env = os.environ.copy()
            env.update({
                "ENGINE": "vllm",
                "MODEL_ID": "qwen4-35b-a3b-uncensored",
                "RECIPE": "g4/qwen4-35b-a3b-uncensored",
                "VLLM_MAX_LEN": "1048576",
                "VLLM_MAX_SEQS": "2",
                "VISION": "1",
            })
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "status_proxy.py"),
                 "--port", str(proxy_port), "--backend-port", str(backend_port),
                 "--key-file", str(key_file)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            base = f"http://127.0.0.1:{proxy_port}"
            try:
                for _ in range(40):
                    try:
                        with urllib.request.urlopen(f"{base}/health", timeout=1) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(0.05)

                # WebUI sends stream=true, timings_per_token=true, no stream_options
                req = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps({
                        "model": "qwen4-35b-a3b-uncensored",
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": True,
                        "timings_per_token": True,
                    }).encode(),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {secret}"},
                )
                events = []
                with urllib.request.urlopen(req, timeout=5) as r:
                    for raw in r:
                        line = raw.decode("utf-8", "replace").strip()
                        if line.startswith("data: {"):
                            events.append(json.loads(line[6:]))

                self.assertEqual(len(received_payloads), 1)
                self.assertTrue((received_payloads[0].get("stream_options") or {}).get("include_usage"))
                timed = [e for e in events if "timings" in e]
                self.assertEqual(len(timed), 1)
                tm = timed[0]["timings"]
                self.assertEqual(tm["cache_n"], 40)
                self.assertEqual(tm["prompt_n"], 80)
                self.assertEqual(tm["predicted_n"], 50)
                self.assertGreater(tm["prompt_ms"], 0)
                self.assertGreater(tm["predicted_ms"], 0)
                self.assertGreater(tm["predicted_per_second"], 0)

                # /v1/status exposes last_timings and vision=True
                st_req = urllib.request.Request(
                    f"{base}/v1/status",
                    headers={"Authorization": f"Bearer {secret}"},
                )
                with urllib.request.urlopen(st_req, timeout=5) as r:
                    st = json.loads(r.read().decode())
                self.assertTrue(st["vision"]["available"])
                self.assertEqual(st["last_timings"]["predicted_n"], 50)
                self.assertGreater(st["last_timings"]["predicted_per_second"], 0)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                backend.shutdown()
                backend.server_close()


if __name__ == "__main__":
    unittest.main()
