#!/usr/bin/env python3
"""Offline tests for verbose server logging, SSE stream, and pi/omp client config."""
from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "frontend"))
sys.path.insert(0, str(ROOT / "scripts"))

import client_config
import control
import recipe


class HardwareCatalogAndVllmTests(unittest.TestCase):
    def test_registry_validates_all_gpus_intelligence_and_vllm_env(self):
        reg = recipe.load(str(ROOT / "recipes.json"))
        self.assertEqual(recipe.validate(reg), [])
        gpu_ids = [g["id"] for g in reg["gpus"]]
        for gid in ("t4", "l4", "a100-40g", "a100-80g-hm", "g4", "h100", "tpu-v5e-1", "tpu-v6e-1"):
            self.assertIn(gid, gpu_ids)
        flat = {r["id"]: r for r in recipe.flat(reg)}
        # Artificial Analysis v5.0 intelligence scores propagate from models
        self.assertEqual(flat["a100-80g/qwen38-fn"]["facts"]["intelligence"]["v"], 28)
        self.assertEqual(flat["g4/nemotron35-super-nvfp4"]["facts"]["intelligence"]["v"], 14)
        self.assertEqual(flat["g4/nemotron35-lightning-nvfp4"]["facts"]["intelligence"]["v"], 24)
        self.assertEqual(flat["l4/qwen38-27b"]["facts"]["intelligence"]["v"], 20)

        # vLLM recipe emits expected env vars without leaking secrets
        env = recipe.launch_env(reg, "g4/nemotron35-lightning-nvfp4")
        self.assertEqual(env["ENGINE"], "vllm")
        self.assertEqual(env["VARIANT"], "GPU")
        self.assertEqual(env["ACCELERATOR"], "G4")
        self.assertEqual(env["VLLM_MAX_LEN"], "262144")
        self.assertEqual(env["VLLM_KV_DTYPE"], "fp8")
        self.assertEqual(env["VLLM_TOOL_PARSER"], "qwen3_coder")
        self.assertEqual(env["VLLM_REASONING_PARSER"], "nemotron_v3")
        self.assertEqual(env["VLLM_TRUST_REMOTE_CODE"], "1")

        # TPU v6e-1 & v5e-1 recipes emit Variant=TPU and vllm-tpu env vars
        self.assertEqual(flat["tpu-v6e-1/gemma4-26b-a4b-fp8"]["variant"], "TPU")
        tpu_env = recipe.launch_env(reg, "tpu-v6e-1/gemma4-26b-a4b-fp8")
        self.assertEqual(tpu_env["VARIANT"], "TPU")
        self.assertEqual(tpu_env["ACCELERATOR"], "V6E1")
        self.assertEqual(tpu_env["SHAPE"], "st")
        self.assertEqual(tpu_env["ENGINE"], "vllm")
        self.assertEqual(tpu_env["VLLM_PKG"], "vllm-tpu")
        self.assertEqual(tpu_env["VLLM_DEVICE"], "tpu")
        self.assertEqual(tpu_env["VLLM_TP_SIZE"], "1")

        tpu5_env = recipe.launch_env(reg, "tpu-v5e-1/gemma4-e2b")
        self.assertEqual(tpu5_env["VARIANT"], "TPU")
        self.assertEqual(tpu5_env["ACCELERATOR"], "V5E1")
        self.assertEqual(tpu5_env["VLLM_DTYPE"], "bfloat16")

        # restore.py infers TPU variant for V5E1/V6E1 and GPU otherwise
        import restore
        self.assertEqual(restore._infer_variant("V6E1"), "TPU")
        self.assertEqual(restore._infer_variant("V5E1"), "TPU")
        self.assertEqual(restore._infer_variant("A100"), "GPU")
        self.assertEqual(restore._infer_variant("G4", "GPU"), "GPU")

        # _parse_sessions recognizes TPU & browser-started T4 High-RAM sessions with fitting recipes
        parsed = control._parse_sessions(
            "[colabllm] m-tpu-123 | Hardware: V6E1 | Shape: Standard | Variant: TPU\n"
            "[?] gpu-t4-hm-ass1c0-qvox6oogm20w | Hardware: T4 | Shape: High-RAM | Variant: GPU\n"
        )
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["hardware"], "V6E1")
        self.assertEqual(parsed[0]["vram_gb"], 32)
        self.assertIn("tpu-v6e-1/gemma4-26b-a4b-fp8", parsed[0]["fitting_recipes"])
        self.assertEqual(parsed[1]["hardware"], "T4")
        self.assertEqual(parsed[1]["shape"], "High-RAM")
        self.assertEqual(parsed[1]["variant"], "GPU")
        self.assertEqual(parsed[1]["vram_gb"], 16)
        self.assertIn("t4/qwen3-14b-awq", parsed[1]["fitting_recipes"])
        self.assertIn("t4/qwen35-9b-awq", parsed[1]["fitting_recipes"])
        self.assertIn("t4/qwen3-8b-awq", parsed[1]["fitting_recipes"])
        self.assertNotIn("a100-80g/qwen38-fn", parsed[1]["fitting_recipes"])
        parsed_legacy = control._parse_sessions("V5E1  running\n")
        self.assertEqual(parsed_legacy[0]["hardware"], "V5E1")

        # G4 (SM 12.0) excludes H100 nvfp4-KV recipes and lists verified native recipes first
        g4_parsed = control._parse_sessions(
            "[colabllm] gpu-g4-s-test | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        )
        g4_fit = g4_parsed[0]["fitting_recipes"]
        self.assertIn("g4/qwen4-35b-a3b-uncensored", g4_fit)
        self.assertNotIn("h100/qwen4-35b-a3b-uncensored", g4_fit)
        self.assertNotIn("h100/qwen4-35b-a3b-fp8", g4_fit)
        # Verified G4 recipes appear ahead of unverified G4 recipes
        self.assertLess(g4_fit.index("g4/qwen4-35b-a3b-uncensored"), g4_fit.index("g4/qwen4-35b-a3b-fp8"))

        # shell.html renders hardware-prefixed grouped <optgroup> recipe selectors
        shell_src = (ROOT / "frontend" / "shell.html").read_text(encoding="utf-8")
        self.assertIn("function recipeOptionsHTML(", shell_src)
        self.assertIn("function recipeHwTag(", shell_src)
        self.assertIn("function isRecipeCompatibleWithVm(", shell_src)
        self.assertIn("<optgroup label=", shell_src)

        # select() with an explicit live endpoint marks reuses_vm=True and propagates --endpoint
        with tempfile.TemporaryDirectory() as td:
            c = control.Control(
                str(ROOT), fake=True, state_dir=td, persist_ledger=False,
                verbose=False, echo_logs=False,
            )
            c.state["billing"]["sessions"] = [parsed[1]]
            res = c.select("t4/qwen3-8b-awq", confirm=False, endpoint="gpu-t4-hm-ass1c0-qvox6oogm20w")
            self.assertTrue(res["ok"])
            self.assertEqual(res["code"], "confirm_required")
            self.assertTrue(res["warning"]["reuses_vm"])
            self.assertEqual(res["warning"]["existing_endpoint"], "gpu-t4-hm-ass1c0-qvox6oogm20w")
            argv = c._up_argv(flat["t4/qwen3-8b-awq"], endpoint="gpu-t4-hm-ass1c0-qvox6oogm20w", flush=True)
            joined = " ".join(argv)
            self.assertIn("--endpoint", joined)
            self.assertIn("gpu-t4-hm-ass1c0-qvox6oogm20w", joined)
            self.assertIn("--flush", joined)

            # Hot-swap while stage == 'ready' is allowed with an explicit endpoint, blocked without one
            c.state["stage"] = "ready"
            c.state["live_model"] = "qwen3.8-flash-next-exl3"
            c.known_endpoint = "gpu-g4-s-use5c0-1v9pxrtpfvn75"
            c.state["machine"] = {"disk": {"free_gib": 129.2, "total_gib": 235.7}}
            blocked = c.select("g4/nemotron35-lightning-nvfp4", confirm=False)
            self.assertFalse(blocked["ok"])
            self.assertEqual(blocked["code"], "stop_first")
            swap_ok = c.select("g4/nemotron35-lightning-nvfp4", confirm=False, endpoint=c.known_endpoint)
            self.assertTrue(swap_ok["ok"])
            self.assertTrue(swap_ok["warning"]["hotswap"])
            self.assertEqual(swap_ok["warning"]["disk_status"], "ok")
            self.assertFalse(swap_ok["warning"]["flush"])
            # When free disk is below recipe need, disk_status reports flush_needed and defaults flush=True
            c.state["machine"] = {"disk": {"free_gib": 25.0, "total_gib": 235.7}}
            swap_flush = c.select("g4/qwen38-fn", confirm=False, endpoint=c.known_endpoint)
            self.assertTrue(swap_flush["ok"])
            self.assertEqual(swap_flush["warning"]["disk_status"], "flush_needed")
            self.assertTrue(swap_flush["warning"]["flush"])
            c.state["stage"] = "idle"
            c.state["confirm"] = None

            ref = c.refresh_sessions()
            self.assertTrue(ref["ok"])
            self.assertEqual(ref["code"], "sessions_refreshed")

            # Custom VM request enforces confirm gate, runs in fake mode, and terminate removes it
            import colab_vm
            self.assertEqual(colab_vm.compute_delay(0, 15, 60, "exponential"), 15.0)
            self.assertEqual(colab_vm.compute_delay(2, 15, 60, "exponential"), 60.0)
            self.assertEqual(colab_vm.compute_delay(3, 15, 60, "fixed"), 15.0)
            self.assertEqual(colab_vm.infer_variant("V6E1"), "TPU")
            self.assertEqual(colab_vm.infer_variant("CPU"), "DEFAULT")
            self.assertEqual(
                colab_vm._clean_error_body("<!DOCTYPE html><html><title>Error 503</title><p>Service Unavailable</p></html>"),
                "Error 503 Service Unavailable",
            )

            req_preview = c.request_vm({
                "accelerator": "A100", "shape": "hm", "retries": 12,
                "backoff_s": 10, "max_backoff_s": 45, "backoff_mode": "exponential",
                "read_timeout_s": 180,
            }, confirm=False)
            self.assertTrue(req_preview["ok"])
            self.assertEqual(req_preview["code"], "confirm_required")
            self.assertEqual(req_preview["warning"]["retries"], 12)
            self.assertIsNone(c.state.get("vm_request"))

            req_go = c.request_vm({
                "accelerator": "T4", "shape": "hm", "retries": 3,
                "backoff_s": 5, "max_backoff_s": 15, "backoff_mode": "fixed",
                "read_timeout_s": 120,
            }, confirm=True)
            self.assertTrue(req_go["ok"])
            self.assertEqual(req_go["code"], "vm_request_started")
            deadline = time.time() + 3.0
            while time.time() < deadline and c.state["vm_request"]["status"] == "running":
                time.sleep(0.05)
            self.assertEqual(c.state["vm_request"]["status"], "succeeded")
            ep = c.state["vm_request"]["endpoint"]
            self.assertTrue(ep)
            term = c.terminate_session(ep)
            self.assertTrue(term["ok"])
            self.assertEqual(term["code"], "vm_terminated")

            # Multi-strategy Parallel Race: first winner auto-cancels sibling, double-win guard blocks duplicates
            race_prev = c.request_vm({
                "mode": "race",
                "targets": [
                    {"accelerator": "G4", "shape": "hm"},  # G4 single-shape -> normalized to st
                    {"accelerator": "A100", "shape": "hm"},
                ],
                "retries": 5, "backoff_s": 10, "max_backoff_s": 60,
            }, confirm=False)
            self.assertTrue(race_prev["ok"])
            self.assertEqual(race_prev["warning"]["mode"], "race")
            self.assertTrue(race_prev["warning"]["auto_cancel_others"])
            self.assertEqual(len(race_prev["warning"]["targets"]), 2)
            self.assertEqual(race_prev["warning"]["targets"][0]["shape"], "st")

            race_go = c.request_vm({
                "mode": "race",
                "targets": [
                    {"accelerator": "G4", "shape": "st"},
                    {"accelerator": "A100", "shape": "hm"},
                ],
                "retries": 5,
            }, confirm=True)
            self.assertTrue(race_go["ok"])
            self.assertEqual(len(race_go["requests"]), 2)
            gid = race_go["group_id"]
            deadline = time.time() + 3.0
            while time.time() < deadline and any(
                r["status"] == "running" for r in c.state["vm_requests"] if r.get("group_id") == gid
            ):
                time.sleep(0.05)
            grp_reqs = [r for r in c.state["vm_requests"] if r.get("group_id") == gid]
            self.assertEqual(sum(1 for r in grp_reqs if r["status"] == "succeeded"), 1)
            self.assertEqual(sum(1 for r in grp_reqs if r["status"] == "cancelled"), 1)
            # Duplicate win claim in the same race group must be rejected (keep=False)
            keep_dup, _ = c._claim_group_win("req-late-dup", gid, "G4", "ep-dup")
            self.assertFalse(keep_dup)

            # Priority Waterfall: spawns 1 ordered runner with all targets
            wf_go = c.request_vm({
                "mode": "waterfall",
                "targets": [
                    {"accelerator": "G4", "shape": "st"},
                    {"accelerator": "A100", "shape": "hm"},
                    {"accelerator": "L4", "shape": "st"},
                ],
                "retries": 4,
            }, confirm=True)
            self.assertTrue(wf_go["ok"])
            self.assertEqual(wf_go["mode"], "waterfall")
            self.assertEqual(len(wf_go["requests"]), 1)
            self.assertEqual(len(wf_go["requests"][0]["targets"]), 3)
            wf_id = wf_go["requests"][0]["id"]
            deadline = time.time() + 3.0
            while time.time() < deadline and next(r for r in c.state["vm_requests"] if r["id"] == wf_id)["status"] == "running":
                time.sleep(0.05)
            self.assertEqual(next(r for r in c.state["vm_requests"] if r["id"] == wf_id)["status"], "succeeded")

            # Independent mode + individual cancel by req_id leaves sibling untouched
            ind_go = c.request_vm({
                "mode": "independent",
                "targets": [
                    {"accelerator": "L4", "shape": "st"},
                    {"accelerator": "T4", "shape": "hm"},
                ],
                "retries": 3,
            }, confirm=True)
            self.assertTrue(ind_go["ok"])
            self.assertEqual(len(ind_go["requests"]), 2)
            r0_id = ind_go["requests"][0]["id"]
            c_one = c.cancel_vm_request(req_id=r0_id)
            self.assertTrue(c_one["ok"])
            self.assertEqual(c_one["cancelled"], [r0_id])
            c.cancel_vm_request()  # cancel remaining

            # Max attempts range 0–1000 (0 = unlimited, >1000 clamped to 1000, <0 clamped to 0)
            w_zero = c.request_vm({"accelerator": "G4", "retries": 0}, confirm=False)
            self.assertEqual(w_zero["warning"]["retries"], 0)
            w_max = c.request_vm({"accelerator": "G4", "retries": 1000}, confirm=False)
            self.assertEqual(w_max["warning"]["retries"], 1000)
            w_hi = c.request_vm({"accelerator": "G4", "retries": 5000}, confirm=False)
            self.assertEqual(w_hi["warning"]["retries"], 1000)
            w_lo = c.request_vm({"accelerator": "G4", "retries": -5}, confirm=False)
            self.assertEqual(w_lo["warning"]["retries"], 0)
            self.assertEqual(colab_vm.compute_delay(1500, 15.0, 60.0, "exponential"), 60.0)

            # Unified VM CU/h table: verified rates + distinct CPU standard vs high-RAM + live auto-learning
            rates = c.state["vm_cu_rates"]
            self.assertEqual(rates["A100:st"]["cu_per_hour"], 8.16)
            self.assertTrue(rates["A100:st"]["measured"])
            self.assertEqual(rates["A100:hm"]["cu_per_hour"], 10.99)
            self.assertTrue(rates["A100:hm"]["measured"])
            self.assertEqual(c.ack_alert()["ok"], True)
            vm_boot = c.fetch_vm_log("bootstrap", tail=50)
            self.assertTrue(vm_boot["ok"])
            self.assertEqual(vm_boot["path"], "/content/bootstrap.log")
            self.assertTrue(any("BOOTSTRAP_OK" in ln for ln in vm_boot["lines"]))
            self.assertFalse(c.fetch_vm_log("../etc/passwd")["ok"])
            self.assertNotIn("sk-colabllm-abc1234567890", c._scrub("token sk-colabllm-abc1234567890 ok"))
            self.assertEqual(rates["G4:st"]["cu_per_hour"], 11.20)
            self.assertTrue(rates["G4:st"]["measured"])
            self.assertLess(rates["NONE:st"]["cu_per_hour"], rates["NONE:hm"]["cu_per_hour"])
            self.assertEqual(rates["NONE:st"]["cu_per_hour"], 0.08)
            self.assertEqual(rates["NONE:hm"]["cu_per_hour"], 0.14)
            # Live single-assignment observation overrides estimate
            c.fake = False
            c.state["balance"] = {"cu": 500.0, "rate": 2.45, "assignments": 1, "checked_at": 1.0}
            c.state["billing"] = {"ok": True, "count": 1, "sessions": [{"hardware": "L4", "shape": "Standard", "endpoint": "gpu-l4-s-test"}]}
            with c.lock:
                c._record_observed_rate_locked()
            self.assertEqual(c.state["vm_cu_rates"]["L4:st"]["cu_per_hour"], 2.45)
            self.assertEqual(c.state["vm_cu_rates"]["L4:st"]["source"], "live")
            l4_gpu = next(g for g in c.state["gpus"] if g["id"] == "l4")
            l4_rec = next(r for r in c.state["recipes"] if r["gpu"] == "l4")
            self.assertEqual(l4_gpu["cu_per_hour"], 2.45)
            self.assertEqual(l4_rec["cu_per_hour"], 2.45)
            c.fake = True

        # Unassigned assign failure (billed=False) records 0 CU in ledger
        with tempfile.TemporaryDirectory() as td:
            c = control.Control(
                str(ROOT), fake=True, state_dir=td, persist_ledger=False,
                verbose=False, echo_logs=False,
            )
            c._open_session(flat["a100-80g/qwen38-fn"])
            c.ledger["open"]["start"] -= 200.0
            cu = c._close_session("failed", billed=False)
            self.assertEqual(cu, 0.0)
            self.assertEqual(c.ledger["closed_cu"], 0.0)

        # vllm.sh, bootstrap.sh, serve.sh parse cleanly, never pass --api-key on CLI,
        # and ensure FlashInfer precompiled kernels + ninja on PATH for GPU recipes.
        vllm_sh = (ROOT / "scripts" / "vllm.sh").read_text(encoding="utf-8")
        self.assertIn('VLLM_API_KEY="$KEY"', vllm_sh)
        self.assertNotIn("--api-key", vllm_sh)
        self.assertIn("download-kernels", vllm_sh)
        self.assertIn("ninja", vllm_sh)
        self.assertIn('VIRTUAL_ENV="$VLLM_VENV" PATH="$run_path"', vllm_sh)
        for sh_name in ("vllm.sh", "bootstrap.sh", "serve.sh"):
            chk = subprocess.run(["bash", "-n", str(ROOT / "scripts" / sh_name)], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, f"{sh_name}: {chk.stderr}")

        # provision._excerpt_log surfaces buried EngineCore root causes and redacts keys
        import provision
        fake_log = "\n".join(
            [f"info line {i}" for i in range(10)]
            + [
                "EngineCore failed to start.",
                "Traceback (most recent call last):",
                *[f"  File 'x.py', line {i}, in fn" for i in range(60)],
                "FileNotFoundError: [Errno 2] No such file or directory: 'ninja'",
                "leaked key sk-colabllm-deadbeef1234567890",
            ]
            + [f"outer trace {i}" for i in range(120)]
        )
        excerpt = provision._excerpt_log(fake_log, tail_n=30)
        self.assertIn("FileNotFoundError", excerpt)
        self.assertIn("outer trace 119", excerpt)
        self.assertNotIn("sk-colabllm-deadbeef1234567890", excerpt)


class ClientConfigTests(unittest.TestCase):
    SAMPLE_YAML = (
        "providers: \n"
        "  ai-keys: \n"
        "    baseUrl: https://example.invalid/gw/v1\n"
        "    api: openai-completions\n"
        "    apiKey: secret-alpha\n"
        "    models: \n"
        "      - id: test/model-a\n"
        "        name: Model A\n"
        "  openrouter: \n"
        "    apiKey: secret-beta\n"
    )

    def test_pi_json_upsert_and_remove_preserves_other_providers(self):
        with tempfile.TemporaryDirectory() as td:
            pi_dir = os.path.join(td, ".pi", "agent")
            os.makedirs(pi_dir)
            path = os.path.join(pi_dir, "models.json")
            original = {
                "providers": {
                    "lmstudio": {
                        "baseUrl": "http://localhost:1234/v1",
                        "api": "openai-completions",
                        "apiKey": "keep-me",
                        "models": [{"id": "local-a", "name": "Local A"}],
                    }
                }
            }
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(original, fh)

            before = client_config.inspect_target("pi", "http://127.0.0.1:3020/v1", home=td)
            self.assertTrue(before["detected"])
            self.assertFalse(before["configured"])

            after = client_config.configure_target(
                "pi", "http://127.0.0.1:3020/v1", "sk-local-test",
                registry=control.REGISTRY, live_model="qwen3.8-27b-exl3", home=td,
            )
            self.assertTrue(after["configured"])
            self.assertTrue(after["up_to_date"])
            self.assertEqual(after["base_url"], "http://127.0.0.1:3020/v1")

            with open(path, encoding="utf-8") as fh:
                saved = json.load(fh)
            self.assertEqual(saved["providers"]["lmstudio"], original["providers"]["lmstudio"])
            cb = saved["providers"]["colabllm"]
            self.assertEqual(cb["baseUrl"], "http://127.0.0.1:3020/v1")
            self.assertEqual(cb["api"], "openai-completions")
            self.assertEqual(cb["apiKey"], "sk-local-test")
            ids = [m["id"] for m in cb["models"]]
            self.assertIn("colabllm", ids)
            self.assertIn("qwen3.8-27b-exl3", ids)

            removed = client_config.remove_target("pi", "http://127.0.0.1:3020/v1", home=td)
            self.assertTrue(removed["removed"])
            self.assertFalse(removed["configured"])
            with open(path, encoding="utf-8") as fh:
                saved_after = json.load(fh)
            self.assertEqual(saved_after["providers"]["lmstudio"], original["providers"]["lmstudio"])
            self.assertNotIn("colabllm", saved_after["providers"])

    def test_omp_yaml_surgical_upsert_update_and_remove(self):
        with tempfile.TemporaryDirectory() as td:
            omp_dir = os.path.join(td, ".omp", "agent")
            os.makedirs(omp_dir)
            path = os.path.join(omp_dir, "models.yml")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(self.SAMPLE_YAML)

            info = client_config.configure_target(
                "omp", "http://127.0.0.1:3020/v1", "sk-local-test",
                registry=control.REGISTRY, home=td,
            )
            self.assertTrue(info["configured"])
            self.assertTrue(info["up_to_date"])

            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            # Existing lines stay untouched
            self.assertTrue(text.startswith(self.SAMPLE_YAML))
            self.assertIn("  colabllm:\n", text)
            self.assertIn("    baseUrl: http://127.0.0.1:3020/v1\n", text)

            # Updating to a different port replaces only the colabllm block
            info2 = client_config.configure_target(
                "omp", "http://127.0.0.1:4040/v1", "sk-local-test",
                registry=control.REGISTRY, home=td,
            )
            self.assertTrue(info2["up_to_date"])
            with open(path, encoding="utf-8") as fh:
                text2 = fh.read()
            self.assertEqual(text2.count("  colabllm:"), 1)
            self.assertIn("    baseUrl: http://127.0.0.1:4040/v1\n", text2)
            self.assertNotIn("3020", text2)

            # Removing restores the original file exactly
            rem = client_config.remove_target("omp", "http://127.0.0.1:4040/v1", home=td)
            self.assertTrue(rem["removed"])
            self.assertFalse(rem["configured"])
            with open(path, encoding="utf-8") as fh:
                text3 = fh.read()
            self.assertEqual(text3, self.SAMPLE_YAML)

    def test_omp_yaml_creates_from_scratch(self):
        with tempfile.TemporaryDirectory() as td:
            info = client_config.configure_target(
                "omp", "http://127.0.0.1:3020/v1", "sk-local-new",
                registry=control.REGISTRY, home=td,
            )
            self.assertTrue(info["configured"])
            self.assertTrue(info["up_to_date"])
            path = os.path.join(td, ".omp", "agent", "models.yml")
            with open(path, encoding="utf-8") as fh:
                raw = fh.read()
            self.assertTrue(raw.startswith("providers:\n  colabllm:\n"))


class VerboseLoggingTests(unittest.TestCase):
    def _make_ctrl(self, td):
        return control.Control(
            str(ROOT), fake=True, state_dir=td, persist_ledger=False,
            verbose=True, echo_logs=False,
        )

    def test_emit_multiline_scrub_and_filter(self):
        with tempfile.TemporaryDirectory() as td:
            c = self._make_ctrl(td)
            c.state["endpoint"]["key"] = "sk-super-secret-gpu-key-9999"
            c.emit("proxy", "info", "line one sk-super-secret-gpu-key-9999\nline two")
            c.emit("link", "debug", "health 200 12ms")
            c.emit("ctrl", "error", "boom")

            all_logs = c.logs(since=0, limit=50)
            msgs = [e["msg"] for e in all_logs["lines"]]
            self.assertTrue(any("line one [REDACTED]" in m for m in msgs))
            self.assertFalse(any("sk-super-secret-gpu-key-9999" in m for m in msgs))
            self.assertTrue(any("line two" == m for m in msgs))

            only_proxy = c.logs(cat="proxy")
            self.assertTrue(all(e["cat"] == "proxy" for e in only_proxy["lines"]))
            only_err = c.logs(level="error")
            self.assertTrue(all(e["level"] == "error" for e in only_err["lines"]))

            # Disabling verbose suppresses debug lines
            c.set_verbose(False)
            seq_before = c.log_seq
            c.emit("link", "debug", "should be dropped")
            self.assertEqual(c.log_seq, seq_before)
            c.emit("link", "info", "should appear")
            self.assertEqual(c.log_seq, seq_before + 1)

    def test_wait_logs_wakes_immediately(self):
        with tempfile.TemporaryDirectory() as td:
            c = self._make_ctrl(td)
            # Let startup probe settle before capturing cursor
            time.sleep(0.15)
            since = c.log_seq
            got = []

            def waiter():
                cur = since
                deadline = time.time() + 2.0
                while time.time() < deadline:
                    batch = c.wait_logs(cur, timeout=1.0)
                    if not batch:
                        break
                    got.extend(batch)
                    cur = batch[-1]["seq"]
                    if any(e["msg"] == "hello live stream" for e in batch):
                        break

            th = threading.Thread(target=waiter, daemon=True)
            th.start()
            time.sleep(0.05)
            c.emit("ctrl", "info", "hello live stream")
            th.join(2.0)
            self.assertFalse(th.is_alive())
            self.assertTrue(any(e["msg"] == "hello live stream" for e in got))


class ServerRoutesSmokeTests(unittest.TestCase):
    def test_mock_server_logs_sse_clients_and_shell_js_syntax(self):
        # Verify shell.html inline JS parses cleanly if node is available
        shell_html = (ROOT / "frontend" / "shell.html").read_text(encoding="utf-8")
        m = re.search(r"<script>\n(.*?)\n</script>", shell_html, re.S)
        self.assertIsNotNone(m)
        if os.path.exists("/opt/homebrew/bin/node") or any(
            os.path.exists(os.path.join(p, "node"))
            for p in os.environ.get("PATH", "").split(os.pathsep)
        ):
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
                tmp.write(m.group(1))
                js_path = tmp.name
            try:
                chk = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
                self.assertEqual(chk.returncode, 0, chk.stderr)
            finally:
                os.remove(js_path)

        # Pick an ephemeral localhost port
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "frontend" / "colabllm.py"),
             "--mock", "--no-browser", "--no-shortcut", "--port", str(port)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        base = "http://127.0.0.1:%d" % port
        try:
            # Wait until server responds
            for _ in range(50):
                try:
                    with urllib.request.urlopen(base + "/healthz", timeout=1) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.1)
            else:
                self.fail("mock server did not start")

            with urllib.request.urlopen(base + "/control/logs", timeout=5) as r:
                logs_resp = json.loads(r.read())
            self.assertTrue(logs_resp["verbose"])
            self.assertGreaterEqual(len(logs_resp["lines"]), 1)

            with urllib.request.urlopen(base + "/control/clients", timeout=5) as r:
                cl = json.loads(r.read())
            self.assertIn("pi", cl["targets"])
            self.assertIn("omp", cl["targets"])
            self.assertEqual(cl["base_url"], base + "/v1")
            self.assertIn("providers:", cl["snippets"]["omp"])

            # Verify SSE stream emits init packet and live updates
            req = urllib.request.Request(base + "/control/logs/stream?tail=20")
            with urllib.request.urlopen(req, timeout=5) as resp:
                first_line = resp.readline().decode("utf-8").strip()
                self.assertTrue(first_line.startswith("data: "))
                init_ev = json.loads(first_line[6:])
                self.assertTrue(init_ev["init"])

                # Trigger a live log line via POST /control/logs/config
                post_req = urllib.request.Request(
                    base + "/control/logs/config",
                    data=json.dumps({"verbose": True}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(post_req, timeout=5) as pr:
                    self.assertEqual(pr.status, 200)

                seen_live = False
                for _ in range(10):
                    raw_ln = resp.readline().decode("utf-8").strip()
                    if raw_ln.startswith("data: "):
                        ev = json.loads(raw_ln[6:])
                        if "verbose logging enabled" in ev.get("msg", ""):
                            seen_live = True
                            break
                self.assertTrue(seen_live)

            # Quit cleanly
            quit_req = urllib.request.Request(
                base + "/control/quit", data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(quit_req, timeout=5) as qr:
                self.assertEqual(qr.status, 200)
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
            proc.stdout.close()
            proc.stderr.close()

    def test_i18n_languages_dropdown_and_key_parity(self):
        import colabllm
        expected = ("en", "pl", "fr", "no", "es", "de", "zh", "ja")
        self.assertEqual(colabllm.LANGS, expected)
        for lc in expected:
            self.assertIn(lc, colabllm.NO_LIVE_SESSION)
            self.assertTrue(colabllm.NO_LIVE_SESSION[lc].strip())

        shell_html = (ROOT / "frontend" / "shell.html").read_text(encoding="utf-8")
        for lc in expected:
            self.assertIn(f'data-lang="{lc}"', shell_html)
        self.assertIn('id="stage-hero"', shell_html)
        self.assertIn('id="lang-trigger"', shell_html)
        self.assertIn('id="lang-menu"', shell_html)
        self.assertIn('id="theme-trigger"', shell_html)
        self.assertIn('id="theme-menu"', shell_html)
        for tid in (
            "system", "dark", "light", "dark-terminal", "forest", "tokyo-night", "catppuccin", "nord",
            "dracula", "gruvbox-dark", "rose-pine", "catppuccin-latte", "solarized-light", "github-light",
        ):
            self.assertIn(f'data-theme-id="{tid}"', shell_html)

        # Verify every language in I18N has 100% key and {placeholder} parity with I18N.en
        m = re.search(r"const I18N = (\{.*?\n\});", shell_html, re.S)
        self.assertIsNotNone(m)
        node_bin = "/opt/homebrew/bin/node" if os.path.exists("/opt/homebrew/bin/node") else "node"
        check_js = (
            "const fs = require('fs');\n"
            "const src = fs.readFileSync(process.argv[1], 'utf8');\n"
            "const I18N = (new Function('return (' + src + ');'))();\n"
            "const enKeys = Object.keys(I18N.en).sort();\n"
            "const langs = ['en','pl','fr','no','es','de','zh','ja'];\n"
            "const ph = (s) => (s.match(/\\{\\w+\\}/g) || []).sort().join(',');\n"
            "for (const l of langs) {\n"
            "  if (!I18N[l]) throw new Error('missing lang: ' + l);\n"
            "  const ks = Object.keys(I18N[l]).sort();\n"
            "  const miss = enKeys.filter((k) => !(k in I18N[l]));\n"
            "  const extra = ks.filter((k) => !(k in I18N.en));\n"
            "  if (miss.length || extra.length) throw new Error(l + ' miss=' + miss + ' extra=' + extra);\n"
            "  for (const k of enKeys) {\n"
            "    if (ph(I18N[l][k]) !== ph(I18N.en[k])) {\n"
            "      throw new Error(l + '.' + k + ' placeholder mismatch: ' + ph(I18N[l][k]) + ' vs ' + ph(I18N.en[k]));\n"
            "    }\n"
            "  }\n"
            "}\n"
            "console.log('OK:' + enKeys.length);\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
            tmp.write(m.group(1))
            i18n_path = tmp.name
        try:
            chk = subprocess.run([node_bin, "-e", check_js, i18n_path], capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stderr or chk.stdout)
        finally:
            os.remove(i18n_path)

    def test_proxy_strips_browser_origin_headers(self):
        import http.server
        seen = {}

        class Stub(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                seen["headers"] = {k.lower(): v for k, v in self.headers.items()}
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        stub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        stub_port = stub.server_address[1]
        t = threading.Thread(target=stub.serve_forever, daemon=True)
        t.start()

        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "frontend" / "colabllm.py"),
             "--mock", "--backend", f"http://127.0.0.1:{stub_port}",
             "--no-browser", "--no-shortcut", "--port", str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            base = f"http://127.0.0.1:{port}"
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"{base}/control/status", timeout=1) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.1)
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=b'{"model":"test","messages":[{"role":"user","content":"hi"}]}',
                headers={
                    "Content-Type": "application/json",
                    "Origin": base,
                    "Referer": f"{base}/",
                    "Sec-Fetch-Site": "same-origin",
                    "Sec-Fetch-Mode": "cors",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                self.assertEqual(r.status, 200)
            hdrs = seen.get("headers") or {}
            self.assertNotIn("origin", hdrs)
            self.assertNotIn("referer", hdrs)
            self.assertFalse(any(k.startswith("sec-fetch-") for k in hdrs))

            # /v1/streams/lookup answers 200 [] locally without proxying to backend
            lreq = urllib.request.Request(
                f"{base}/v1/streams/lookup",
                data=b'{"conversation_ids":["conv-1"]}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(lreq, timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(json.loads(r.read().decode("utf-8")), [])

            # /v1/stream answers 404 locally (never 503 retry loop)
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/v1/stream?conv_id=conv-1&from=0", timeout=5)
            self.assertEqual(ctx.exception.code, 404)
        finally:
            proc.terminate()
            proc.wait(timeout=3)
            stub.shutdown()
            stub.server_close()


class VmRequestDismissTests(unittest.TestCase):
    def test_dismiss_vm_request_removes_finished_and_keeps_running(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = control.Control(str(ROOT), fake=True, state_dir=tmp, persist_ledger=False)
            c.state["vm_requests"] = [
                {"id": "req-1", "status": "running", "accelerator": "A100"},
                {"id": "req-2", "status": "cancelled", "accelerator": "G4", "finished_at": 100.0},
                {"id": "req-3", "status": "succeeded", "accelerator": "A100", "finished_at": 101.0},
            ]
            c._sync_vm_request_primary()

            # Dismissing a running request is a no-op
            res_run = c.dismiss_vm_request("req-1")
            self.assertEqual(res_run["dismissed"], [])
            self.assertEqual([r["id"] for r in c.state["vm_requests"]], ["req-1", "req-2", "req-3"])

            # Dismissing a finished request removes only that entry
            res_one = c.dismiss_vm_request("req-2")
            self.assertEqual(res_one["dismissed"], ["req-2"])
            self.assertEqual([r["id"] for r in c.state["vm_requests"]], ["req-1", "req-3"])

            # Dismissing all removes remaining finished entries but keeps running
            res_all = c.dismiss_vm_request("all")
            self.assertEqual(res_all["dismissed"], ["req-3"])
            self.assertEqual([r["id"] for r in c.state["vm_requests"]], ["req-1"])
            self.assertEqual(c.state["vm_request"]["id"], "req-1")

            # Once no running requests remain, dismissing clears vm_request primary too
            c.state["vm_requests"][0]["status"] = "failed"
            c.dismiss_vm_request("req-1")
            self.assertEqual(c.state["vm_requests"], [])
            self.assertIsNone(c.state["vm_request"])


class ResumeApplyOnRestartTests(unittest.TestCase):
    def _make_offline_control(self, tmp: str):
        orig_probe = control.Control._probe_cli
        control.Control._probe_cli = lambda self: None
        try:
            c = control.Control(str(ROOT), fake=False, state_dir=tmp, persist_ledger=True)
        finally:
            control.Control._probe_cli = orig_probe
        c.colab.settled = lambda timeout=15: {"stage": "connected"}
        c.colab.ready = lambda: True
        c._keep_alive = lambda *a, **kw: None
        c._balance_soon = lambda: None
        return c

    def test_startup_couple_resumes_bootstrapping_and_reaches_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Seed ledger as if the previous server process was restarted mid-apply
            led_path = Path(tmp) / "ledger.json"
            led_path.write_text(json.dumps({
                "closed_cu": 0.0,
                "entries": [],
                "open": {
                    "start": time.time() - 300,
                    "seen": time.time() - 5,
                    "recipe": "a100-40g/qwen38-fn-strata",
                    "cu_per_hour": 8.16,
                    "endpoint": "gpu-a100-s-test123456",
                },
            }), encoding="utf-8")

            old_poll = control.RESUME_POLL_S
            control.RESUME_POLL_S = 0.05
            try:
                c = self._make_offline_control(tmp)
                c._probe_sessions = lambda: [{
                    "name": "colabllm",
                    "endpoint": "gpu-a100-s-test123456",
                    "hardware": "A100",
                    "shape": "Standard",
                    "ours": True,
                }]
                vm_files = {
                    "/content/endpoint.json": None,
                    "/content/STATUS": "stage=runtime",
                    "/content/colabllm_env.sh": "export RECIPE=a100-40g/qwen38-fn-strata\n",
                }
                c._download = lambda remote, timeout=100.0: vm_files.get(remote)

                res = c.couple("startup")
                self.assertTrue(res["ok"])
                self.assertEqual(res["code"], "resumed")
                self.assertEqual(res["stage"], "bootstrapping")
                self.assertEqual(res["recipe"], "a100-40g/qwen38-fn-strata")
                self.assertEqual(c.state["stage"], "bootstrapping")
                self.assertEqual(c.state["selected"], "a100-40g/qwen38-fn-strata")

                # Advance VM stage to loading
                vm_files["/content/STATUS"] = "stage=loading"
                for _ in range(40):
                    if c.state["stage"] == "loading":
                        break
                    time.sleep(0.05)
                self.assertEqual(c.state["stage"], "loading")

                # Advance VM stage to ready with a healthy stub endpoint
                old_http = control._http_json
                def fake_http(url, key=None, timeout=10.0):
                    if url.endswith("/health"):
                        return 200, {"status": "ok"}, 5.0
                    if url.endswith("/v1/models"):
                        return 200, {"data": [{"id": "qwen3.8-flash-next-iq3_s"}]}, 5.0
                    if url.endswith("/v1/status"):
                        return 200, {"recipe": "a100-40g/qwen38-fn-strata"}, 5.0
                    return 404, None, 5.0
                control._http_json = fake_http
                try:
                    vm_files["/content/endpoint.json"] = json.dumps({
                        "url": "https://resume-test.trycloudflare.com",
                        "key": "sk-colabllm-testkey123456",
                        "recipe": "a100-40g/qwen38-fn-strata",
                    })
                    vm_files["/content/STATUS"] = "stage=ready url=https://resume-test.trycloudflare.com"
                    for _ in range(60):
                        if c.state["stage"] == "ready":
                            break
                        time.sleep(0.05)
                    self.assertEqual(c.state["stage"], "ready")
                    self.assertEqual(c.state["selected"], "a100-40g/qwen38-fn-strata")
                    self.assertIsNone((c.ledger.get("open") or {}).get("applying"))
                finally:
                    control._http_json = old_http
            finally:
                control.RESUME_POLL_S = old_poll

    def test_startup_couple_restarts_interrupted_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            led_path = Path(tmp) / "ledger.json"
            led_path.write_text(json.dumps({
                "closed_cu": 0.0,
                "entries": [],
                "open": {
                    "start": time.time() - 60,
                    "seen": time.time() - 5,
                    "recipe": "a100-40g/qwen38-fn-strata",
                    "cu_per_hour": 8.16,
                    "endpoint": "gpu-a100-s-test999999",
                    "applying": {
                        "recipe": "a100-40g/qwen38-fn-strata",
                        "endpoint": "gpu-a100-s-test999999",
                        "flush": True,
                        "phase": "uploading",
                        "started_at": time.time() - 30,
                    },
                },
            }), encoding="utf-8")

            c = self._make_offline_control(tmp)
            c._probe_sessions = lambda: [{
                "name": "colabllm",
                "endpoint": "gpu-a100-s-test999999",
                "hardware": "A100",
                "shape": "Standard",
                "ours": True,
            }]
            c._download = lambda remote, timeout=100.0: None
            launched = []
            c._start_job = lambda recipe, endpoint=None, flush=False: launched.append((recipe["id"], endpoint, flush))

            res = c.couple("startup")
            self.assertTrue(res["ok"])
            self.assertEqual(res["code"], "restarted_apply")
            for _ in range(30):
                if launched:
                    break
                time.sleep(0.05)
            self.assertEqual(launched, [("a100-40g/qwen38-fn-strata", "gpu-a100-s-test999999", True)])


class TunnelDnsFallbackTests(unittest.TestCase):
    def test_urlopen_with_doh_falls_back_on_trycloudflare_gaierror(self):
        orig_urlopen = control.urllib.request.urlopen
        orig_doh = control._doh_resolve_trycloudflare
        orig_opener = control.urllib.request.build_opener
        opened = []

        def fake_urlopen(req, timeout=10.0):
            raise control.urllib.error.URLError(socket.gaierror(8, "nodename nor servname"))

        class DummyOpener:
            def open(self, req, timeout=10.0):
                opened.append((req.full_url, timeout))
                return "ok-via-doh"

        control.urllib.request.urlopen = fake_urlopen
        control._doh_resolve_trycloudflare = lambda host, timeout=4.0: "104.16.231.132"
        control.urllib.request.build_opener = lambda *handlers: DummyOpener()
        try:
            req = control.urllib.request.Request("https://abc-def.trycloudflare.com/health")
            self.assertEqual(control.urlopen_with_doh(req, timeout=7.0), "ok-via-doh")
            self.assertEqual(opened, [("https://abc-def.trycloudflare.com/health", 7.0)])

            # Non-trycloudflare hosts must NOT use the DoH fallback
            req2 = control.urllib.request.Request("https://example.invalid/health")
            with self.assertRaises(control.urllib.error.URLError):
                control.urlopen_with_doh(req2, timeout=7.0)
        finally:
            control.urllib.request.urlopen = orig_urlopen
            control._doh_resolve_trycloudflare = orig_doh
            control.urllib.request.build_opener = orig_opener

    def test_after_ready_waits_for_tunnel_before_marking_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_probe = control.Control._probe_cli
            orig_sleep = control.time.sleep
            control.Control._probe_cli = lambda self: None
            control.time.sleep = lambda s: None
            try:
                c = control.Control(str(ROOT), fake=False, state_dir=tmp, persist_ledger=False)
                c.job_recipe = control.RECIPES[0]
                c.state["stage"] = "loading"
                c._absorb("[up 10:10:51] READY")
                # Must stay in loading at 99% until couple("after_ready") verifies the tunnel
                self.assertEqual(c.state["stage"], "loading")
                self.assertEqual(c.state["progress"], 99.0)
                self.assertTrue(c.saw_ready)

                attempts = []
                def fake_couple(why="manual"):
                    attempts.append(why)
                    if len(attempts) < 3:
                        return {"ok": False, "code": "unreachable"}
                    c.state["stage"] = "ready"
                    c.state["progress"] = 100.0
                    return {"ok": True, "code": "coupled"}
                c.couple = fake_couple
                c._after_ready(control.RECIPES[0])
                self.assertEqual(attempts, ["after_ready", "after_ready", "after_ready"])
                self.assertEqual(c.state["stage"], "ready")
            finally:
                control.Control._probe_cli = orig_probe
                control.time.sleep = orig_sleep


class IdleStopSettingTests(unittest.TestCase):
    def _make_ctrl(self, tmp, persist_ledger=False):
        orig_probe = control.Control._probe_cli
        control.Control._probe_cli = lambda self: None
        try:
            c = control.Control(str(ROOT), fake=True, state_dir=tmp,
                                persist_ledger=persist_ledger, idle_stop_min=20)
        finally:
            control.Control._probe_cli = orig_probe
        return c

    def test_request_vm_sets_idle_stop_min_and_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = self._make_ctrl(tmp)
            c._run_vm_request = lambda *a, **kw: None
            # Preview includes chosen idle_stop_min without mutating live setting yet
            prev = c.request_vm({"accelerator": "G4", "shape": "st", "idle_stop_min": 90}, confirm=False)
            self.assertTrue(prev["ok"])
            self.assertEqual(prev["code"], "confirm_required")
            self.assertEqual(prev["warning"]["idle_stop_min"], 90)
            self.assertEqual(c.idle_stop_min, 20)

            # Confirm applies idle_stop_min immediately and records it on the request
            go = c.request_vm({"accelerator": "G4", "shape": "st", "idle_stop_min": 90}, confirm=True)
            self.assertTrue(go["ok"])
            self.assertEqual(go["idle_stop_min"], 90)
            self.assertEqual(c.idle_stop_min, 90)
            self.assertEqual(c.state["idle_stop_min"], 90)
            self.assertEqual(go["request"]["idle_stop_min"], 90)

            # Setting 0 disables idle auto-stop while keeping keepalive holding active
            off = c.request_vm({"accelerator": "A100", "shape": "hm", "idle_stop_min": 0}, confirm=True)
            self.assertTrue(off["ok"])
            self.assertEqual(c.idle_stop_min, 0)
            self.assertEqual(c.state["idle_stop_min"], 0)
            now = time.time()
            c.last_activity = now - 7200
            self.assertIsNone(c._idle_now(now))
            self.assertTrue(c._in_use(now))

            # Invalid values are rejected with bad_idle_stop
            for bad in (-1, 9999, "abc", True, 12.5):
                r = c.request_vm({"accelerator": "G4", "idle_stop_min": bad}, confirm=False)
                self.assertFalse(r["ok"], f"expected failure for {bad!r}")
                self.assertEqual(r["code"], "bad_idle_stop")

    def test_select_sets_and_carries_over_idle_stop_min(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = self._make_ctrl(tmp)
            c.colab.settled = lambda timeout=15: {"stage": "connected"}
            started = []
            c._start_job = lambda recipe, endpoint=None, flush=False: started.append((recipe["id"], c.idle_stop_min))
            runnable = next(r for r in control.RECIPES if r["runnable"])

            # Invalid value rejected
            bad = c.select(runnable["id"], confirm=False, idle_stop_min=-5)
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["code"], "bad_idle_stop")

            # Preview with explicit idle_stop_min=75
            prev = c.select(runnable["id"], confirm=False, idle_stop_min=75)
            self.assertTrue(prev["ok"])
            self.assertEqual(prev["code"], "confirm_required")
            self.assertEqual(prev["warning"]["idle_stop_min"], 75)
            self.assertEqual(c.idle_stop_min, 20)

            # Confirm without repeating idle_stop_min carries over 75 from pending confirmation
            go = c.select(runnable["id"], confirm=True)
            self.assertTrue(go["ok"])
            self.assertEqual(go["idle_stop_min"], 75)
            self.assertEqual(c.idle_stop_min, 75)
            self.assertEqual(started, [(runnable["id"], 75)])

    def test_open_ledger_restores_idle_stop_min_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.json"
            ledger_path.write_text(json.dumps({
                "closed_cu": 0.0,
                "sessions": [],
                "open": {
                    "start": time.time() - 60,
                    "seen": time.time(),
                    "recipe": control.RECIPES[0]["id"],
                    "cu_per_hour": 5.0,
                    "idle_stop_min": 120,
                },
            }), encoding="utf-8")
            c = self._make_ctrl(tmp, persist_ledger=True)
            self.assertEqual(c.idle_stop_min, 120)
            self.assertEqual(c.state["idle_stop_min"], 120)


class TasksSlotsAndTelemetryTests(unittest.TestCase):
    def _make_ctrl(self, tmp):
        orig_probe = control.Control._probe_cli
        control.Control._probe_cli = lambda self: None
        try:
            c = control.Control(str(ROOT), fake=True, state_dir=tmp, persist_ledger=False)
        finally:
            control.Control._probe_cli = orig_probe
        return c

    def test_active_task_register_list_and_kill(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = self._make_ctrl(tmp)
            tid = c.register_task("POST", "/v1/chat/completions", model="deepseek-v4.1-flash-coder",
                                  stream=True, msgs=3, tools=1)
            aborted = []
            c.attach_task_abort(tid, lambda: aborted.append(tid))
            c.update_task(tid, chunks=12, bytes_out=2048, phase="streaming")

            snap = c.get_tasks(include_slots=False)
            self.assertTrue(snap["ok"])
            self.assertEqual(len(snap["tasks"]), 1)
            self.assertEqual(snap["tasks"][0]["id"], tid)
            self.assertEqual(snap["tasks"][0]["chunks"], 12)
            self.assertEqual(snap["tasks"][0]["phase"], "streaming")

            res = c.kill_task(tid)
            self.assertTrue(res["ok"])
            self.assertEqual(res["code"], "task_killed")
            self.assertEqual(aborted, [tid])
            self.assertTrue(c.is_task_killing(tid))

            c.finish_task(tid)
            self.assertEqual(c.get_tasks(include_slots=False)["tasks"], [])
            miss = c.kill_task("task-9999")
            self.assertFalse(miss["ok"])
            self.assertEqual(miss["code"], "unknown_task")

    def test_fetch_slots_and_heartbeat_machine_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = self._make_ctrl(tmp)
            c.state["stage"] = "ready"
            c.state["endpoint"] = {"base": "https://demo.trycloudflare.com/v1", "key": "sk-test"}

            seen_urls = []
            orig_http = control._http_json
            try:
                def _fake_slots(url, key=None, timeout=10):
                    seen_urls.append(url)
                    return (
                        200,
                        [{
                            "id": 0, "id_task": 3135, "is_processing": True, "n_ctx": 131072,
                            "n_prompt_tokens": 6630, "n_prompt_tokens_processed": 6630,
                            "speculative": True,
                            "next_token": [{"n_decoded": 454, "n_remain": 15930}],
                        }],
                        12.0,
                    )
                control._http_json = _fake_slots
                slots, ok = c.fetch_slots()
                self.assertEqual(seen_urls, ["https://demo.trycloudflare.com/slots"])
                self.assertTrue(ok)
                self.assertEqual(len(slots), 1)
                self.assertEqual(slots[0]["id_task"], 3135)
                self.assertTrue(slots[0]["is_processing"])
                self.assertEqual(slots[0]["n_decoded"], 454)

                # Non-llama.cpp backend returns 404 -> graceful fallback
                control._http_json = lambda url, key=None, timeout=10: (404, None, 5.0)
                slots2, ok2 = c.fetch_slots()
                self.assertFalse(ok2)
                self.assertEqual(slots2, [])
            finally:
                control._http_json = orig_http

            # Heartbeat -> state["machine"] conversion
            mach = c._machine_from_heartbeat({
                "gpu": {"name": "RTX PRO 6000", "mem_used_mib": 85901.0, "mem_total_mib": 97887.0,
                        "util_pct": 92.0, "temp_c": 58.0, "power_w": 310.0},
                "ram": {"used_gib": 42.1, "total_gib": 176.9},
                "disk_free_gib": 49.6,
                "disk_total_gib": 235.7,
            })
            self.assertEqual(mach["gpu"]["used_mib"], 85901.0)
            self.assertEqual(mach["gpu"]["total_mib"], 97887.0)
            self.assertEqual(mach["disk"]["free_gib"], 49.6)
            self.assertEqual(mach["disk"]["total_gib"], 235.7)
            self.assertEqual(mach["source"], "heartbeat")

    def test_friendly_cloudflare_html_error_rewrite(self):
        import colabllm
        msg524 = colabllm.Handler._friendly_http_error(524, "<!DOCTYPE html><html>Cloudflare 524</html>")
        self.assertIn("524", msg524)
        self.assertNotIn("<!DOCTYPE", msg524)
        msg502 = colabllm.Handler._friendly_http_error(502, "<!DOCTYPE html><html>Bad gateway</html>")
        self.assertIn("502", msg502)
        self.assertNotIn("<html>", msg502)
        plain = colabllm.Handler._friendly_http_error(400, '{"error":"invalid model"}')
        self.assertEqual(plain, '{"error":"invalid model"}')

    def test_meter_synthesizes_timings_for_vllm_and_preserves_native(self):
        import colabllm
        # vLLM stream: delta.reasoning -> delta.content -> usage-only final chunk (no timings)
        m = colabllm.Meter()
        time.sleep(0.015)
        l1 = m.feed(b'data: {"choices":[{"delta":{"reasoning":"plan"}}]}\n', augment_chat=True)
        self.assertNotIn(b'"timings"', l1)
        self.assertIsNotNone(m.ttft)
        time.sleep(0.02)
        m.feed(b'data: {"choices":[{"delta":{"content":"done"}}]}\n', augment_chat=True)
        l_usage = m.feed(
            b'data: {"choices":[],"usage":{"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":25},"completion_tokens":40}}\n',
            augment_chat=True,
        )
        ev = json.loads(l_usage[6:])
        self.assertIn("timings", ev)
        self.assertEqual(ev["timings"]["cache_n"], 25)
        self.assertEqual(ev["timings"]["prompt_n"], 75)
        self.assertEqual(ev["timings"]["predicted_n"], 40)
        self.assertGreater(ev["timings"]["predicted_per_second"], 0)
        res = m.result()
        self.assertGreater(res["decode"], 0)
        self.assertEqual(res["predicted_n"], 40)

        # Native llama.cpp/ExLlamaV3 timings are preserved verbatim
        m2 = colabllm.Meter()
        native = b'data: {"choices":[],"timings":{"prompt_n":10,"prompt_ms":5.0,"predicted_n":20,"predicted_ms":100.0,"predicted_per_second":200.0}}\n'
        self.assertEqual(m2.feed(native, augment_chat=True), native)
        self.assertEqual(m2.result()["decode"], 200.0)


if __name__ == "__main__":
    unittest.main()
