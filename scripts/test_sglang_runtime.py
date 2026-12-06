"""Offline registry and runtime tests for SGLang recipes and scripts/sglang.sh."""
from __future__ import annotations

import copy
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "frontend"))
import control  # noqa: E402
import provision  # noqa: E402
import recipe as registry  # noqa: E402


class SglangRuntimeTests(unittest.TestCase):
    def test_sglang_and_h100_qwen4_recipes_present_and_valid(self) -> None:
        reg = registry.load()
        self.assertEqual(registry.validate(reg), [])
        flat = {r["id"]: r for r in registry.flat(reg)}

        # 1. G4 NVFP4 SGLang NEXTN recipe
        rid = "g4/qwen4-35b-a3b-nvfp4-sglang"
        self.assertIn(rid, flat)
        rec = flat[rid]
        self.assertEqual(rec["served_id"], "qwen4-35b-a3b-nvfp4-sglang")
        self.assertTrue(rec["verified"])
        self.assertTrue(rec["facts"]["weights"]["measured"])
        self.assertTrue(rec["facts"]["decode_tps"]["measured"])
        self.assertEqual(rec["facts"]["decode_tps"]["v"], 226.0)
        self.assertTrue(rec["facts"]["vram_mib"]["measured"])
        self.assertEqual(rec["facts"]["vram_mib"]["v"], 91363)

        env = registry.launch_env(reg, rid)
        self.assertEqual(env["ENGINE"], "sglang")
        self.assertEqual(env["ACCELERATOR"], "G4")
        self.assertEqual(env["MODEL_REPO"], "RadixArk/Qwen4-35B-A3B-NVFP4")
        self.assertEqual(env["MODEL_DIR"], "/content/models/qwen4-35b-a3b-nvfp4-sglang")
        self.assertEqual(env["SGLANG_REPO"], "https://github.com/sgl-project/sglang.git")
        self.assertEqual(env["SGLANG_REF"], "refs/pull/55182/head")
        self.assertEqual(len(env["SGLANG_COMMIT"]), 40)
        self.assertEqual(env["SGLANG_TP_SIZE"], "1")
        self.assertEqual(env["SGLANG_CONTEXT"], "1048576")
        self.assertEqual(env["SGLANG_MEM_FRACTION"], "0.85")
        self.assertEqual(env["SGLANG_CHUNKED_PREFILL"], "8192")
        self.assertEqual(env["SGLANG_TOOL_PARSER"], "qwen4")
        self.assertEqual(env["SGLANG_REASONING_PARSER"], "qwen4")
        self.assertEqual(env["SGLANG_TRUST_REMOTE_CODE"], "1")
        self.assertEqual(env["VISION"], "1")
        self.assertIn("--no-ple-offload-embedding", env["SGLANG_EXTRA_ARGS"])
        self.assertIn("--qsa-indexer-dtype fp8_e4m3", env["SGLANG_EXTRA_ARGS"])
        self.assertIn("--speculative-algorithm NEXTN", env["SGLANG_EXTRA_ARGS"])
        self.assertIn("--speculative-num-steps 3", env["SGLANG_EXTRA_ARGS"])
        self.assertIn("--speculative-num-draft-tokens 4", env["SGLANG_EXTRA_ARGS"])

        # 2. H100-80G FP8 vLLM (NVFP4 KV, Host RAM PLE, 1M ctx) recipe
        hrid = "h100/qwen4-35b-a3b-fp8"
        self.assertIn(hrid, flat)
        henv = registry.launch_env(reg, hrid)
        self.assertEqual(henv["ENGINE"], "vllm")
        self.assertEqual(henv["ACCELERATOR"], "H100")
        self.assertEqual(henv["VLLM_MAX_LEN"], "1048576")
        self.assertEqual(henv["VLLM_KV_DTYPE"], "nvfp4")
        self.assertIn('"cpu_offload":true', henv["VLLM_EXTRA_ARGS"])
        self.assertEqual(henv["VISION"], "1")

        # 3. G4 Blackwell-only NVFP4 SGLang recipe fits G4, excluded from H100/A100
        g4_fit = control._fitting_recipes({"hardware": "G4", "shape": "Standard", "endpoint": "gpu-g4-s-x", "variant": "GPU"})
        h100_fit = control._fitting_recipes({"hardware": "H100", "shape": "Standard", "endpoint": "gpu-h100-s-x", "variant": "GPU"})
        self.assertIn(rid, g4_fit)
        self.assertNotIn(rid, h100_fit)
        self.assertIn(hrid, h100_fit)
        self.assertNotIn(hrid, g4_fit)

    def test_sglang_in_kit_and_shell_syntax(self) -> None:
        self.assertIn("sglang.sh", provision.KIT)
        res = subprocess.run(
            ["bash", "-n", str(REPO / "scripts" / "sglang.sh")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_validator_rejects_bad_sglang_fields(self) -> None:
        base = json.loads((REPO / "recipes.json").read_text(encoding="utf-8"))

        bad1 = copy.deepcopy(base)
        m1 = next(x for x in bad1["models"] if x["id"] == "qwen4-35b-a3b-nvfp4-sglang")
        m1["sglang"]["repo"] = "http://insecure.example/sglang.git"
        self.assertTrue(any("sglang.repo" in p for p in registry.validate(bad1)))

        bad2 = copy.deepcopy(base)
        m2 = next(x for x in bad2["models"] if x["id"] == "qwen4-35b-a3b-nvfp4-sglang")
        m2["sglang"]["commit"] = "not-a-sha"
        self.assertTrue(any("sglang.commit" in p for p in registry.validate(bad2)))

        bad3 = copy.deepcopy(base)
        m3 = next(x for x in bad3["models"] if x["id"] == "qwen4-35b-a3b-nvfp4-sglang")
        m3["sglang"]["mem_fraction"] = 1.5
        self.assertTrue(any("sglang.mem_fraction" in p for p in registry.validate(bad3)))

    def test_sglang_start_uses_0600_config_file_and_strips_wrapper_env(self) -> None:
        reg = registry.load()
        env_map = registry.launch_env(reg, "g4/qwen4-35b-a3b-nvfp4-sglang")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            venv = tmp / "sglang-venv"
            vbin = venv / "bin"
            vbin.mkdir(parents=True)
            model_dir = tmp / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            capture = tmp / "captured.json"
            auth_cfg = tmp / "sglang-auth.yaml"
            log = tmp / "serve.log"

            # Wrapper python that handles the bootstrap script normally, then captures
            # the execv'd `-m sglang.launch_server ...` invocation.
            mock_py = vbin / "python"
            mock_py.write_text(
                f"""#!{sys.executable}
import json, os, runpy, sys
if len(sys.argv) >= 3 and sys.argv[1] == "-m" and sys.argv[2] == "sglang.launch_server":
    payload = {{
        "argv": sys.argv[1:],
        "wrapper_vars": sorted(k for k in os.environ if k.startswith("SGLANG_") or k == "COLABLLM_SGLANG_KEY"),
    }}
    with open({str(capture)!r}, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    sys.exit(0)
if len(sys.argv) >= 2 and sys.argv[1] == "-":
    code = sys.stdin.read()
    sys.argv = ["-"] + sys.argv[2:]
    exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)
""",
                encoding="utf-8",
            )
            mock_py.chmod(0o755)

            run_env = os.environ.copy()
            run_env.update(env_map)
            run_env.update({
                "SGLANG_VENV": str(venv),
                "SGLANG_AUTH_CONFIG": str(auth_cfg),
                "MODEL_DIR": str(model_dir),
                "KEY": "sk-test-secret-sglang-key",
                "PORT": "8091",
                "LOG": str(log),
            })

            res = subprocess.run(
                [
                    "bash", "-c",
                    'say() { echo "$*"; }; status() { :; }; source ./sglang.sh; sglang_start; wait "$SERVER_PID"',
                ],
                cwd=str(REPO / "scripts"),
                env=run_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + "\n" + log.read_text())
            self.assertTrue(capture.exists(), msg=log.read_text())
            got = json.loads(capture.read_text(encoding="utf-8"))
            argv = got["argv"]

            self.assertEqual(argv[:2], ["-m", "sglang.launch_server"])
            self.assertIn("--model-path", argv)
            self.assertIn("--served-model-name", argv)
            self.assertIn("qwen4-35b-a3b-nvfp4-sglang", argv)
            self.assertIn("--config", argv)
            self.assertIn(str(auth_cfg), argv)
            self.assertNotIn("--api-key", argv)
            self.assertNotIn("sk-test-secret-sglang-key", argv)
            self.assertIn("--speculative-algorithm", argv)
            self.assertIn("NEXTN", argv)
            self.assertIn("--no-ple-offload-embedding", argv)
            self.assertIn("--qsa-indexer-dtype", argv)
            self.assertIn("fp8_e4m3", argv)
            self.assertEqual(got["wrapper_vars"], [])

            # Auth YAML exists, is 0600, and holds the key
            self.assertTrue(auth_cfg.exists())
            mode = stat.S_IMODE(auth_cfg.stat().st_mode)
            self.assertEqual(mode, 0o600)
            self.assertIn('api-key: "sk-test-secret-sglang-key"', auth_cfg.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
