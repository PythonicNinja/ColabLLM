"""Offline safety and contract tests for the vLLM adapter and Qwen4-35B-A3B G4 recipes."""
from __future__ import annotations

import copy
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import recipe as registry  # noqa: E402

BASH = shutil.which("bash")
if BASH and Path(BASH).parent.name.lower() == "windowsapps":
    BASH = None


class Qwen4VllmRegistryTests(unittest.TestCase):
    def test_qwen4_g4_recipes_and_env(self) -> None:
        reg = registry.load(str(REPO / "recipes.json"))
        self.assertEqual(registry.validate(reg), [])
        flat = {r["id"]: r for r in registry.flat(reg)}

        for rid, expected_repo, expected_served in (
            ("g4/qwen4-35b-a3b-nvfp4", "RadixArk/Qwen4-35B-A3B-NVFP4", "qwen4-35b-a3b-nvfp4"),
            ("g4/qwen4-35b-a3b-fp8", "Qwen/Qwen4-35B-A3B-FP8", "qwen4-35b-a3b-fp8"),
        ):
            self.assertIn(rid, flat)
            rec = flat[rid]
            self.assertEqual(rec["gpu"], "g4")
            self.assertEqual(rec["served_id"], expected_served)
            self.assertEqual(rec["facts"]["intelligence"]["v"], 25)
            self.assertTrue(rec["facts"]["weights"]["measured"])
            self.assertFalse(rec["facts"]["decode_tps"]["measured"])

            env = registry.launch_env(reg, rid)
            self.assertEqual(env["ENGINE"], "vllm")
            self.assertEqual(env["ACCELERATOR"], "G4")
            self.assertEqual(env["MODEL_REPO"], expected_repo)
            self.assertEqual(env["VLLM_PKG"], "vllm>=0.35.0rc1.dev273")
            self.assertEqual(env["VLLM_EXTRA_INDEX_URL"], "https://wheels.vllm.ai/nightly")
            self.assertEqual(env["VLLM_PRE"], "1")
            self.assertEqual(env["VLLM_TP_SIZE"], "1")
            self.assertEqual(env["VLLM_MAX_LEN"], "1048576")
            self.assertEqual(env["VLLM_KV_DTYPE"], "fp8")
            self.assertEqual(env["VLLM_TOOL_PARSER"], "qwen4")
            self.assertEqual(env["VLLM_REASONING_PARSER"], "qwen4")
            self.assertEqual(env["VLLM_TRUST_REMOTE_CODE"], "1")
            self.assertEqual(env["VLLM_USE_RUST_FRONTEND"], "1")
            self.assertIn("--mm-encoder-attn-backend TORCH_SDPA", env["VLLM_EXTRA_ARGS"])
            self.assertIn("--attention-config.indexer_kv_dtype fp8", env["VLLM_EXTRA_ARGS"])
            self.assertIn('"cpu_offload":false', env["VLLM_EXTRA_ARGS"])
            self.assertIn('"method":"mtp"', env["VLLM_EXTRA_ARGS"])
            self.assertIn('"num_speculative_tokens":3', env["VLLM_EXTRA_ARGS"])

        # Uncensored BF16 Qwen4 recipes (OpenUncensored, RAM-offloaded PLE)
        for rid, accel, max_len, kv_dtype, max_seqs, verified in (
            ("g4/qwen4-35b-a3b-uncensored", "G4", "1048576", "fp8", "2", True),
            ("h100/qwen4-35b-a3b-uncensored", "H100", "131072", "nvfp4", "1", False),
        ):
            self.assertIn(rid, flat)
            rec = flat[rid]
            self.assertTrue(rec["uncensored"])
            self.assertEqual(rec["served_id"], "qwen4-35b-a3b-uncensored")
            self.assertEqual(rec["facts"]["intelligence"]["v"], 25)
            self.assertTrue(rec["facts"]["weights"]["measured"])
            self.assertEqual(rec["verified"], verified)
            self.assertEqual(rec["facts"]["decode_tps"]["measured"], verified)

            uenv = registry.launch_env(reg, rid)
            self.assertEqual(uenv["ENGINE"], "vllm")
            self.assertEqual(uenv["ACCELERATOR"], accel)
            self.assertEqual(uenv["VISION"], "1")
            self.assertEqual(uenv["MODEL_REPO"], "OpenUncensored/Qwen4-35B-A3B-Uncensored")
            self.assertEqual(uenv["MODEL_REVISION"], "0b86787a3396095bc19ab2746ac58040ee53cc01")
            self.assertEqual(uenv["VLLM_MAX_LEN"], max_len)
            self.assertEqual(uenv["VLLM_KV_DTYPE"], kv_dtype)
            self.assertEqual(uenv["VLLM_MAX_SEQS"], max_seqs)
            self.assertEqual(uenv["VLLM_TOOL_PARSER"], "qwen4")
            self.assertEqual(uenv["VLLM_REASONING_PARSER"], "qwen4")
            self.assertEqual(uenv["VLLM_TRUST_REMOTE_CODE"], "1")
            self.assertEqual(uenv["VLLM_USE_RUST_FRONTEND"], "1")
            self.assertIn("--mm-encoder-attn-backend TORCH_SDPA", uenv["VLLM_EXTRA_ARGS"])
            self.assertIn("--attention-config.indexer_kv_dtype fp8", uenv["VLLM_EXTRA_ARGS"])
            self.assertIn('"cpu_offload":true', uenv["VLLM_EXTRA_ARGS"])
            self.assertIn('"method":"mtp"', uenv["VLLM_EXTRA_ARGS"])
            self.assertIn('"num_speculative_tokens":3', uenv["VLLM_EXTRA_ARGS"])

        # Cross-GPU Qwen4 recipes (H100 vLLM RAM-offloaded PLE + A100/L4 EXL3)
        h100_env = registry.launch_env(reg, "h100/qwen4-35b-a3b-fp8")
        self.assertEqual(h100_env["ENGINE"], "vllm")
        self.assertEqual(h100_env["ACCELERATOR"], "H100")
        self.assertEqual(h100_env["VLLM_KV_DTYPE"], "nvfp4")
        self.assertIn('"cpu_offload":true', h100_env["VLLM_EXTRA_ARGS"])

        for rid, accel, ctx in (
            ("l4/qwen4-35b-a3b-exl3-3bpw", "L4", "131072"),
            ("a100-40g/qwen4-35b-a3b-exl3-4bpw", "A100", "524288"),
            ("a100-80g-hm/qwen4-35b-a3b-exl3-5bpw", "A100", "1048576"),
        ):
            exl_env = registry.launch_env(reg, rid)
            self.assertEqual(exl_env["ENGINE"], "exl3")
            self.assertEqual(exl_env["ACCELERATOR"], accel)
            self.assertEqual(exl_env["NGRAM"], "1")
            self.assertEqual(exl_env["MTP"], "1")
            self.assertEqual(exl_env["CACHE_SIZE"], ctx)

    def test_validator_rejects_bad_vllm_index_and_prerelease_fields(self) -> None:
        base = json.loads((REPO / "recipes.json").read_text(encoding="utf-8"))

        bad1 = copy.deepcopy(base)
        m1 = next(x for x in bad1["models"] if x["id"] == "qwen4-35b-a3b-nvfp4")
        m1["vllm"]["extra_index_url"] = "http://insecure.example/simple"
        self.assertTrue(any("vllm.extra_index_url" in p for p in registry.validate(bad1)))

        bad2 = copy.deepcopy(base)
        m2 = next(x for x in bad2["models"] if x["id"] == "qwen4-35b-a3b-nvfp4")
        m2["vllm"]["prerelease"] = "yes"
        self.assertTrue(any("vllm.prerelease" in p for p in registry.validate(bad2)))

        bad3 = copy.deepcopy(base)
        m3 = next(x for x in bad3["models"] if x["id"] == "qwen4-35b-a3b-fp8")
        m3["vllm"]["venv"] = "relative/venv"
        self.assertTrue(any("vllm.venv" in p for p in registry.validate(bad3)))


@unittest.skipUnless(BASH, "a usable Bash executable is required for VM script checks")
class VllmRuntimeScriptTests(unittest.TestCase):
    def bash(self, script: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        return subprocess.run(
            [BASH, "-c", script],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=20,
            env=run_env,
        )

    def test_vllm_start_passes_qwen4_json_flags_and_strips_wrapper_env(self) -> None:
        reg = registry.load(str(REPO / "recipes.json"))
        qwen_env = registry.launch_env(reg, "g4/qwen4-35b-a3b-nvfp4")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            venv = tmp / "vllm-venv"
            vbin = venv / "bin"
            vbin.mkdir(parents=True)
            model_dir = tmp / "model"
            model_dir.mkdir()
            capture = tmp / "capture.json"
            log = tmp / "serve.log"

            # Symlink real python3 as VLLM_PY, and place a mock executable `vllm` binary.
            os.symlink(sys.executable, vbin / "python")
            mock_vllm = vbin / "vllm"
            mock_vllm.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                f"with open({str(capture)!r}, 'w', encoding='utf-8') as fh:\n"
                "    json.dump({'argv': sys.argv[1:], 'env': dict(os.environ)}, fh)\n",
                encoding="utf-8",
            )
            mock_vllm.chmod(mock_vllm.stat().st_mode | stat.S_IEXEC)

            run_env = dict(qwen_env)
            run_env.update({
                "VLLM_VENV": str(venv),
                "MODEL_DIR": str(model_dir),
                "KEY": "sk-test-secret-key",
                "PORT": "8091",
                "LOG": str(log),
            })
            r = self.bash(
                'say() { echo "$*"; }; status() { :; }; source ./vllm.sh; vllm_start; wait "$SERVER_PID"',
                env=run_env,
            )
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            data = json.loads(capture.read_text(encoding="utf-8"))
            argv = data["argv"]
            env_out = data["env"]

            self.assertEqual(argv[:2], ["serve", str(model_dir)])
            self.assertIn("--kv-cache-dtype", argv)
            self.assertEqual(argv[argv.index("--kv-cache-dtype") + 1], "fp8")
            self.assertIn("--mm-encoder-attn-backend", argv)
            self.assertEqual(argv[argv.index("--mm-encoder-attn-backend") + 1], "TORCH_SDPA")
            self.assertIn("--attention-config.indexer_kv_dtype", argv)
            self.assertEqual(argv[argv.index("--attention-config.indexer_kv_dtype") + 1], "fp8")
            self.assertIn("--tool-call-parser", argv)
            self.assertEqual(argv[argv.index("--tool-call-parser") + 1], "qwen4")
            self.assertIn("--reasoning-parser", argv)
            self.assertEqual(argv[argv.index("--reasoning-parser") + 1], "qwen4")
            self.assertIn("--trust-remote-code", argv)
            self.assertIn("--disable-flashinfer-autotune", argv)

            # Verify JSON flags survived shlex.split intact
            spec = json.loads(argv[argv.index("--speculative-config") + 1])
            self.assertEqual(spec, {"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": True})
            engram = json.loads(argv[argv.index("--engram-config") + 1])
            self.assertEqual(engram, {"cpu_offload": False})

            # API key & real vLLM runtime flags pass via env, never --api-key on CLI
            self.assertNotIn("--api-key", argv)
            self.assertEqual(env_out.get("VLLM_API_KEY"), "sk-test-secret-key")
            self.assertEqual(env_out.get("VLLM_USE_RUST_FRONTEND"), "1")
            # Wrapper-only config vars must be stripped
            for k in ("VLLM_VENV", "VLLM_PKG", "VLLM_EXTRA_INDEX_URL", "VLLM_PRE", "VLLM_EXTRA_ARGS"):
                self.assertNotIn(k, env_out)

    def test_vllm_install_uses_nightly_index_and_upgrades_existing_venv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_bin = tmp / "fakebin"
            fake_bin.mkdir()
            venv = tmp / "vllm-venv"
            vbin = venv / "bin"
            vbin.mkdir(parents=True)
            model_dir = tmp / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            (model_dir / ".colabllm-revision").write_text("RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3", encoding="utf-8")

            uv_log = tmp / "uv_calls.jsonl"
            # Mock python inside venv that pretends vllm + flashinfer_cubin are already installed
            mock_py = vbin / "python"
            mock_py.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "cmd = ' '.join(sys.argv[1:])\n"
                "if 'vllm.__version__' in cmd:\n"
                "    print('0.35.0rc1.dev273')\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            mock_py.chmod(mock_py.stat().st_mode | stat.S_IEXEC)
            mock_vllm = vbin / "vllm"
            mock_vllm.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            mock_vllm.chmod(mock_vllm.stat().st_mode | stat.S_IEXEC)
            mock_ninja = vbin / "ninja"
            mock_ninja.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            mock_ninja.chmod(mock_ninja.stat().st_mode | stat.S_IEXEC)

            # Seed an older spec marker so vllm_install must upgrade
            (venv / ".colabllm-vllm-spec").write_text("vllm||0\n", encoding="utf-8")

            # Mock uv binary that records its invocations
            mock_uv = fake_bin / "uv"
            mock_uv.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                f"with open({str(uv_log)!r}, 'a', encoding='utf-8') as fh:\n"
                "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n",
                encoding="utf-8",
            )
            mock_uv.chmod(mock_uv.stat().st_mode | stat.S_IEXEC)

            run_env = {
                "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                "VLLM_VENV": str(venv),
                "VLLM_PKG": "vllm>=0.35.0rc1.dev273",
                "VLLM_EXTRA_INDEX_URL": "https://wheels.vllm.ai/nightly",
                "VLLM_PRE": "1",
                "MODEL_REPO": "RadixArk/Qwen4-35B-A3B-NVFP4",
                "MODEL_REVISION": "7d83fac3",
                "MODEL_DIR": str(model_dir),
            }
            r = self.bash(
                'say() { echo "$*"; }; status() { :; }; source ./vllm.sh; vllm_install',
                env=run_env,
            )
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            calls = [json.loads(line) for line in uv_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(calls), 1)
            args = calls[0]
            self.assertIn("--upgrade", args)
            self.assertIn("--extra-index-url", args)
            self.assertEqual(args[args.index("--extra-index-url") + 1], "https://wheels.vllm.ai/nightly")
            self.assertIn("--index-strategy", args)
            self.assertEqual(args[args.index("--index-strategy") + 1], "unsafe-best-match")
            self.assertIn("--prerelease=allow", args)
            self.assertIn("vllm>=0.35.0rc1.dev273", args)
            self.assertEqual(
                (venv / ".colabllm-vllm-spec").read_text(encoding="utf-8").strip(),
                "vllm>=0.35.0rc1.dev273|https://wheels.vllm.ai/nightly|1",
            )

            # Second run with the same spec should be idempotent (no additional uv call)
            r2 = self.bash(
                'say() { echo "$*"; }; status() { :; }; source ./vllm.sh; vllm_install',
                env=run_env,
            )
            self.assertEqual(r2.returncode, 0, msg=r2.stdout + r2.stderr)
            calls2 = [json.loads(line) for line in uv_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(calls2), 1)


if __name__ == "__main__":
    unittest.main()
