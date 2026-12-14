"""Offline registry and runtime tests for NInfer recipes and scripts/ninfer.sh."""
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
import provision  # noqa: E402
import recipe as registry  # noqa: E402
import status_proxy  # noqa: E402

BASH = shutil.which("bash")
if BASH and Path(BASH).parent.name.lower() == "windowsapps":
    BASH = None


class NInferRuntimeTests(unittest.TestCase):
    def test_ninfer_recipe_present_valid_and_g4_only(self) -> None:
        reg = registry.load(str(REPO / "recipes.json"))
        self.assertEqual(registry.validate(reg), [])

        rid = "g4/deepseek-v41-flash-1214-ninfer"
        rec = registry.find(reg, rid)
        self.assertEqual(rec["gpu"], "g4")
        self.assertEqual(rec["model"], "deepseek-v41-flash-1214-ninfer")
        self.assertEqual(rec["status"], "unmeasured")
        self.assertEqual(rec["eta_min"], 16)
        self.assertTrue(rec["facts"]["decode_tps"]["measured"])
        self.assertTrue(rec["facts"]["prefill_tps"]["measured"])
        self.assertTrue(rec["facts"]["vram_mib"]["measured"])
        self.assertTrue(rec["facts"]["weights"]["measured"])

        env = registry.launch_env(reg, rid)
        self.assertEqual(env["ENGINE"], "ninfer")
        self.assertEqual(env["ACCELERATOR"], "G4")
        self.assertEqual(env["MODEL_DIR"], "/content/models/ds41-flash-1214-ninfer")
        self.assertEqual(env["MODEL_ID"], "deepseek-v4.1-flash-1214-ninfer")
        self.assertEqual(env["NINFER_CUDA_ARCH"], "120a")
        self.assertEqual(env["NINFER_MODEL_FILE"], "text.ninfer")
        self.assertEqual(env["NINFER_NGRAM_FILE"], "engram.ninfer")
        self.assertEqual(env["NINFER_SHM_FILES"], "text.ninfer.part-0003")
        self.assertEqual(env["NINFER_EXPERT_RESIDENCY"], "host")
        self.assertEqual(env["NINFER_NGRAM_RESIDENCY"], "disk")
        self.assertEqual(env["NINFER_CONTEXT"], "131072")
        self.assertEqual(env["NINFER_CONCURRENCY"], "2")
        self.assertEqual(env["NINFER_SPEC"], "dspark")
        self.assertEqual(env["NINFER_DRAFT_TOKENS"], "3")
        self.assertEqual(env["NINFER_MIN_DISK_GIB"], "196")
        self.assertEqual(env["NINFER_MIN_SHM_GIB"], "32")

        sys.path.insert(0, str(REPO / "frontend"))
        import control  # noqa: E402
        g4_fit = control._fitting_recipes({"hardware": "G4", "shape": "Standard", "endpoint": "gpu-g4-s-x", "variant": "GPU"})
        h100_fit = control._fitting_recipes({"hardware": "H100", "shape": "Standard", "endpoint": "gpu-h100-s-x", "variant": "GPU"})
        a100_fit = control._fitting_recipes({"hardware": "A100", "shape": "High-RAM", "endpoint": "gpu-a100-hm-x", "variant": "GPU"})
        self.assertIn(rid, g4_fit)
        self.assertNotIn(rid, h100_fit)
        self.assertNotIn(rid, a100_fit)

    def test_ninfer_in_kit_and_shell_syntax(self) -> None:
        self.assertIn("ninfer.sh", provision.KIT)
        if BASH:
            r = subprocess.run(
                [BASH, "-n", str(REPO / "scripts" / "ninfer.sh"),
                 str(REPO / "scripts" / "bootstrap.sh"), str(REPO / "scripts" / "serve.sh")],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_validator_rejects_bad_ninfer_fields(self) -> None:
        base = json.loads((REPO / "recipes.json").read_text(encoding="utf-8"))

        bad1 = copy.deepcopy(base)
        m1 = next(x for x in bad1["models"] if x["id"] == "deepseek-v41-flash-1214-ninfer")
        m1["ninfer"]["repo"] = "http://insecure.example/ninfer.git"
        self.assertTrue(any("ninfer.repo" in p for p in registry.validate(bad1)))

        bad2 = copy.deepcopy(base)
        m2 = next(x for x in bad2["models"] if x["id"] == "deepseek-v41-flash-1214-ninfer")
        m2["ninfer"]["commit"] = "not-a-sha"
        self.assertTrue(any("ninfer.commit" in p for p in registry.validate(bad2)))

        bad3 = copy.deepcopy(base)
        m3 = next(x for x in bad3["models"] if x["id"] == "deepseek-v41-flash-1214-ninfer")
        m3["ninfer"]["model_file"] = "weights.gguf"
        self.assertTrue(any("ninfer.model_file" in p for p in registry.validate(bad3)))

        bad4 = copy.deepcopy(base)
        m4 = next(x for x in bad4["models"] if x["id"] == "deepseek-v41-flash-1214-ninfer")
        m4["ninfer"]["bin_sha256"] = "short"
        self.assertTrue(any("ninfer.bin_sha256" in p for p in registry.validate(bad4)))

    @unittest.skipUnless(BASH, "bash required")
    def test_ninfer_weights_splits_shm_files_and_cleans_xet_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            stub_pkg = tmp / "pylib"
            (stub_pkg / "huggingface_hub").mkdir(parents=True)
            (stub_pkg / "huggingface_hub" / "__init__.py").write_text(
                "import fnmatch, pathlib\n"
                "REPO_FILES = [\n"
                "    'text.ninfer', 'text.ninfer.part-0001', 'text.ninfer.part-0002',\n"
                "    'text.ninfer.part-0003', 'text.ninfer.part-0004',\n"
                "    'engram.ninfer', 'engram.ninfer.part-0001', 'SHA256SUMS',\n"
                "]\n"
                "def snapshot_download(repo_id, revision, local_dir, allow_patterns=None, ignore_patterns=None, max_workers=8):\n"
                "    base = pathlib.Path(local_dir)\n"
                "    for f in REPO_FILES:\n"
                "        if allow_patterns and not any(fnmatch.fnmatch(f, p) for p in allow_patterns):\n"
                "            continue\n"
                "        if ignore_patterns and any(fnmatch.fnmatch(f, p) for p in ignore_patterns):\n"
                "            continue\n"
                "        p = base / f\n"
                "        p.parent.mkdir(parents=True, exist_ok=True)\n"
                "        p.write_bytes(b'NINF')\n"
                "    return str(base)\n",
                encoding="utf-8",
            )
            (stub_pkg / "hf_xet.py").write_text("", encoding="utf-8")

            m_dir = tmp / "ds1214-ninfer"
            shm_root = tmp / "fake_shm"
            r = subprocess.run(
                [BASH, "-c", 'say() { echo "$*"; }; status() { :; }; source ./ninfer.sh; ninfer_weights'],
                cwd=ROOT,
                capture_output=True,
                text=True,
                env={
                    **os.environ,
                    "PYTHONPATH": str(stub_pkg),
                    "MODEL_REPO": "yusufefeerg/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-IQ1_M-DSpark-NInfer-v3",
                    "MODEL_REVISION": "9ab90b3df2b6e12627fffc4cbe31c4fa8cfd6f51",
                    "MODEL_DIR": str(m_dir),
                    "NINFER_SHM_ROOT": str(shm_root),
                    "NINFER_MODEL_FILE": "text.ninfer",
                    "NINFER_NGRAM_FILE": "engram.ninfer",
                    "NINFER_SHM_FILES": "text.ninfer.part-0003",
                    "NINFER_MIN_SHM_GIB": "32",
                },
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertTrue((m_dir / "text.ninfer").is_file() and not (m_dir / "text.ninfer").is_symlink())
            self.assertTrue((m_dir / "engram.ninfer").is_file())
            part3 = m_dir / "text.ninfer.part-0003"
            self.assertTrue(part3.is_symlink())
            self.assertEqual(part3.resolve(), (shm_root / "ds1214-ninfer" / "text.ninfer.part-0003").resolve())
            self.assertFalse((shm_root / "ds1214-ninfer" / ".xet-cache").exists())

    @unittest.skipUnless(BASH, "bash required")
    def test_ninfer_start_builds_expected_argv_and_strips_wrapper_env(self) -> None:
        reg = registry.load(str(REPO / "recipes.json"))
        env_map = registry.launch_env(reg, "g4/deepseek-v41-flash-1214-ninfer")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_dir = tmp / "model"
            model_dir.mkdir()
            (model_dir / "text.ninfer").write_bytes(b"NINF")
            (model_dir / "engram.ninfer").write_bytes(b"NGRM")
            out_json = tmp / "captured.json"
            mock_bin = tmp / "ninfer-serve"
            mock_bin.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                f"open({str(out_json)!r}, 'w').write(json.dumps({{'argv': sys.argv, 'ninfer_env': [k for k in os.environ if k.startswith('NINFER_')]}}))\n",
                encoding="utf-8",
            )
            mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)
            log_file = tmp / "serve.log"

            run_env = os.environ.copy()
            run_env.update(env_map)
            run_env.update({
                "MODEL_DIR": str(model_dir),
                "NINFER_BIN": str(mock_bin),
                "PORT": "8091",
                "LOG": str(log_file),
            })
            r = subprocess.run(
                [BASH, "-c", 'say() { echo "$*"; }; status() { :; }; source ./ninfer.sh; ninfer_start; wait "$SERVER_PID"'],
                cwd=ROOT,
                env=run_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            captured = json.loads(out_json.read_text(encoding="utf-8"))
            argv = captured["argv"]
            self.assertEqual(argv[0], str(mock_bin))
            self.assertEqual(argv[1], str(model_dir / "text.ninfer"))
            self.assertIn("--model-id", argv)
            self.assertIn("deepseek-v4.1-flash-1214-ninfer", argv)
            self.assertIn("--ngram-table", argv)
            self.assertIn(str(model_dir / "engram.ninfer"), argv)
            self.assertIn("--ngram-residency", argv)
            self.assertIn("disk", argv)
            self.assertIn("--expert-residency", argv)
            self.assertIn("host", argv)
            self.assertIn("--max-context", argv)
            self.assertIn("131072", argv)
            self.assertIn("--max-concurrency", argv)
            self.assertIn("2", argv)
            self.assertIn("--spec", argv)
            self.assertIn("dspark", argv)
            self.assertIn("--draft-tokens", argv)
            self.assertIn("3", argv)
            self.assertNotIn("--vision", argv)
            self.assertEqual(captured["ninfer_env"], [])

    def test_status_proxy_reports_ninfer_metadata(self) -> None:
        old = {k: os.environ.get(k) for k in ("ENGINE", "MODEL_ID", "RECIPE", "NINFER_CONTEXT", "NINFER_CONCURRENCY", "NINFER_VISION")}
        try:
            os.environ["ENGINE"] = "ninfer"
            os.environ["MODEL_ID"] = "deepseek-v4.1-flash-1214-ninfer"
            os.environ["RECIPE"] = "g4/deepseek-v41-flash-1214-ninfer"
            os.environ["NINFER_CONTEXT"] = "131072"
            os.environ["NINFER_CONCURRENCY"] = "2"
            os.environ["NINFER_VISION"] = "0"
            st = status_proxy._build_status()
            self.assertEqual(st["engine"], "ninfer")
            self.assertEqual(st["model"], "deepseek-v4.1-flash-1214-ninfer")
            self.assertEqual(st["context"]["max_positions"], 131072)
            self.assertEqual(st["concurrency"]["serving"], 2)
            self.assertFalse(st["vision"]["enabled"])
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
