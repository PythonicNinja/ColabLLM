"""Offline registry and runtime tests for Infernix recipes and scripts/infernix.sh."""
from __future__ import annotations

import copy
import json
import os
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
import status_proxy  # noqa: E402


class InfernixRuntimeTests(unittest.TestCase):
    def test_infernix_recipe_present_valid_and_g4_only(self) -> None:
        reg = registry.load()
        self.assertEqual(registry.validate(reg), [])
        flat = {r["id"]: r for r in registry.flat(reg)}

        rid = "g4/qwen4-35b-a3b-heretic-infernix"
        self.assertIn(rid, flat)
        rec = flat[rid]
        self.assertEqual(rec["served_id"], "qwen4-35b-a3b-heretic-infernix")
        self.assertTrue(rec["uncensored"])
        self.assertTrue(rec["verified"])
        self.assertTrue(rec["facts"]["weights"]["measured"])
        self.assertAlmostEqual(rec["facts"]["weights"]["v"], 41.44, places=2)
        self.assertTrue(rec["facts"]["decode_tps"]["measured"])
        self.assertEqual(rec["facts"]["decode_tps"]["v"], 729.4)
        self.assertTrue(rec["facts"]["vram_mib"]["measured"])
        self.assertEqual(rec["facts"]["vram_mib"]["v"], 36087)

        env = registry.launch_env(reg, rid)
        self.assertEqual(env["ENGINE"], "infernix")
        self.assertEqual(env["ACCELERATOR"], "G4")
        self.assertEqual(env["MODEL_REPO"], "yanauto/Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix")
        self.assertEqual(len(env["MODEL_REVISION"]), 40)
        self.assertEqual(env["MODEL_DIR"], "/content/models/qwen4-35b-a3b-heretic-infernix")
        self.assertEqual(env["INFERNIX_REPO"], "https://github.com/Wallawalla47/Infernix.git")
        self.assertEqual(len(env["INFERNIX_COMMIT"]), 40)
        self.assertEqual(env["INFERNIX_CUDA_ARCH"], "120a")
        self.assertEqual(env["INFERNIX_MODEL_FILE"], "Qwen4-35B-A3B-Heretic-NVFP4-Dense8-Infernix.infernix")
        self.assertEqual(env["INFERNIX_NGRAM_FILE"], "Qwen4-35B-A3B-NVFP4-Infernix.ngram")
        self.assertEqual(env["INFERNIX_NGRAM_RESIDENCY"], "ram")
        self.assertEqual(env["INFERNIX_CONTEXT"], "auto")
        self.assertEqual(env["INFERNIX_CONCURRENCY"], "2")
        self.assertEqual(env["INFERNIX_KV_DTYPE"], "int8")
        self.assertEqual(env["INFERNIX_SPEC"], "dflash2")
        self.assertEqual(env["INFERNIX_DRAFT_TOKENS"], "auto")
        self.assertEqual(env["INFERNIX_LM_HEAD_DRAFT"], "1")
        self.assertEqual(env["INFERNIX_VISION"], "1")
        self.assertEqual(env["INFERNIX_PRESERVE_THINKING"], "1")
        self.assertEqual(env["VISION"], "1")

        # Blackwell sm_120a only: fits G4, excluded from H100 / A100 / L4 / T4
        g4_fit = control._fitting_recipes({"hardware": "G4", "shape": "Standard", "endpoint": "gpu-g4-s-x", "variant": "GPU"})
        h100_fit = control._fitting_recipes({"hardware": "H100", "shape": "Standard", "endpoint": "gpu-h100-s-x", "variant": "GPU"})
        a100_fit = control._fitting_recipes({"hardware": "A100", "shape": "High-RAM", "endpoint": "gpu-a100-hm-x", "variant": "GPU"})
        self.assertIn(rid, g4_fit)
        self.assertNotIn(rid, h100_fit)
        self.assertNotIn(rid, a100_fit)

    def test_infernix_in_kit_and_shell_syntax(self) -> None:
        self.assertIn("infernix.sh", provision.KIT)
        res = subprocess.run(
            ["bash", "-n", str(REPO / "scripts" / "infernix.sh"),
             str(REPO / "scripts" / "bootstrap.sh"), str(REPO / "scripts" / "serve.sh")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_validator_rejects_bad_infernix_fields(self) -> None:
        base = json.loads((REPO / "recipes.json").read_text(encoding="utf-8"))

        bad1 = copy.deepcopy(base)
        m1 = next(x for x in bad1["models"] if x["id"] == "qwen4-35b-a3b-heretic-infernix")
        m1["infernix"]["repo"] = "http://insecure.example/Infernix.git"
        self.assertTrue(any("infernix.repo" in p for p in registry.validate(bad1)))

        bad2 = copy.deepcopy(base)
        m2 = next(x for x in bad2["models"] if x["id"] == "qwen4-35b-a3b-heretic-infernix")
        m2["infernix"]["commit"] = "not-a-sha"
        self.assertTrue(any("infernix.commit" in p for p in registry.validate(bad2)))

        bad3 = copy.deepcopy(base)
        m3 = next(x for x in bad3["models"] if x["id"] == "qwen4-35b-a3b-heretic-infernix")
        m3["infernix"]["model_file"] = "weights.gguf"
        self.assertTrue(any("infernix.model_file" in p for p in registry.validate(bad3)))

        bad4 = copy.deepcopy(base)
        m4 = next(x for x in bad4["models"] if x["id"] == "qwen4-35b-a3b-heretic-infernix")
        m4["infernix"]["context"] = 1024
        self.assertTrue(any("infernix.context" in p for p in registry.validate(bad4)))

    def test_infernix_start_builds_expected_argv_and_strips_wrapper_env(self) -> None:
        reg = registry.load()
        env_map = registry.launch_env(reg, "g4/qwen4-35b-a3b-heretic-infernix")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_dir = tmp / "model"
            model_dir.mkdir()
            model_file = model_dir / env_map["INFERNIX_MODEL_FILE"]
            ngram_file = model_dir / env_map["INFERNIX_NGRAM_FILE"]
            model_file.write_bytes(b"INFERNIX")
            ngram_file.write_bytes(b"NGRAM")
            capture = tmp / "captured.json"
            log = tmp / "serve.log"

            mock_bin = tmp / "infernix-serve"
            mock_bin.write_text(
                f"""#!{sys.executable}
import json, os, sys
payload = {{
    "argv": sys.argv[1:],
    "wrapper_vars": sorted(k for k in os.environ if k.startswith("INFERNIX_")),
}}
with open({str(capture)!r}, "w", encoding="utf-8") as fh:
    json.dump(payload, fh)
""",
                encoding="utf-8",
            )
            mock_bin.chmod(0o755)

            run_env = os.environ.copy()
            run_env.update(env_map)
            run_env.update({
                "INFERNIX_BIN": str(mock_bin),
                "MODEL_DIR": str(model_dir),
                "PORT": "8091",
                "LOG": str(log),
                "INFERNIX_EXTRA_ARGS": "--prefix-cache-slots 4",
            })

            res = subprocess.run(
                [
                    "bash", "-c",
                    'say() { echo "$*"; }; status() { :; }; source ./infernix.sh; infernix_start; wait "$SERVER_PID"',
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

            self.assertEqual(argv[0], str(model_file))
            self.assertIn("--model-id", argv)
            self.assertIn("qwen4-35b-a3b-heretic-infernix", argv)
            self.assertIn("--host", argv)
            self.assertIn("127.0.0.1", argv)
            self.assertIn("--port", argv)
            self.assertIn("8091", argv)
            self.assertIn("--ngram-volume", argv)
            self.assertIn(str(ngram_file), argv)
            self.assertIn("--ngram-residency", argv)
            self.assertIn("ram", argv)
            self.assertIn("--max-context", argv)
            self.assertIn("auto", argv)
            self.assertIn("--max-concurrency", argv)
            self.assertIn("2", argv)
            self.assertIn("--kv-dtype", argv)
            self.assertIn("int8", argv)
            self.assertIn("--spec", argv)
            self.assertIn("dflash2", argv)
            self.assertIn("--draft-tokens", argv)
            self.assertIn("--lm-head-draft", argv)
            self.assertIn("--vision", argv)
            self.assertIn("--preserve-thinking", argv)
            self.assertIn("--prefix-cache-slots", argv)
            self.assertEqual(got["wrapper_vars"], [])

    def test_status_proxy_reports_infernix_metadata(self) -> None:
        saved = dict(os.environ)
        try:
            os.environ["ENGINE"] = "infernix"
            os.environ["MODEL_ID"] = "qwen4-35b-a3b-heretic-infernix"
            os.environ["RECIPE"] = "g4/qwen4-35b-a3b-heretic-infernix"
            os.environ["INFERNIX_CONTEXT"] = "auto"
            os.environ["INFERNIX_CONCURRENCY"] = "2"
            os.environ["INFERNIX_VISION"] = "1"
            st = status_proxy._build_status()
            self.assertEqual(st["engine"], "infernix")
            self.assertEqual(st["context"]["max_positions"], 1048576)
            self.assertEqual(st["concurrency"]["serving"], 2)
            self.assertTrue(st["vision"]["enabled"])
            self.assertTrue(st["vision"]["available"])
        finally:
            os.environ.clear()
            os.environ.update(saved)


if __name__ == "__main__":
    unittest.main()
