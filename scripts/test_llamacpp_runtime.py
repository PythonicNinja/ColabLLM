"""Offline safety and contract tests for the llama.cpp adapter and DeepSeek-V4.1-Flash G4 recipes."""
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


class LlamaCppRegistryTests(unittest.TestCase):
    def test_deepseek_v41_flash_g4_recipes_and_pins(self) -> None:
        reg = registry.load(str(REPO / "recipes.json"))
        self.assertEqual(registry.validate(reg), [])

        coder_env = registry.launch_env(reg, "g4/deepseek-v41-flash-coder")
        self.assertEqual(coder_env["ENGINE"], "llamacpp")
        self.assertEqual(coder_env["ACCELERATOR"], "G4")
        self.assertEqual(coder_env["LLAMACPP_TAG"], "b12897")
        self.assertEqual(coder_env["LLAMACPP_SHARD_SUBDIR"], "IQ2_XXS")
        self.assertEqual(coder_env["LLAMACPP_SHM_SHARDS"], "")
        self.assertEqual(coder_env["LLAMACPP_MOE_CACHE_MIB"], "0")
        self.assertEqual(coder_env["LLAMACPP_DSPARK"], "1")
        self.assertEqual(coder_env["LLAMACPP_VISION"], "1")
        self.assertEqual(coder_env["LLAMACPP_CONTEXT"], "131072")
        self.assertEqual(coder_env["LLAMACPP_SLOTS"], "2")
        self.assertEqual(coder_env["LLAMACPP_MAX_PREDICT"], "16384")

        iq1m_env = registry.launch_env(reg, "g4/deepseek-v41-flash-iq1m")
        self.assertEqual(iq1m_env["ENGINE"], "llamacpp")
        self.assertEqual(iq1m_env["ACCELERATOR"], "G4")
        self.assertEqual(iq1m_env["LLAMACPP_SHARD_SUBDIR"], "")
        self.assertEqual(iq1m_env["LLAMACPP_SHM_SHARDS"], "00002,00003")
        self.assertEqual(iq1m_env["LLAMACPP_MIN_SHM_GIB"], "75")
        self.assertEqual(iq1m_env["LLAMACPP_MOE_CACHE_MIB"], "70000")
        self.assertEqual(iq1m_env["LLAMACPP_DSPARK"], "1")
        self.assertEqual(iq1m_env["LLAMACPP_VISION"], "0")
        self.assertEqual(iq1m_env["LLAMACPP_CONTEXT"], "65536")
        self.assertEqual(iq1m_env["LLAMACPP_SLOTS"], "2")
        self.assertEqual(iq1m_env["LLAMACPP_MAX_PREDICT"], "16384")

        # Both recipes now carry live Colab G4 measured decode/prefill/VRAM facts
        coder = registry.find(reg, "g4/deepseek-v41-flash-coder")
        self.assertEqual(coder["status"], "unmeasured")
        self.assertTrue(coder["facts"]["decode_tps"]["measured"])
        self.assertTrue(coder["facts"]["prefill_tps"]["measured"])
        self.assertTrue(coder["facts"]["vram_mib"]["measured"])
        self.assertTrue(coder["facts"]["weights"]["measured"])

        iq1m = registry.find(reg, "g4/deepseek-v41-flash-iq1m")
        self.assertEqual(iq1m["status"], "unmeasured")
        self.assertTrue(iq1m["facts"]["decode_tps"]["measured"])
        self.assertTrue(iq1m["facts"]["prefill_tps"]["measured"])
        self.assertTrue(iq1m["facts"]["vram_mib"]["measured"])
        self.assertTrue(iq1m["facts"]["weights"]["measured"])

        ds1214_env = registry.launch_env(reg, "g4/deepseek-v41-flash-1214-iq1m")
        self.assertEqual(ds1214_env["ENGINE"], "llamacpp")
        self.assertEqual(ds1214_env["ACCELERATOR"], "G4")
        self.assertEqual(ds1214_env["LLAMACPP_TAG"], "b13265")
        self.assertEqual(ds1214_env["LLAMACPP_SHARD_SUBDIR"], "AD-IQ1_M")
        self.assertEqual(ds1214_env["LLAMACPP_SHARD_COUNT"], "7")
        self.assertEqual(ds1214_env["LLAMACPP_ENGRAM_FILE"], "")
        self.assertEqual(ds1214_env["LLAMACPP_ENGRAM_SHARD"], "00003")
        self.assertEqual(ds1214_env["LLAMACPP_SHM_SHARDS"], "00004,00007")
        self.assertEqual(ds1214_env["LLAMACPP_MIN_SHM_GIB"], "62")
        self.assertEqual(ds1214_env["LLAMACPP_MOE_CACHE_MIB"], "66000")
        self.assertEqual(ds1214_env["LLAMACPP_DSPARK"], "1")
        self.assertEqual(ds1214_env["LLAMACPP_VISION"], "0")
        self.assertEqual(ds1214_env["LLAMACPP_CONTEXT"], "65536")
        self.assertEqual(ds1214_env["LLAMACPP_REASONING_EFFORT"], "low")

        ds1214 = registry.find(reg, "g4/deepseek-v41-flash-1214-iq1m")
        self.assertEqual(ds1214["status"], "unmeasured")
        self.assertTrue(ds1214["facts"]["decode_tps"]["measured"])
        self.assertTrue(ds1214["facts"]["prefill_tps"]["measured"])
        self.assertTrue(ds1214["facts"]["vram_mib"]["measured"])
        self.assertTrue(ds1214["facts"]["weights"]["measured"])

        gsq1214_env = registry.launch_env(reg, "g4/deepseek-v41-flash-1214-gsq-iq1m")
        self.assertEqual(gsq1214_env["ENGINE"], "llamacpp")
        self.assertEqual(gsq1214_env["ACCELERATOR"], "G4")
        self.assertEqual(gsq1214_env["LLAMACPP_TAG"], "b13265")
        self.assertEqual(gsq1214_env["LLAMACPP_SHARD_SUBDIR"], "IQ1_M")
        self.assertEqual(gsq1214_env["LLAMACPP_SHARD_COUNT"], "7")
        self.assertEqual(gsq1214_env["LLAMACPP_ENGRAM_FILE"], "")
        self.assertEqual(gsq1214_env["LLAMACPP_ENGRAM_SHARD"], "00003")
        self.assertEqual(gsq1214_env["LLAMACPP_SHM_SHARDS"], "00004,00005,00007")
        self.assertEqual(gsq1214_env["LLAMACPP_MIN_SHM_GIB"], "83")
        self.assertEqual(gsq1214_env["LLAMACPP_MIN_DISK_GIB"], "146")
        self.assertEqual(gsq1214_env["LLAMACPP_MOE_CACHE_MIB"], "70000")
        self.assertEqual(gsq1214_env["LLAMACPP_DSPARK"], "1")
        self.assertEqual(gsq1214_env["LLAMACPP_REASONING_EFFORT"], "low")

        gsq1214 = registry.find(reg, "g4/deepseek-v41-flash-1214-gsq-iq1m")
        self.assertEqual(gsq1214["status"], "unmeasured")
        self.assertFalse(gsq1214["facts"]["decode_tps"]["measured"])

    def test_validator_rejects_broken_llamacpp_entries(self) -> None:
        base = json.loads((REPO / "recipes.json").read_text(encoding="utf-8"))
        # Unpinned revision
        bad = copy.deepcopy(base)
        m = next(x for x in bad["models"] if x["id"] == "deepseek-v41-flash-coder")
        m["revision"] = "main"
        self.assertTrue(any("pinned 40-character commit" in p for p in registry.validate(bad)))

        # Bad SHA-256
        bad2 = copy.deepcopy(base)
        m2 = next(x for x in bad2["models"] if x["id"] == "deepseek-v41-flash-coder")
        m2["llamacpp"]["bin_sha256"] = "not-a-sha"
        self.assertTrue(any("llamacpp.bin_sha256" in p for p in registry.validate(bad2)))

        # Negative moe_cache_mib
        bad3 = copy.deepcopy(base)
        m3 = next(x for x in bad3["models"] if x["id"] == "deepseek-v41-flash-iq1m")
        m3["llamacpp"]["moe_cache_mib"] = -10
        self.assertTrue(any("llamacpp.moe_cache_mib" in p for p in registry.validate(bad3)))


@unittest.skipUnless(BASH, "a usable Bash executable is required for VM script checks")
class LlamaCppRuntimeTests(unittest.TestCase):
    def bash(self, script: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        return subprocess.run([BASH, "-c", script], cwd=ROOT, text=True,
                              capture_output=True, timeout=15, env=run_env)

    def test_llamacpp_script_parses_and_is_in_kit(self) -> None:
        r = self.bash("bash -n llamacpp.sh bootstrap.sh serve.sh")
        self.assertEqual(r.returncode, 0, r.stderr)
        import provision
        self.assertIn("llamacpp.sh", provision.KIT)

    def test_preflight_blocks_low_vram_and_low_disk_before_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "bin"
            fake_bin.mkdir()
            nvsmi = fake_bin / "nvidia-smi"
            nvsmi.write_text(
                "#!/usr/bin/env bash\n"
                "case \"$*\" in\n"
                "  *memory.total*) echo 40960 ;;\n"
                "  *driver_version*) echo 580.82 ;;\n"
                "  *) echo 'NVIDIA A100-SXM4-40GB' ;;\n"
                "esac\n",
                encoding="utf-8",
            )
            nvsmi.chmod(0o755)
            r = self.bash(
                "say() { echo \"$*\"; }; status() { :; }; source ./llamacpp.sh; llamacpp_preflight",
                env={
                    "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
                    "MODEL_REPO": "ISTA-DASLab/test",
                    "MODEL_REVISION": "0" * 40,
                    "MODEL_DIR": str(Path(tmp) / "m"),
                    "LLAMACPP_MIN_VRAM_GIB": "88",
                    "LLAMACPP_MIN_DISK_GIB": "182",
                },
            )
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("40 GiB VRAM; need >= 88 GiB", r.stdout)

    def test_start_uses_api_key_file_never_secret_in_argv_and_sets_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lc_dir = tmp_p / "llamacpp"
            lc_dir.mkdir()
            args_out = tmp_p / "captured_argv.json"
            fake_srv = lc_dir / "llama-server"
            fake_srv.write_text(
                f"#!{sys.executable}\n"
                f"import json, pathlib, sys\n"
                f"pathlib.Path({str(args_out)!r}).write_text(json.dumps(sys.argv))\n",
                encoding="utf-8",
            )
            fake_srv.chmod(0o755)

            model_dir = tmp_p / "model"
            model_dir.mkdir()
            shard1 = model_dir / "ds41-00001-of-00006.gguf"
            shard1.write_bytes(b"GGUF")
            dspark_dir = model_dir / "dspark"
            dspark_dir.mkdir()
            dspark_file = dspark_dir / "dspark-Q8_0.gguf"
            dspark_file.write_bytes(b"GGUF")
            mmproj = model_dir / "mmproj.gguf"
            mmproj.write_bytes(b"GGUF")

            secret = "sk-colabllm-supersecret999"
            key_file = tmp_p / "api-key.txt"
            key_file.write_text(secret, encoding="utf-8")
            log_file = tmp_p / "serve.log"

            r = self.bash(
                "say() { echo \"$*\"; }; status() { :; }; source ./llamacpp.sh; llamacpp_start; sleep 0.4",
                env={
                    "LLAMACPP_DIR": str(lc_dir),
                    "MODEL_DIR": str(model_dir),
                    "MODEL_ID": "deepseek-v4.1-flash-iq1m",
                    "PORT": "8090",
                    "KEY": secret,
                    "KEY_FILE": str(key_file),
                    "LOG": str(log_file),
                    "LLAMACPP_SHARD_PREFIX": "ds41",
                    "LLAMACPP_SHARD_COUNT": "6",
                    "LLAMACPP_CONTEXT": "65536",
                    "LLAMACPP_MOE_CACHE_MIB": "70000",
                    "LLAMACPP_DSPARK": "1",
                    "LLAMACPP_DSPARK_FILE": "dspark-Q8_0.gguf",
                    "LLAMACPP_DSPARK_N_MAX": "2",
                    "LLAMACPP_VISION": "1",
                    "LLAMACPP_MMPROJ_FILE": "mmproj.gguf",
                    "LLAMACPP_THREADS": "12",
                },
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertTrue(args_out.is_file(), log_file.read_text() if log_file.exists() else "no log")
            argv = json.loads(args_out.read_text(encoding="utf-8"))
            joined = " ".join(argv)
            # Rule 3: secret must NEVER appear on argv or in logs
            self.assertNotIn(secret, joined)
            self.assertNotIn(secret, r.stdout)
            self.assertNotIn(secret, log_file.read_text(encoding="utf-8"))
            self.assertIn("--api-key-file", argv)
            self.assertIn(str(key_file), argv)
            self.assertIn("-np", argv)
            self.assertEqual(argv[argv.index("-np") + 1], "2")
            self.assertIn("--slots", argv)
            self.assertIn("--kv-unified", argv)
            self.assertIn("-n", argv)
            self.assertEqual(argv[argv.index("-n") + 1], "16384")
            self.assertIn("--lazy-mode", argv)
            self.assertIn("-ot", argv)
            self.assertIn("_exps=CPU", argv)
            self.assertIn("--moe-cache-mib", argv)
            self.assertIn("70000", argv)
            self.assertIn("--spec-type", argv)
            self.assertIn("draft-dspark", argv)
            self.assertIn("--mmproj", argv)

    def test_weights_creates_shm_and_engram_symlinks_for_both_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            stub_pkg = tmp_p / "pylib"
            (stub_pkg / "huggingface_hub").mkdir(parents=True)
            (stub_pkg / "huggingface_hub" / "__init__.py").write_text(
                "import pathlib\n"
                "def snapshot_download(repo_id, revision, local_dir, allow_patterns=None, max_workers=8):\n"
                "    base = pathlib.Path(local_dir)\n"
                "    for pat in (allow_patterns or []):\n"
                "        p = base / pat\n"
                "        p.parent.mkdir(parents=True, exist_ok=True)\n"
                "        p.write_bytes(b'GGUF')\n"
                "    return str(base)\n",
                encoding="utf-8",
            )
            (stub_pkg / "hf_xet.py").write_text("", encoding="utf-8")

            # Case 1: IQ1_M flat layout with 2 shards split into fake /dev/shm + Engram shard 6 link
            m1 = tmp_p / "iq1m"
            shm_root = tmp_p / "fake_shm"
            r1 = self.bash(
                "say() { echo \"$*\"; }; status() { :; }; source ./llamacpp.sh; llamacpp_weights",
                env={
                    "PYTHONPATH": str(stub_pkg),
                    "MODEL_REPO": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF",
                    "MODEL_REVISION": "65d53bc8be65123e255ff02f3ded958b6dbf54fd",
                    "MODEL_DIR": str(m1),
                    "LLAMACPP_SHM_ROOT": str(shm_root),
                    "LLAMACPP_QUANT": "IQ1_M",
                    "LLAMACPP_SHARD_SUBDIR": "",
                    "LLAMACPP_SHARD_PREFIX": "ds41-IQ1_M",
                    "LLAMACPP_SHARD_COUNT": "6",
                    "LLAMACPP_ENGRAM_FILE": "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
                    "LLAMACPP_ENGRAM_SHARD": "00006",
                    "LLAMACPP_SHM_SHARDS": "00002,00003",
                    "LLAMACPP_DSPARK": "0",
                    "LLAMACPP_VISION": "0",
                },
            )
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            self.assertTrue((m1 / "ds41-IQ1_M-00002-of-00006.gguf").is_symlink())
            self.assertTrue((m1 / "ds41-IQ1_M-00003-of-00006.gguf").is_symlink())
            self.assertEqual(
                (m1 / "ds41-IQ1_M-00002-of-00006.gguf").resolve(),
                (shm_root / "iq1m" / "ds41-IQ1_M-00002-of-00006.gguf").resolve(),
            )
            self.assertTrue((m1 / "ds41-IQ1_M-00006-of-00006.gguf").is_symlink())
            self.assertEqual(
                (m1 / "ds41-IQ1_M-00006-of-00006.gguf").resolve(),
                (m1 / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf").resolve(),
            )

            # Case 2: Coder subdir layout (IQ2_XXS/) with no /dev/shm split + Engram relative link + mmproj
            m2 = tmp_p / "coder"
            r2 = self.bash(
                "say() { echo \"$*\"; }; status() { :; }; source ./llamacpp.sh; llamacpp_weights",
                env={
                    "PYTHONPATH": str(stub_pkg),
                    "MODEL_REPO": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF",
                    "MODEL_REVISION": "54229d38d588a66d1c6cff08af7b281b9326c656",
                    "MODEL_DIR": str(m2),
                    "LLAMACPP_SHM_ROOT": str(shm_root),
                    "LLAMACPP_QUANT": "IQ2_XXS",
                    "LLAMACPP_SHARD_SUBDIR": "IQ2_XXS",
                    "LLAMACPP_SHARD_PREFIX": "ds41-Coder",
                    "LLAMACPP_SHARD_COUNT": "6",
                    "LLAMACPP_ENGRAM_FILE": "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf",
                    "LLAMACPP_ENGRAM_SHARD": "00006",
                    "LLAMACPP_SHM_SHARDS": "",
                    "LLAMACPP_DSPARK": "0",
                    "LLAMACPP_VISION": "1",
                    "LLAMACPP_MMPROJ_FILE": "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf",
                },
            )
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            eng_link = m2 / "IQ2_XXS" / "ds41-Coder-00006-of-00006.gguf"
            self.assertTrue(eng_link.is_symlink())
            self.assertEqual(os.readlink(eng_link), "../DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf")
            self.assertTrue((m2 / "mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf").is_file())

            # Case 3: Inline-Engram subdir layout (AtomicChat / Unsloth style: no separate engram_file)
            m3 = tmp_p / "inline_engram"
            r3 = self.bash(
                "say() { echo \"$*\"; }; status() { :; }; source ./llamacpp.sh; llamacpp_weights; "
                "echo \"ENGRAM_PATH=$(llamacpp_engram_path)\"",
                env={
                    "PYTHONPATH": str(stub_pkg),
                    "MODEL_REPO": "unsloth/DeepSeek-V4.1-Flash-1214-GGUF",
                    "MODEL_REVISION": "62aec8c02a010000000000000000000000000000",
                    "MODEL_DIR": str(m3),
                    "LLAMACPP_SHM_ROOT": str(shm_root),
                    "LLAMACPP_QUANT": "UD-IQ1_S",
                    "LLAMACPP_SHARD_SUBDIR": "UD-IQ1_S",
                    "LLAMACPP_SHARD_PREFIX": "DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
                    "LLAMACPP_SHARD_COUNT": "5",
                    "LLAMACPP_ENGRAM_FILE": "",
                    "LLAMACPP_ENGRAM_SHARD": "00005",
                    "LLAMACPP_SHM_SHARDS": "00002,00003",
                    "LLAMACPP_DSPARK": "0",
                    "LLAMACPP_VISION": "0",
                },
            )
            self.assertEqual(r3.returncode, 0, r3.stderr + r3.stdout)
            eng_inline = m3 / "UD-IQ1_S" / "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00005-of-00005.gguf"
            self.assertTrue(eng_inline.is_file() and not eng_inline.is_symlink())
            self.assertTrue((m3 / "UD-IQ1_S" / "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00005.gguf").is_symlink())
            self.assertIn(f"ENGRAM_PATH={eng_inline}", r3.stdout)
            self.assertFalse((shm_root / "inline_engram" / ".xet-cache").exists())

            # Verify octal-looking shard indices (00008/00009) resolve safely in base-10
            r4 = self.bash(
                "source ./llamacpp.sh; llamacpp_engram_path",
                env={
                    "MODEL_DIR": str(m3),
                    "LLAMACPP_SHARD_SUBDIR": "AD-IQ1_M",
                    "LLAMACPP_SHARD_PREFIX": "ds41-1214",
                    "LLAMACPP_SHARD_COUNT": "00010",
                    "LLAMACPP_ENGRAM_FILE": "",
                    "LLAMACPP_ENGRAM_SHARD": "00008",
                },
            )
            self.assertEqual(r4.returncode, 0, r4.stderr + r4.stdout)
            self.assertEqual(
                r4.stdout.strip(),
                str(m3 / "AD-IQ1_M" / "ds41-1214-00008-of-00010.gguf"),
            )

    def test_stop_active_servers_escalates_to_sigkill_in_bootstrap_and_serve(self) -> None:
        # Both bootstrap.sh (flush) and serve.sh (restart) must escalate SIGTERM -> SIGKILL
        # so a hung llama-server cannot retain VRAM or unlinked disk blocks.
        for script_name in ("bootstrap.sh", "serve.sh"):
            src = (ROOT / script_name).read_text(encoding="utf-8")
            start = src.index("stop_active_servers() {")
            end = src.index("\n}\n", start) + 3
            fn_src = src[start:end]
            self.assertIn("kill -TERM", fn_src, script_name)
            self.assertIn("kill -KILL", fn_src, script_name)
            # Launch a dummy process whose cmdline matches 'llama-server' and ignores SIGTERM
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
                    "--dummy-llama-server-sigterm-test",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                r = self.bash(
                    f"say() {{ echo \"$*\"; }};\n{fn_src}\nSTOP_TERM_WAIT=1 STOP_KILL_WAIT=5 stop_active_servers",
                )
                self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
                self.assertIn("escalating to SIGKILL", r.stdout, script_name)
                rc = proc.wait(timeout=3)
                self.assertEqual(rc, -9, f"{script_name} did not SIGKILL hung process: rc={rc}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3)


if __name__ == "__main__":
    unittest.main()
