#!/usr/bin/env python3
"""The recipe registry (recipes.json): which GPU runs which model, and how.

A recipe is a GPU from `gpus`, a model from `models`, and the launch settings for
the pair. Everything that starts a box reads it from here -- scripts/up.sh
(`RECIPE=<id> bash scripts/up.sh`) and the frontend's list of cards -- so a new
pairing is a new entry in recipes.json, not a new script.

Every number carries its evidence: `facts[<name>] = {"v": ..., "measured": bool,
"src": "..."}`, and a recipe's `status` says how far it has been taken:

    verified     run end to end on that card; its numbers are measured
    unmeasured   runnable launch path exists, but the full recipe is not end-to-end verified;
                 individual model-only facts may still be measured
    placeholder  listed so the choice is visible; refused until it is written

    python3 scripts/recipe.py list
    python3 scripts/recipe.py show  a100-80g/qwen38-fn
    python3 scripts/recipe.py env   a100-80g/qwen38-fn    # what up.sh evals
    python3 scripts/recipe.py vmenv a100-80g/qwen38-fn    # the file the VM sources
    python3 scripts/recipe.py check                       # validate recipes.json

`env` prints `[ -n "${VAR+x}" ] || VAR=value; export VAR`, so a variable already
set by the caller wins: `CACHE_SIZE=262144 bash scripts/up.sh` still overrides the
recipe for one run. `vmenv` then writes the effective values, overrides included.

Exit codes: 0 ok | 2 unknown recipe or a broken registry | 3 placeholder (not runnable)
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.environ.get("RECIPES_FILE") or os.path.join(HERE, os.pardir, "recipes.json")
STATUSES = ("verified", "unmeasured", "placeholder")
# what serves the model on the box: our ExLlamaV3 API, Strata, Project Maya, vLLM, SGLang, Infernix, NInfer, or llama.cpp
ENGINES = ("exl3", "strata", "maya", "vllm", "sglang", "infernix", "ninfer", "llamacpp")
DEFAULT = "a100-40g/qwen38-27b"
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
# What the VM keeps besides the recipe's own keys, when the caller sets them: they are
# read by bootstrap.sh, serve.sh and api_server.py, and a setting that stops at the
# laptop (`THINKING_DEFAULT=1 bash scripts/up.sh`) silently does nothing.
VM_EXTRA = ("RUNTIME", "PORT", "TUNNEL_TOKEN", "PUBLIC_URL", "THINKING_DEFAULT",
            "MAX_NEW_TOKENS", "IMAGE_URLS", "MAX_IMAGE_BYTES", "MAX_IMAGES",
            "HF_HUB_DISABLE_XET")


def load(path: str = REGISTRY) -> dict:
    with open(path, encoding="utf-8") as fh:
        reg = json.load(fh)
    problems = validate(reg)
    if problems:
        raise ValueError("%s: %s" % (os.path.basename(path), "; ".join(problems)))
    return reg


def validate(reg: dict) -> list:
    """Everything a launch depends on, checked before anything is billed."""
    out = []
    gpus = {g.get("id"): g for g in reg.get("gpus") or []}
    models = {m.get("id"): m for m in reg.get("models") or []}
    for g in gpus.values():
        for k in ("card", "accelerator", "shape", "vram_gb", "min_vram_gib", "cu_per_hour"):
            if g.get(k) in (None, ""):
                out.append("gpu %s: no %s" % (g.get("id"), k))
        if g.get("shape") not in ("hm", "st"):
            out.append("gpu %s: shape must be hm or st" % g.get("id"))
        if g.get("variant", "GPU") not in ("GPU", "TPU"):
            out.append("gpu %s: variant must be GPU or TPU" % g.get("id"))
    dirs = {}
    for m in models.values():
        for k in ("name", "repo", "revision", "dir", "served_id"):
            if not m.get(k):
                out.append("model %s: no %s" % (m.get("id"), k))
        # the recipe menu shows "<name> · <short>": a few words, or it overflows the card
        if len(m.get("short") or "") > 24:
            out.append("model %s: short is over 24 characters" % m.get("id"))
        if m.get("engine", "exl3") not in ENGINES:
            out.append("model %s: engine must be one of %s" % (m.get("id"), "/".join(ENGINES)))
        if "uncensored" in m and not isinstance(m["uncensored"], bool):
            out.append("model %s: uncensored must be boolean" % m.get("id"))
        if m.get("engine") == "strata":
            # Pin Strata source builds separately from the legacy prebuilt path. The
            # default prebuilt recipes still require both their release URL and SHA-256.
            s = m.get("strata") or {}
            if "build" in s and not isinstance(s["build"], bool):
                out.append("model %s: strata.build must be boolean" % m.get("id"))
            source_build = s.get("build", False) is True
            cuda_pattern = r"^(?:auto|1[23])$" if source_build else r"1[23]$"
            required = [("repo", r"https://github\.com/[\w.-]+/[\w.-]+$"),
                        ("commit", r"[0-9a-f]{40}$"), ("cuda", cuda_pattern),
                        ("quant", r"[A-Z0-9_]+$")]
            if source_build:
                if s.get("release") or s.get("sha256"):
                    out.append("model %s: source-built strata must not specify release or sha256" % m.get("id"))
            else:
                required += [("release", r"https://\S+/$"), ("sha256", r"[0-9a-f]{64}$")]
            for k, pat in required:
                if not re.match(pat, str(s.get(k, ""))):
                    out.append("model %s: strata.%s missing or malformed" % (m.get("id"), k))
        if m.get("engine") == "maya":
            maya = m.get("maya") or {}
            mode = maya.get("mode", "gguf")
            if mode not in ("gguf", "exl3"):
                out.append("model %s: maya.mode must be gguf or exl3" % m.get("id"))
            required = {
                "repo": r"https://github\.com/[\w.-]+/[\w.-]+\.git$",
                "commit": r"[0-9a-f]{40}$",
                "model": r"Maya-(?:S|M|L)$" if mode == "gguf" else r"[A-Za-z0-9._-]+$",
                "data_dir": r"/[^\s]+$",
                "model_dir": r"/[^\s]+$",
            }
            for key, pattern in required.items():
                if not re.fullmatch(pattern, str(maya.get(key, ""))):
                    out.append("model %s: maya.%s missing or malformed" % (m.get("id"), key))
            if maya.get("model_dir") != m.get("dir"):
                out.append("model %s: maya.model_dir must match dir" % m.get("id"))
            if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
                out.append("model %s: Maya model revision must be a pinned 40-character commit" % m.get("id"))
            if mode == "exl3":
                for key, pattern in (
                    ("cuda_arch", r"[0-9]{2,3}$"),
                    ("kv", r"(?:k8v4|int8|fp16)$"),
                    ("dflash_repo", r"[\w.-]+/[\w.-]+$"),
                    ("dflash_revision", r"[0-9a-f]{40}$"),
                    ("dflash_file", r"[\w.-]+\.gguf$"),
                    ("dflash_sha256", r"[0-9a-f]{64}$"),
                ):
                    if not re.fullmatch(pattern, str(maya.get(key, ""))):
                        out.append("model %s: maya.%s missing or malformed" % (m.get("id"), key))
                spec_p = maya.get("spec_min_p")
                if isinstance(spec_p, bool) or not isinstance(spec_p, (int, float)) or not (0.0 < float(spec_p) <= 1.0):
                    out.append("model %s: maya.spec_min_p must be in (0, 1]" % m.get("id"))
                if "ram_resident" in maya and not isinstance(maya["ram_resident"], bool):
                    out.append("model %s: maya.ram_resident must be boolean" % m.get("id"))
            native_ctx = m.get("native_ctx")
            if isinstance(native_ctx, bool) or not isinstance(native_ctx, int) or native_ctx <= 0:
                out.append("model %s: native_ctx must be a positive integer" % m.get("id"))
            context = maya.get("context")
            if (isinstance(context, bool) or not isinstance(context, int) or context < 4096
                    or isinstance(native_ctx, bool) or not isinstance(native_ctx, int)
                    or native_ctx <= 0 or context > native_ctx):
                out.append("model %s: maya.context must be an integer from 4096 through native_ctx" % m.get("id"))
            reserve_mb = maya.get("reserve_mb")
            if isinstance(reserve_mb, bool) or not isinstance(reserve_mb, int) or reserve_mb <= 0:
                out.append("model %s: maya.reserve_mb must be a positive integer" % m.get("id"))
            for key in ("min_disk_gib", "min_vram_gib"):
                if not isinstance(maya.get(key), int) or maya[key] <= 0:
                    out.append("model %s: maya.%s must be a positive integer" % (m.get("id"), key))
            if not isinstance(maya.get("gpu"), int) or maya["gpu"] < 0:
                out.append("model %s: maya.gpu must be a non-negative integer index" % m.get("id"))
            if not isinstance(maya.get("vision"), bool) or maya.get("vision") is not False or m.get("vision") is not False:
                out.append("model %s: Maya currently requires text-only vision=false" % m.get("id"))
        if m.get("engine") == "vllm":
            if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
                out.append("model %s: vLLM model revision must be a pinned 40-character commit" % m.get("id"))
            v = m.get("vllm") or {}
            if not isinstance(v, dict):
                out.append("model %s: vllm config must be a JSON object" % m.get("id"))
            else:
                if "max_model_len" in v and (isinstance(v["max_model_len"], bool) or not isinstance(v["max_model_len"], int) or v["max_model_len"] < 4096):
                    out.append("model %s: vllm.max_model_len must be an integer >= 4096" % m.get("id"))
                if "gpu_memory_utilization" in v and (isinstance(v["gpu_memory_utilization"], bool) or not isinstance(v["gpu_memory_utilization"], (int, float)) or not (0.2 <= float(v["gpu_memory_utilization"]) <= 0.98)):
                    out.append("model %s: vllm.gpu_memory_utilization must be between 0.2 and 0.98" % m.get("id"))
                if "extra_index_url" in v and not re.fullmatch(r"https://\S+", str(v.get("extra_index_url") or "")):
                    out.append("model %s: vllm.extra_index_url must be an https:// URL" % m.get("id"))
                if "prerelease" in v and not isinstance(v["prerelease"], bool):
                    out.append("model %s: vllm.prerelease must be boolean" % m.get("id"))
                if "venv" in v and not re.fullmatch(r"/[^\s]+", str(v.get("venv") or "")):
                    out.append("model %s: vllm.venv must be an absolute path" % m.get("id"))
        if m.get("engine") == "sglang":
            if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
                out.append("model %s: SGLang model revision must be a pinned 40-character commit" % m.get("id"))
            sg = m.get("sglang") or {}
            if not isinstance(sg, dict):
                out.append("model %s: sglang config must be a JSON object" % m.get("id"))
            else:
                if "context" in sg and (isinstance(sg["context"], bool) or not isinstance(sg["context"], int) or sg["context"] < 4096):
                    out.append("model %s: sglang.context must be an integer >= 4096" % m.get("id"))
                if "mem_fraction" in sg and (isinstance(sg["mem_fraction"], bool) or not isinstance(sg["mem_fraction"], (int, float)) or not (0.2 <= float(sg["mem_fraction"]) <= 0.98)):
                    out.append("model %s: sglang.mem_fraction must be between 0.2 and 0.98" % m.get("id"))
                if "repo" in sg and not re.fullmatch(r"https://\S+", str(sg.get("repo") or "")):
                    out.append("model %s: sglang.repo must be an https:// URL" % m.get("id"))
                if "commit" in sg and not re.fullmatch(r"[0-9a-f]{40}", str(sg.get("commit") or "")):
                    out.append("model %s: sglang.commit must be a pinned 40-character SHA" % m.get("id"))
                if "extra_index_url" in sg and not re.fullmatch(r"https://\S+", str(sg.get("extra_index_url") or "")):
                    out.append("model %s: sglang.extra_index_url must be an https:// URL" % m.get("id"))
                if "prerelease" in sg and not isinstance(sg["prerelease"], bool):
                    out.append("model %s: sglang.prerelease must be boolean" % m.get("id"))
                if "venv" in sg and not re.fullmatch(r"/[^\s]+", str(sg.get("venv") or "")):
                    out.append("model %s: sglang.venv must be an absolute path" % m.get("id"))
        if m.get("engine") == "infernix":
            if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
                out.append("model %s: Infernix model revision must be a pinned 40-character commit" % m.get("id"))
            ix = m.get("infernix") or {}
            if not isinstance(ix, dict):
                out.append("model %s: infernix config must be a JSON object" % m.get("id"))
            else:
                if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+(?:\.git)?", str(ix.get("repo") or "")):
                    out.append("model %s: infernix.repo missing or malformed" % m.get("id"))
                if not re.fullmatch(r"[0-9a-f]{40}", str(ix.get("commit") or "")):
                    out.append("model %s: infernix.commit must be a pinned 40-character SHA" % m.get("id"))
                if not re.fullmatch(r"[\w./-]+\.infernix", str(ix.get("model_file") or "")):
                    out.append("model %s: infernix.model_file must be a .infernix filename" % m.get("id"))
                if ix.get("ngram_file") and not re.fullmatch(r"[\w./-]+\.ngram", str(ix.get("ngram_file") or "")):
                    out.append("model %s: infernix.ngram_file must be a .ngram filename" % m.get("id"))
                if "cuda_arch" in ix and not re.fullmatch(r"[0-9]{2,3}[a-z]?", str(ix.get("cuda_arch") or "")):
                    out.append("model %s: infernix.cuda_arch malformed" % m.get("id"))
                if "concurrency" in ix and (isinstance(ix["concurrency"], bool) or not isinstance(ix["concurrency"], int) or ix["concurrency"] <= 0):
                    out.append("model %s: infernix.concurrency must be a positive integer" % m.get("id"))
                if "context" in ix:
                    ctx = ix["context"]
                    if ctx != "auto" and (isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 4096):
                        out.append("model %s: infernix.context must be 'auto' or an integer >= 4096" % m.get("id"))
                for bkey in ("lm_head_draft", "preserve_thinking"):
                    if bkey in ix and not isinstance(ix[bkey], bool):
                        out.append("model %s: infernix.%s must be boolean" % (m.get("id"), bkey))
        if m.get("engine") == "ninfer":
            if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
                out.append("model %s: NInfer model revision must be a pinned 40-character commit" % m.get("id"))
            nf = m.get("ninfer") or {}
            if not isinstance(nf, dict):
                out.append("model %s: ninfer config must be a JSON object" % m.get("id"))
            else:
                if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+(?:\.git)?", str(nf.get("repo") or "")):
                    out.append("model %s: ninfer.repo missing or malformed" % m.get("id"))
                if not re.fullmatch(r"[0-9a-f]{40}", str(nf.get("commit") or "")):
                    out.append("model %s: ninfer.commit must be a pinned 40-character SHA" % m.get("id"))
                if nf.get("bin_url") or nf.get("bin_sha256"):
                    if not re.fullmatch(r"https://\S+", str(nf.get("bin_url") or "")):
                        out.append("model %s: ninfer.bin_url malformed" % m.get("id"))
                    if not re.fullmatch(r"[0-9a-f]{64}", str(nf.get("bin_sha256") or "")):
                        out.append("model %s: ninfer.bin_sha256 malformed" % m.get("id"))
                if not re.fullmatch(r"[\w./-]+\.ninfer", str(nf.get("model_file") or "")):
                    out.append("model %s: ninfer.model_file must be a .ninfer filename" % m.get("id"))
                if nf.get("ngram_file") and not re.fullmatch(r"[\w./-]+\.ninfer", str(nf.get("ngram_file") or "")):
                    out.append("model %s: ninfer.ngram_file must be a .ninfer filename" % m.get("id"))
                if "cuda_arch" in nf and not re.fullmatch(r"[0-9]{2,3}[a-z]?", str(nf.get("cuda_arch") or "")):
                    out.append("model %s: ninfer.cuda_arch malformed" % m.get("id"))
                for ikey in ("concurrency", "min_disk_gib", "min_vram_gib"):
                    if ikey in nf and (isinstance(nf[ikey], bool) or not isinstance(nf[ikey], int) or nf[ikey] <= 0):
                        out.append("model %s: ninfer.%s must be a positive integer" % (m.get("id"), ikey))
                if "min_shm_gib" in nf and (isinstance(nf["min_shm_gib"], bool) or not isinstance(nf["min_shm_gib"], int) or nf["min_shm_gib"] < 0):
                    out.append("model %s: ninfer.min_shm_gib must be a non-negative integer" % m.get("id"))
                if "context" in nf:
                    ctx = nf["context"]
                    native_ctx = m.get("native_ctx")
                    if (isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 4096
                            or (isinstance(native_ctx, int) and native_ctx > 0 and ctx > native_ctx)):
                        out.append("model %s: ninfer.context must be an integer from 4096 through native_ctx" % m.get("id"))
        if m.get("engine") == "llamacpp":
            if not re.fullmatch(r"[0-9a-f]{40}", str(m.get("revision", ""))):
                out.append("model %s: llamacpp model revision must be a pinned 40-character commit" % m.get("id"))
            lc = m.get("llamacpp") or {}
            if not isinstance(lc, dict):
                out.append("model %s: llamacpp config must be a JSON object" % m.get("id"))
            else:
                for key, pat in (
                    ("tag", r"b[0-9]+$"),
                    ("bin_url", r"https://\S+\.tar\.gz$"),
                    ("bin_sha256", r"[0-9a-f]{64}$"),
                    ("cudart_url", r"https://\S+\.tar\.gz$"),
                    ("cudart_sha256", r"[0-9a-f]{64}$"),
                    ("quant", r"[A-Za-z0-9_.-]+$"),
                    ("shard_prefix", r"[A-Za-z0-9_.-]+$"),
                ):
                    if not re.fullmatch(pat, str(lc.get(key, ""))):
                        out.append("model %s: llamacpp.%s missing or malformed" % (m.get("id"), key))
                for key in ("shard_count", "min_disk_gib", "min_vram_gib"):
                    val = lc.get(key)
                    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                        out.append("model %s: llamacpp.%s must be a positive integer" % (m.get("id"), key))
                native_ctx = m.get("native_ctx")
                ctx = lc.get("context")
                if (isinstance(native_ctx, bool) or not isinstance(native_ctx, int) or native_ctx <= 0
                        or isinstance(ctx, bool) or not isinstance(ctx, int)
                        or ctx < 4096 or ctx > native_ctx):
                    out.append("model %s: llamacpp.context must be an integer from 4096 through native_ctx" % m.get("id"))
                if "moe_cache_mib" in lc:
                    mc = lc["moe_cache_mib"]
                    if isinstance(mc, bool) or not isinstance(mc, int) or mc < 0:
                        out.append("model %s: llamacpp.moe_cache_mib must be a non-negative integer" % m.get("id"))
                if "min_shm_gib" in lc:
                    ms = lc["min_shm_gib"]
                    if isinstance(ms, bool) or not isinstance(ms, int) or ms < 0:
                        out.append("model %s: llamacpp.min_shm_gib must be a non-negative integer" % m.get("id"))
                if lc.get("dspark_repo") or lc.get("dspark_file"):
                    for key, pat in (
                        ("dspark_repo", r"[\w.-]+/[\w.-]+$"),
                        ("dspark_revision", r"[0-9a-f]{40}$"),
                        ("dspark_file", r"[\w./-]+\.gguf$"),
                        ("dspark_sha256", r"[0-9a-f]{64}$"),
                    ):
                        if not re.fullmatch(pat, str(lc.get(key, ""))):
                            out.append("model %s: llamacpp.%s missing or malformed" % (m.get("id"), key))
        # bootstrap.sh keeps one pack per directory (its .colabllm-revision marker)
        if m.get("dir") in dirs:
            out.append("models %s and %s share %s" % (dirs[m["dir"]], m.get("id"), m["dir"]))
        dirs.setdefault(m.get("dir"), m.get("id"))
        for k, f in (m.get("facts") or {}).items():
            if not isinstance(f, dict) or "measured" not in f:
                out.append("model %s: fact %s needs {v, measured, src}" % (m.get("id"), k))
    seen = set()
    for r in reg.get("recipes") or []:
        rid = r.get("id")
        if not rid or rid in seen:
            out.append("recipe id missing or repeated: %r" % rid)
        seen.add(rid)
        if r.get("gpu") not in gpus:
            out.append("%s: unknown gpu %r" % (rid, r.get("gpu")))
        if r.get("model") not in models:
            out.append("%s: unknown model %r" % (rid, r.get("model")))
        if r.get("status") not in STATUSES:
            out.append("%s: status must be one of %s" % (rid, "/".join(STATUSES)))
        for k, v in (r.get("env") or {}).items():
            if not ENV_NAME.match(k) or isinstance(v, bool) or not isinstance(v, (int, float, str)):
                out.append("%s: env %s must be an UPPER_CASE name with a scalar value" % (rid, k))
        for k, f in (r.get("facts") or {}).items():
            if not isinstance(f, dict) or "measured" not in f:
                out.append("%s: fact %s needs {v, measured, src}" % (rid, k))
    if not reg.get("recipes"):
        out.append("no recipes")
    return out


def _index(reg: dict):
    return ({g["id"]: g for g in reg["gpus"]}, {m["id"]: m for m in reg["models"]},
            {r["id"]: r for r in reg["recipes"]})


def find(reg: dict, rid: str) -> dict:
    recipes = _index(reg)[2]
    if rid not in recipes:
        raise KeyError("no recipe %r (have: %s)" % (rid, ", ".join(sorted(recipes))))
    return recipes[rid]


def launch_env(reg: dict, rid: str) -> dict:
    """Everything a box needs for this recipe, as environment variables: where the
    card comes from (restore.py), what to download (bootstrap.sh), how to load it
    (serve.sh -> api_server.py)."""
    gpus, models, _ = _index(reg)
    r = find(reg, rid)
    g, m = gpus[r["gpu"]], models[r["model"]]
    variant = g.get("variant", "GPU")
    env = {
        "RECIPE": r["id"],
        "VARIANT": variant,
        "ACCELERATOR": g["accelerator"], "SHAPE": g["shape"], "MIN_VRAM_GIB": g["min_vram_gib"],
        "MODEL_REPO": m["repo"], "MODEL_REVISION": m["revision"], "MODEL_DIR": m["dir"],
        "MODEL_ID": m["served_id"],
        "MTP": 1 if m.get("mtp") else 0, "NGRAM": 1 if m.get("ngram") else 0,
        "ENGINE": m.get("engine", "exl3"),
    }
    if m.get("engine") == "strata":
        s = m["strata"]
        env.update({"STRATA_REPO": s["repo"], "STRATA_COMMIT": s["commit"],
                    "STRATA_PREBUILT_URL": s.get("release", ""), "STRATA_SHA256": s.get("sha256", ""),
                    "STRATA_CUDA": s["cuda"], "STRATA_MODEL": s["quant"],
                    "STRATA_BUILD": "1" if s.get("build", False) else "0",
                    "STRATA_DIR": s.get("dir", "/content/strata"),
                    # the image encoder on the card (a recipe's env can say cpu)
                    "STRATA_VISION": "gpu" if m.get("vision") else "none"})
    elif m.get("engine") == "maya":
        maya = m["maya"]
        env.update({
            "MAYA_REPO": maya["repo"], "MAYA_COMMIT": maya["commit"],
            "MAYA_MODEL": maya["model"], "MAYA_MODEL_REPO": m["repo"],
            "MAYA_MODEL_REVISION": m["revision"], "MAYA_CONTEXT": maya["context"],
            "MAYA_GPU": maya["gpu"], "MAYA_DATA_DIR": maya["data_dir"],
            "MAYA_MODEL_DIR": maya["model_dir"], "MAYA_MIN_DISK_GIB": maya["min_disk_gib"],
            "MAYA_MIN_VRAM_GIB": maya["min_vram_gib"],
            "MAYA_RESERVE_MB": maya["reserve_mb"],
            "MAYA_VISION": 1 if maya["vision"] else 0,
        })
        if maya.get("mode") == "exl3":
            env.update({
                "MAYA_MODE": "exl3",
                "MAYA_CUDA_ARCH": maya["cuda_arch"],
                "MAYA_KV": maya["kv"],
                "MAYA_SPEC_MIN_P": maya["spec_min_p"],
                "MAYA_RAM_RESIDENT": 1 if maya.get("ram_resident", True) else 0,
                "MAYA_DFLASH_REPO": maya["dflash_repo"],
                "MAYA_DFLASH_REVISION": maya["dflash_revision"],
                "MAYA_DFLASH_FILE": maya["dflash_file"],
                "MAYA_DFLASH_SHA256": maya["dflash_sha256"],
            })
    elif m.get("engine") == "vllm":
        v = m.get("vllm") or {}
        if v.get("pkg"):
            env["VLLM_PKG"] = v["pkg"]
        if v.get("extra_index_url"):
            env["VLLM_EXTRA_INDEX_URL"] = v["extra_index_url"]
        if v.get("prerelease"):
            env["VLLM_PRE"] = 1
        if v.get("venv"):
            env["VLLM_VENV"] = v["venv"]
        if v.get("device"):
            env["VLLM_DEVICE"] = v["device"]
        elif variant == "TPU":
            env["VLLM_DEVICE"] = "tpu"
        if v.get("dtype"):
            env["VLLM_DTYPE"] = v["dtype"]
        if v.get("tensor_parallel_size"):
            env["VLLM_TP_SIZE"] = v["tensor_parallel_size"]
        if v.get("attention_backend"):
            env["VLLM_ATTENTION_BACKEND"] = v["attention_backend"]
        if v.get("max_model_len"):
            env["VLLM_MAX_LEN"] = v["max_model_len"]
        if v.get("gpu_memory_utilization") is not None:
            env["VLLM_GPU_UTIL"] = v["gpu_memory_utilization"]
        if v.get("kv_cache_dtype"):
            env["VLLM_KV_DTYPE"] = v["kv_cache_dtype"]
        if v.get("max_num_seqs"):
            env["VLLM_MAX_SEQS"] = v["max_num_seqs"]
        if v.get("max_num_batched_tokens"):
            env["VLLM_MAX_BATCHED_TOKENS"] = v["max_num_batched_tokens"]
        if "prefix_caching" in v:
            env["VLLM_PREFIX_CACHE"] = 1 if v["prefix_caching"] else 0
        if v.get("tool_call_parser"):
            env["VLLM_TOOL_PARSER"] = v["tool_call_parser"]
        if v.get("reasoning_parser"):
            env["VLLM_REASONING_PARSER"] = v["reasoning_parser"]
        if v.get("trust_remote_code"):
            env["VLLM_TRUST_REMOTE_CODE"] = 1
        if v.get("extra_args"):
            env["VLLM_EXTRA_ARGS"] = v["extra_args"]
        env["VISION"] = 1 if m.get("vision") else 0
    elif m.get("engine") == "sglang":
        sg = m.get("sglang") or {}
        if sg.get("pkg"):
            env["SGLANG_PKG"] = sg["pkg"]
        if sg.get("extra_index_url"):
            env["SGLANG_EXTRA_INDEX_URL"] = sg["extra_index_url"]
        if sg.get("prerelease"):
            env["SGLANG_PRE"] = 1
        if sg.get("repo"):
            env["SGLANG_REPO"] = sg["repo"]
        if sg.get("ref"):
            env["SGLANG_REF"] = sg["ref"]
        if sg.get("commit"):
            env["SGLANG_COMMIT"] = sg["commit"]
        if sg.get("venv"):
            env["SGLANG_VENV"] = sg["venv"]
        if sg.get("tensor_parallel_size"):
            env["SGLANG_TP_SIZE"] = sg["tensor_parallel_size"]
        if sg.get("context"):
            env["SGLANG_CONTEXT"] = sg["context"]
        if sg.get("mem_fraction") is not None:
            env["SGLANG_MEM_FRACTION"] = sg["mem_fraction"]
        if sg.get("chunked_prefill_size"):
            env["SGLANG_CHUNKED_PREFILL"] = sg["chunked_prefill_size"]
        if sg.get("kv_cache_dtype"):
            env["SGLANG_KV_DTYPE"] = sg["kv_cache_dtype"]
        if sg.get("max_running_requests"):
            env["SGLANG_MAX_RUNNING"] = sg["max_running_requests"]
        if sg.get("tool_call_parser"):
            env["SGLANG_TOOL_PARSER"] = sg["tool_call_parser"]
        if sg.get("reasoning_parser"):
            env["SGLANG_REASONING_PARSER"] = sg["reasoning_parser"]
        if sg.get("trust_remote_code"):
            env["SGLANG_TRUST_REMOTE_CODE"] = 1
        if sg.get("extra_args"):
            env["SGLANG_EXTRA_ARGS"] = sg["extra_args"]
        env["VISION"] = 1 if m.get("vision") else 0
    elif m.get("engine") == "infernix":
        ix = m.get("infernix") or {}
        env.update({
            "INFERNIX_REPO": ix["repo"],
            "INFERNIX_COMMIT": ix["commit"],
            "INFERNIX_CUDA_ARCH": ix.get("cuda_arch", "120a"),
            "INFERNIX_MODEL_FILE": ix["model_file"],
            "INFERNIX_NGRAM_FILE": ix.get("ngram_file", ""),
            "INFERNIX_NGRAM_RESIDENCY": ix.get("ngram_residency", "ram"),
            "INFERNIX_CONTEXT": ix.get("context", "auto"),
            "INFERNIX_CONCURRENCY": ix.get("concurrency", 2),
            "INFERNIX_KV_DTYPE": ix.get("kv_dtype", "int8"),
            "INFERNIX_SPEC": ix.get("spec", "dflash2"),
            "INFERNIX_DRAFT_TOKENS": ix.get("draft_tokens", "auto"),
            "INFERNIX_LM_HEAD_DRAFT": 1 if ix.get("lm_head_draft", True) else 0,
            "INFERNIX_VISION": 1 if m.get("vision") else 0,
            "INFERNIX_PRESERVE_THINKING": 1 if ix.get("preserve_thinking", True) else 0,
            "VISION": 1 if m.get("vision") else 0,
        })
        if ix.get("extra_args"):
            env["INFERNIX_EXTRA_ARGS"] = ix["extra_args"]
    elif m.get("engine") == "ninfer":
        nf = m.get("ninfer") or {}
        env.update({
            "NINFER_REPO": nf["repo"],
            "NINFER_COMMIT": nf["commit"],
            "NINFER_TAG": nf.get("tag", ""),
            "NINFER_BIN_URL": nf.get("bin_url", ""),
            "NINFER_BIN_SHA256": nf.get("bin_sha256", ""),
            "NINFER_CUDA_ARCH": nf.get("cuda_arch", "120a"),
            "NINFER_MODEL_FILE": nf["model_file"],
            "NINFER_NGRAM_FILE": nf.get("ngram_file", ""),
            "NINFER_SHM_FILES": nf.get("shm_files", ""),
            "NINFER_EXPERT_RESIDENCY": nf.get("expert_residency", "host"),
            "NINFER_NGRAM_RESIDENCY": nf.get("ngram_residency", "disk"),
            "NINFER_CONTEXT": nf.get("context", 131072),
            "NINFER_CONCURRENCY": nf.get("concurrency", 2),
            "NINFER_SPEC": nf.get("spec", "dspark"),
            "NINFER_DRAFT_TOKENS": nf.get("draft_tokens", 3),
            "NINFER_DRAFT_CONFIDENCE": nf.get("draft_confidence", ""),
            "NINFER_VISION": 1 if m.get("vision") else 0,
            "NINFER_MIN_DISK_GIB": nf.get("min_disk_gib", 198),
            "NINFER_MIN_VRAM_GIB": nf.get("min_vram_gib", 88),
            "NINFER_MIN_SHM_GIB": nf.get("min_shm_gib", 0),
            "VISION": 1 if m.get("vision") else 0,
        })
        if nf.get("extra_args"):
            env["NINFER_EXTRA_ARGS"] = nf["extra_args"]
    elif m.get("engine") == "llamacpp":
        lc = m.get("llamacpp") or {}
        env.update({
            "LLAMACPP_TAG": lc["tag"],
            "LLAMACPP_BIN_URL": lc["bin_url"],
            "LLAMACPP_BIN_SHA256": lc["bin_sha256"],
            "LLAMACPP_CUDART_URL": lc["cudart_url"],
            "LLAMACPP_CUDART_SHA256": lc["cudart_sha256"],
            "LLAMACPP_QUANT": lc["quant"],
            "LLAMACPP_SHARD_SUBDIR": lc.get("shard_subdir", ""),
            "LLAMACPP_SHARD_PREFIX": lc["shard_prefix"],
            "LLAMACPP_SHARD_COUNT": lc["shard_count"],
            "LLAMACPP_ENGRAM_FILE": lc.get("engram_file", ""),
            "LLAMACPP_ENGRAM_SHARD": lc.get("engram_shard", ""),
            "LLAMACPP_MMPROJ_FILE": lc.get("mmproj_file", ""),
            "LLAMACPP_SHM_SHARDS": lc.get("shm_shards", ""),
            "LLAMACPP_MIN_DISK_GIB": lc["min_disk_gib"],
            "LLAMACPP_MIN_VRAM_GIB": lc["min_vram_gib"],
            "LLAMACPP_MIN_SHM_GIB": lc.get("min_shm_gib", 0),
            "LLAMACPP_CONTEXT": lc["context"],
            "LLAMACPP_SLOTS": lc.get("slots", 2),
            "LLAMACPP_MAX_PREDICT": lc.get("max_predict", 16384),
            "LLAMACPP_UBATCH": lc.get("ubatch", 2048),
            "LLAMACPP_KV_K": lc.get("kv_k", "q8_0"),
            "LLAMACPP_KV_V": lc.get("kv_v", "q8_0"),
            "LLAMACPP_MOE_CACHE_MIB": lc.get("moe_cache_mib", 0),
            "LLAMACPP_THREADS": lc.get("threads", "auto"),
            "LLAMACPP_REASONING_EFFORT": lc.get("reasoning_effort", "50"),
            "LLAMACPP_VISION": 1 if m.get("vision") else 0,
            "LLAMACPP_DSPARK": 1 if lc.get("dspark") else 0,
        })
        if lc.get("dspark_repo"):
            env.update({
                "LLAMACPP_DSPARK_REPO": lc["dspark_repo"],
                "LLAMACPP_DSPARK_REVISION": lc["dspark_revision"],
                "LLAMACPP_DSPARK_FILE": lc["dspark_file"],
                "LLAMACPP_DSPARK_SHA256": lc["dspark_sha256"],
                "LLAMACPP_DSPARK_N_MAX": lc.get("dspark_n_max", 3),
            })
        if lc.get("extra_args"):
            env["LLAMACPP_EXTRA_ARGS"] = lc["extra_args"]
    env.update(r.get("env") or {})
    return {k: _scalar(v) for k, v in env.items()}


def _scalar(v) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v)) if abs(v) >= 1 else str(v)
    return str(v)


def facts(reg: dict, rid: str) -> dict:
    """The recipe's evidence, folded with its card's and model's facts."""
    gpus, models, _ = _index(reg)
    r = find(reg, rid)
    out = dict(gpus[r["gpu"]].get("facts") or {})
    out.update(models[r["model"]].get("facts") or {})
    out.update(r.get("facts") or {})
    return out


def flat(reg: dict) -> list:
    """One dict per recipe, card and model folded in: what the frontend lists."""
    gpus, models, _ = _index(reg)
    out = []
    for r in reg["recipes"]:
        g, m = gpus[r["gpu"]], models[r["model"]]
        out.append({
            "id": r["id"], "status": r["status"],
            "verified": r["status"] == "verified", "runnable": r["status"] != "placeholder",
            "gpu": g["id"], "card": g["card"], "accelerator": g["accelerator"],
            "variant": g.get("variant", "GPU"),
            "shape": g["shape"], "cu_per_hour": g["cu_per_hour"],
            "vram_gb": g["vram_gb"], "ram_gb": g.get("ram_gb"),
            "model_id": m["id"], "model": m["name"], "params": m.get("params"),
            "quant": m.get("quant"), "short": m.get("short") or (m.get("quant") or "").split(",")[0],
            "served_id": m["served_id"], "uncensored": bool(m.get("uncensored")),
            "eta_min": r.get("eta_min"), "env": launch_env(reg, r["id"]),
            "facts": facts(reg, r["id"]), "why": r.get("why") or {},
        })
    return out


def _sh_env(env: dict) -> str:
    """Lines for bash `eval`: set only what the caller has not."""
    return "\n".join('[ -n "${%s+x}" ] || %s=%s; export %s' % (k, k, shlex.quote(v), k)
                     for k, v in env.items())


def main(argv: list) -> int:
    cmd = argv[0] if argv else "list"
    try:
        reg = load()
    except (OSError, ValueError) as exc:
        print("[recipe] !! %s" % exc, file=sys.stderr)
        return 2
    if cmd == "check":
        print("[recipe] ok: %d recipes, %d gpus, %d models"
              % (len(reg["recipes"]), len(reg["gpus"]), len(reg["models"])))
        return 0
    if cmd == "list":
        for r in flat(reg):
            print("%-24s %-11s %-18s %-20s %5.2f CU/h  ~%s min"
                  % (r["id"], r["status"], r["card"], r["model"], r["cu_per_hour"],
                     r["eta_min"] if r["eta_min"] is not None else "?"))
        return 0
    rid = argv[1] if len(argv) > 1 else DEFAULT
    try:
        r = find(reg, rid)
    except KeyError as exc:
        print("[recipe] !! %s" % exc.args[0], file=sys.stderr)
        return 2
    if cmd == "show":
        print(json.dumps(next(x for x in flat(reg) if x["id"] == rid), indent=1, ensure_ascii=False))
        return 0
    if cmd in ("env", "vmenv"):
        if r["status"] == "placeholder" and os.environ.get("FORCE_RECIPE") != "1":
            why = (r.get("why") or {}).get("en") or "it has no launch path yet"
            print("[recipe] !! %s is a placeholder: %s" % (rid, why), file=sys.stderr)
            return 3
        env = launch_env(reg, rid)
        if cmd == "env":
            print(_sh_env(env))
        else:
            # the effective values: up.sh evals `env` first, so a caller's override
            # is in os.environ by now and reaches the VM as well
            keys = list(env) + [k for k in VM_EXTRA if k not in env]
            for k in keys:
                v = os.environ.get(k, env.get(k))
                if v is not None:
                    print("export %s=%s" % (k, shlex.quote(str(v))))
        return 0
    print("[recipe] !! unknown command %r (list | show | env | vmenv | check)" % cmd,
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
