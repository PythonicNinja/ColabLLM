#!/usr/bin/env bash
# Project Maya adapter, sourced by bootstrap.sh / serve.sh on the Colab VM only.
set -uo pipefail
MAYA_DIR=${MAYA_DIR:-/content/project-maya}
MAYA_DATA_DIR=${MAYA_DATA_DIR:-/content/Maya-data}
MAYA_MODEL_DIR=${MAYA_MODEL_DIR:-$MAYA_DATA_DIR/models}
MAYA_REPO=${MAYA_REPO:-https://github.com/mw00/project-maya.git}
MAYA_COMMIT=${MAYA_COMMIT:-c189f7ac8114ca039e9643314d1fead014fc6ff5}
MAYA_MODEL=${MAYA_MODEL:-Maya-L}
MAYA_MODEL_REPO=${MAYA_MODEL_REPO:-peasantsmith/GLM-5.3-Flash-Maya-GGUF}
MAYA_MODEL_REVISION=${MAYA_MODEL_REVISION:-f16ee4ba50d8fd2bb726ea1862ca6ca14ba188da}
MAYA_CONTEXT=${MAYA_CONTEXT:-131072}
MAYA_RESERVE_MB=${MAYA_RESERVE_MB:-2048}
MAYA_GPU=${MAYA_GPU:-0}
MAYA_MIN_DISK_GIB=${MAYA_MIN_DISK_GIB:-180}
MAYA_MIN_VRAM_GIB=${MAYA_MIN_VRAM_GIB:-70}
MAYA_MODE=${MAYA_MODE:-gguf}
MAYA_CUDA_ARCH=${MAYA_CUDA_ARCH:-120}
MAYA_KV=${MAYA_KV:-k8v4}
MAYA_SPEC_MIN_P=${MAYA_SPEC_MIN_P:-0.95}
MAYA_RAM_RESIDENT=${MAYA_RAM_RESIDENT:-1}
MAYA_DFLASH_REPO=${MAYA_DFLASH_REPO:-}
MAYA_DFLASH_REVISION=${MAYA_DFLASH_REVISION:-}
MAYA_DFLASH_FILE=${MAYA_DFLASH_FILE:-}
MAYA_DFLASH_SHA256=${MAYA_DFLASH_SHA256:-}
MAYA_PY=$MAYA_DIR/.venv/bin/python
MAYA_CONFIG=$MAYA_DIR/maya-maya-l.json
MAYA_EXL3_CONFIG=${MAYA_EXL3_CONFIG:-/content/maya-exl3.json}

maya_fail() { say "!! Maya: $*"; return 1; }
maya_preflight() {
  local free mib total name started_shards cap
  [[ "$MAYA_GPU" =~ ^[0-9]+$ && "$MAYA_MIN_DISK_GIB" =~ ^[0-9]+$ && "$MAYA_MIN_VRAM_GIB" =~ ^[0-9]+$ && "$MAYA_CONTEXT" =~ ^[0-9]+$ && "$MAYA_RESERVE_MB" =~ ^[0-9]+$ ]] || { maya_fail "GPU, context, reserve, and minimum resource settings must be non-negative integers"; return 1; }
  (( MAYA_CONTEXT >= 4096 && MAYA_CONTEXT <= 1048576 && MAYA_RESERVE_MB > 0 )) || { maya_fail "context must be 4096..1048576 and expert reserve must be positive"; return 1; }
  [[ "$(uname -s)" == Linux ]] || { maya_fail "Project Maya requires Linux"; return 1; }
  command -v git >/dev/null && command -v nvidia-smi >/dev/null || { maya_fail "git and nvidia-smi are required"; return 1; }
  free=$(df -Pk "$MAYA_DATA_DIR" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}')
  [[ "$free" =~ ^[0-9]+$ ]] || { maya_fail "cannot determine model disk free space"; return 1; }
  if [[ "$MAYA_MODE" == "exl3" ]]; then
    if [[ ! -f "$MAYA_MODEL_DIR/pack/.packed_ok" ]] && (( free < MAYA_MIN_DISK_GIB )); then
      maya_fail "need ${MAYA_MIN_DISK_GIB} GiB free for initial EXL3 download + pack; found ${free} GiB"
      return 1
    fi
  else
    # The initial 156.3 GB download needs headroom. On a resumed or reattached
    # box those bytes already occupy disk; the upstream installer checks each
    # shard and the *remaining* space before continuing the download.
    started_shards=$(find "$MAYA_MODEL_DIR/Maya-L" -maxdepth 1 -type f -name 'GLM-5.3-Flash-Maya-L-IQ3_S-*.gguf' 2>/dev/null | wc -l)
    if (( started_shards == 0 && free < MAYA_MIN_DISK_GIB )); then
      maya_fail "need ${MAYA_MIN_DISK_GIB} GiB free for an initial Maya-L download; found ${free} GiB"
      return 1
    fi
  fi
  mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sed -n "$((MAYA_GPU + 1))p" | tr -d '[:space:]')
  [[ "$mib" =~ ^[0-9]+$ ]] || { maya_fail "GPU $MAYA_GPU unavailable"; return 1; }
  total=$((mib / 1024))
  (( total >= MAYA_MIN_VRAM_GIB )) || { maya_fail "GPU $MAYA_GPU has ${total} GiB; need ${MAYA_MIN_VRAM_GIB} GiB"; return 1; }
  name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sed -n "$((MAYA_GPU + 1))p")
  if [[ "$MAYA_MODE" == "exl3" ]]; then
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sed -n "$((MAYA_GPU + 1))p" | tr -d '[:space:]')
    if [[ "$name" != *Blackwell* && "$name" != *"RTX PRO 6000"* && "${cap%%.*}" -lt 12 ]]; then
      maya_fail "selected GPU is not a Blackwell / sm_120 card: ${name:-unknown} (cc ${cap:-?})"
      return 1
    fi
  else
    [[ "$name" == *A100* ]] || { maya_fail "selected GPU is not an A100: ${name:-unknown}"; return 1; }
  fi
}

maya_ensure_venv() {
  if ! "$MAYA_PY" -m pip --version >/dev/null 2>&1; then
    rm -rf "$MAYA_DIR/.venv"
    if ! python3 -m venv "$MAYA_DIR/.venv" >/dev/null 2>&1 || ! "$MAYA_PY" -m pip --version >/dev/null 2>&1; then
      rm -rf "$MAYA_DIR/.venv"
      python3 -m venv --without-pip "$MAYA_DIR/.venv" || { maya_fail "cannot create private Python environment"; return 1; }
      local getpip="$MAYA_DIR/.get-pip.py"
      curl -fsSL --retry 3 -o "$getpip" https://bootstrap.pypa.io/get-pip.py || { rm -f "$getpip"; maya_fail "cannot fetch pip bootstrap"; return 1; }
      "$MAYA_PY" "$getpip" --disable-pip-version-check -q || { rm -f "$getpip"; maya_fail "pip bootstrap failed"; return 1; }
      rm -f "$getpip"
    fi
  fi
}

maya_checkout() {
  if [[ "$(git -C "$MAYA_DIR" rev-parse HEAD 2>/dev/null || true)" != "$MAYA_COMMIT" ]]; then
    if [[ ! -d "$MAYA_DIR/.git" ]]; then git clone --no-checkout "$MAYA_REPO" "$MAYA_DIR" || { maya_fail "source clone failed"; return 1; }; fi
    git -C "$MAYA_DIR" fetch --depth 1 origin "$MAYA_COMMIT" && git -C "$MAYA_DIR" checkout --detach -f FETCH_HEAD || { maya_fail "pinned source checkout failed"; return 1; }
  fi
  [[ "$(git -C "$MAYA_DIR" rev-parse HEAD 2>/dev/null)" == "$MAYA_COMMIT" ]] || { maya_fail "source commit mismatch"; return 1; }
}

maya_install_exl3() {
  export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
  status "stage=runtime"
  mkdir -p "$(dirname "$MAYA_DIR")" "$MAYA_DATA_DIR" "$MAYA_MODEL_DIR"
  maya_preflight || return 1

  if ! command -v ninja >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
    say "installing build tools (ninja-build, cmake, build-essential)"
    apt-get -qq update && apt-get -qq install -y ninja-build cmake build-essential || { maya_fail "failed to install build tools"; return 1; }
  fi

  maya_checkout || return 1
  maya_ensure_venv || return 1
  if ! "$MAYA_PY" -c "import numpy, huggingface_hub, jinja2, regex, yaml, tqdm, requests, PIL, psutil, jsonschema" 2>/dev/null; then
    say "installing Python packages into $MAYA_DIR/.venv"
    "$MAYA_PY" -m pip install --no-cache-dir -q -U numpy huggingface_hub hf_xet jinja2 regex pyyaml tqdm requests pillow psutil "jsonschema>=4.18,<5" \
      || { maya_fail "pip install failed"; return 1; }
  fi

  local built_tag="$MAYA_DIR/build/.colabllm-commit"
  if [[ -x "$MAYA_DIR/build/maya" && "$(cat "$built_tag" 2>/dev/null)" == "$MAYA_COMMIT:$MAYA_CUDA_ARCH" ]]; then
    say "Project Maya sm_${MAYA_CUDA_ARCH} binary already built (${MAYA_COMMIT:0:12})"
  else
    say "building Project Maya (${MAYA_COMMIT:0:12}) for CUDA sm_${MAYA_CUDA_ARCH} (~90s on G4)"
    local t0; t0=$(date +%s)
    local nvcc_bin; nvcc_bin=$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)
    [[ -x "$nvcc_bin" ]] || { maya_fail "nvcc not found at $nvcc_bin"; return 1; }
    local jobs; jobs=$(nproc 2>/dev/null || echo 16)
    (( jobs > 24 )) && jobs=24
    ( cd "$MAYA_DIR" \
      && "$MAYA_PY" -c 'import setup as S; S.get_llama_cpp()' \
      && cmake -G Ninja -S . -B build \
           -DCMAKE_BUILD_TYPE=Release \
           -DMAYA_ENABLE_CUDA=ON \
           -DCMAKE_CUDA_ARCHITECTURES="$MAYA_CUDA_ARCH" \
           -DMAYA_NATIVE_EXPERTS=ON \
           -DMAYA_BUILD_TESTS=OFF \
           -DCMAKE_CUDA_COMPILER="$nvcc_bin" \
           -DCUDAToolkit_ROOT=/usr/local/cuda \
           -DMAYA_GGML_DIR="$MAYA_DIR/third_party/llama.cpp" \
      && cmake --build build --target maya -j "$jobs" ) || { maya_fail "Project Maya build failed"; return 1; }
    printf '%s\n' "$MAYA_COMMIT:$MAYA_CUDA_ARCH" > "$built_tag"
    say "built $MAYA_DIR/build/maya in $(( $(date +%s) - t0 ))s"
  fi

  status "stage=weights"
  local dflash_dir="$MAYA_DATA_DIR/dflash2"
  local dflash_path="$dflash_dir/$MAYA_DFLASH_FILE"
  if [[ -n "$MAYA_DFLASH_REPO" && -n "$MAYA_DFLASH_FILE" ]]; then
    mkdir -p "$dflash_dir"
    if [[ -f "$dflash_path" ]] && echo "$MAYA_DFLASH_SHA256  $dflash_path" | sha256sum -c --status - 2>/dev/null; then
      say "DFlash2 drafter already cached ($MAYA_DFLASH_FILE)"
    else
      say "downloading DFlash2 drafter ($MAYA_DFLASH_REPO@$MAYA_DFLASH_REVISION/$MAYA_DFLASH_FILE)"
      local tmp_df="${dflash_path}.tmp"
      rm -f "$tmp_df"
      curl -fSL --retry 3 -o "$tmp_df" \
        "https://huggingface.co/${MAYA_DFLASH_REPO}/resolve/${MAYA_DFLASH_REVISION}/${MAYA_DFLASH_FILE}" \
        || { rm -f "$tmp_df"; maya_fail "DFlash2 download failed"; return 1; }
      echo "$MAYA_DFLASH_SHA256  $tmp_df" | sha256sum -c --status - \
        || { rm -f "$tmp_df"; maya_fail "DFlash2 SHA-256 checksum mismatch"; return 1; }
      mv -f "$tmp_df" "$dflash_path"
      say "DFlash2 verified (${MAYA_DFLASH_SHA256:0:16})"
    fi
  fi

  local want="$MAYA_MODEL_REPO@$MAYA_MODEL_REVISION"
  local pack_dir="$MAYA_MODEL_DIR/pack"
  if [[ -f "$pack_dir/.packed_ok" && "$(cat "$pack_dir/.packed_ok" 2>/dev/null)" == "$want" ]]; then
    say "EXL3 weights & zero-copy pack already cached ($want)"
  else
    # Clean sibling MikeRoz-* folders when switching tiers on Colab's ephemeral 236 GB disk
    for d in "$MAYA_DATA_DIR"/MikeRoz-*; do
      [[ -d "$d" && "$d" != "$MAYA_MODEL_DIR" ]] && rm -rf "$d"
    done
    say "downloading $want -> $MAYA_MODEL_DIR"
    local t_dl; t_dl=$(date +%s)
    HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} \
      "$MAYA_PY" - "$MAYA_MODEL_REPO" "$MAYA_MODEL_REVISION" "$MAYA_MODEL_DIR" <<'PY' || { maya_fail "EXL3 weight download failed"; return 1; }
import os, sys
from huggingface_hub import snapshot_download
repo, rev, dst = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
snapshot_download(repo_id=repo, revision=rev, local_dir=dst, max_workers=8)
PY
    say "weights downloaded in $(( $(date +%s) - t_dl ))s; packing EXL3 (zero-copy)..."
    rm -rf "$pack_dir"
    local t_pk; t_pk=$(date +%s)
    "$MAYA_PY" "$MAYA_DIR/tools/exl3_pack.py" --model "$MAYA_MODEL_DIR" || { maya_fail "EXL3 zero-copy pack failed"; return 1; }
    printf '%s\n' "$want" > "$pack_dir/.packed_ok"
    say "packed in $(( $(date +%s) - t_pk ))s"
  fi

  "$MAYA_PY" - "$MAYA_EXL3_CONFIG" "$MAYA_DIR/build/maya" "$pack_dir" "${MODEL_ID:-glm-5.3-flash-uncensored}" \
    "$PORT" "$MAYA_GPU" "$MAYA_CONTEXT" "$MAYA_RESERVE_MB" "$MAYA_KV" "$MAYA_SPEC_MIN_P" \
    "$MAYA_RAM_RESIDENT" "$dflash_path" <<'PY' || { maya_fail "failed to write/validate Maya EXL3 config"; return 1; }
import json, os, pathlib, sys
(cfg_path, exe, pack, model_id, port, gpu, ctx, reserve_mb, kv, spec_p, ram_res, dflash) = sys.argv[1:13]
ctx_i = int(ctx)
port_i = int(port)
reserve_i = int(reserve_mb)
args = [
    "--glm-pack", pack,
    "--max-context", str(ctx_i),
    "--vram-reserve-mib", str(reserve_i),
]
if str(ram_res) == "1":
    args.append("--glm-ram-resident")
if dflash and pathlib.Path(dflash).is_file():
    args += ["--dflash", dflash, "--spec-min-p", str(spec_p)]
if ctx_i <= 131072 and kv == "k8v4":
    args += ["--kv", "k8v4"]
elif ctx_i > 131072:
    # k8v4 cannot be combined with --kv-resident; use int8 KV streaming for 262K+
    args += ["--kv", "int8", "--kv-resident", "20480"]
else:
    args += ["--kv", kv]

cfg = {
    "exe": exe,
    "pack": pack,
    "tokenizer": f"{pack}/tokenizer",
    "model": model_id,
    "model_name": model_id,
    "host": "127.0.0.1",
    "port": port_i,
    "max_context": ctx_i,
    "args": args,
    "env": {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "MAYA_GLM_PCIE_SHARE": os.environ.get("MAYA_GLM_PCIE_SHARE", "0.00"),
        "MAYA_GLM_CPU_LANE": os.environ.get("MAYA_GLM_CPU_LANE", "18"),
        "MAYA_GLM_NGRAM_DRAFT": os.environ.get("MAYA_GLM_NGRAM_DRAFT", "1"),
        "MAYA_GLM_DSA_GRAPHS": os.environ.get("MAYA_GLM_DSA_GRAPHS", "1"),
    },
}
pathlib.Path(cfg_path).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
# Validate persisted config matches requested knobs and stays on loopback
saved = json.loads(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
assert saved["host"] in ("127.0.0.1", "localhost")
assert saved["port"] == port_i
assert saved["max_context"] == ctx_i
assert saved["args"][saved["args"].index("--max-context") + 1] == str(ctx_i)
assert saved["args"][saved["args"].index("--vram-reserve-mib") + 1] == str(reserve_i)
if ctx_i > 131072:
    assert "--kv-resident" in saved["args"] and "k8v4" not in saved["args"]
PY
  say "Maya EXL3 setup complete: ${MODEL_ID:-$MAYA_MODEL}, context $MAYA_CONTEXT, reserve ${MAYA_RESERVE_MB} MiB"
}

maya_install() {
  if [[ "$MAYA_MODE" == "exl3" ]]; then
    maya_install_exl3
    return $?
  fi
  status "stage=runtime"
  mkdir -p "$(dirname "$MAYA_DIR")" "$MAYA_DATA_DIR"
  maya_preflight || return 1
  maya_checkout || return 1
  # This exact source pins Maya-L to HF `main`. Replace only its catalog revision,
  # fail on source drift, and keep upstream per-shard SHA-256 checks active.
  python3 - "$MAYA_DIR/maya.py" "$MAYA_MODEL_REPO" "$MAYA_MODEL_REVISION" <<'PY' || { maya_fail "cannot pin Maya-L model revision in the catalog"; return 1; }
import pathlib, re, sys
p, repo, revision = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
s = p.read_text(encoding="utf-8")
pattern = r'("repo":\s*"' + re.escape(repo) + r'",\s*"revision":\s*)"([^"]+)"(,\s*"folder":\s*"Maya-L")'
matches = list(re.finditer(pattern, s))
if len(matches) != 1: raise SystemExit(f"expected exactly one Maya-L catalog revision, got {len(matches)}")
m = matches[0]
if m.group(2) not in ("main", revision): raise SystemExit(f"unexpected Maya-L source revision: {m.group(2)}")
if m.group(2) == "main":
    s = s[:m.start(2)] + revision + s[m.end(2):]
    p.write_text(s, encoding="utf-8")
PY
  maya_ensure_venv || return 1
  export MAYA_UPDATE_CHECK=0 MAYA_RESTART_ON_UPDATE=0
  status "stage=weights"
  ( cd "$MAYA_DIR" && "$MAYA_PY" maya.py --setup --model "$MAYA_MODEL" --gpu "$MAYA_GPU" --context "$MAYA_CONTEXT" --models-dir "$MAYA_MODEL_DIR" --env "STRATA_GLM_RESERVE_MB=$MAYA_RESERVE_MB" --download-model --no-vision --yes --no-start --port "$PORT" ) || { maya_fail "setup or model download failed"; return 1; }
  python3 - "$MAYA_CONFIG" "$MAYA_MODEL_DIR" "$MAYA_GPU" "$MAYA_CONTEXT" "$MAYA_RESERVE_MB" <<'PY' || { maya_fail "Maya config does not match the selected text-only recipe"; return 1; }
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]); model_dir = pathlib.Path(sys.argv[2]); gpu = int(sys.argv[3]); ctx = str(sys.argv[4]); reserve = str(sys.argv[5])
cfg = json.loads(p.read_text())
args = cfg.get('args') or []
def arg(name):
    return args[args.index(name) + 1] if name in args[:-1] else None
assert cfg.get('model_name') == 'glm-5.3-flash'
assert (cfg.get('installer') or {}).get('quant') == 'Maya-L'
assert cfg.get('gpu') == [gpu]
assert arg('--max-context') == ctx
assert str(cfg.get('env', {}).get('STRATA_GLM_RESERVE_MB')) == reserve
assert pathlib.Path(arg('--glm-pack')).is_relative_to(model_dir / 'Maya-L')
assert not cfg.get('vision')
assert cfg.get('host', '127.0.0.1') in ('127.0.0.1', 'localhost')
PY
  say "Maya setup complete: $MAYA_MODEL, context $MAYA_CONTEXT"
}

maya_start() {
  [[ -n "${KEY:-}" ]] || { maya_fail "API key not initialized"; return 1; }
  if [[ "$MAYA_MODE" == "exl3" ]]; then
    [[ -f "$MAYA_EXL3_CONFIG" ]] || { maya_fail "verified EXL3 config missing: $MAYA_EXL3_CONFIG"; return 1; }
    say "starting Maya EXL3 server on loopback :$PORT (secret supplied through MAYA_API_KEY env)"
    ( cd "$MAYA_DIR" && MAYA_UPDATE_CHECK=0 MAYA_RESTART_ON_UPDATE=0 MAYA_API_KEY="$KEY" exec nohup "$MAYA_PY" -u "$MAYA_DIR/serve/server.py" --engine maya --config "$MAYA_EXL3_CONFIG" --host 127.0.0.1 --port "$PORT" ) > "$LOG" 2>&1 &
    MAYA_PROC='serve/server.py'
    return 0
  fi
  [[ -f "$MAYA_CONFIG" ]] || { maya_fail "verified config missing"; return 1; }
  say "starting Maya API on loopback :$PORT (secret supplied through environment)"
  ( cd "$MAYA_DIR" && MAYA_UPDATE_CHECK=0 MAYA_RESTART_ON_UPDATE=0 STRATA_API_KEY="$KEY" exec nohup "$MAYA_PY" -u maya.py --config "$MAYA_CONFIG" --port "$PORT" --plain ) > "$LOG" 2>&1 &
  MAYA_PROC='maya.py'
}
