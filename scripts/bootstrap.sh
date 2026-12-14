#!/usr/bin/env bash
# colabllm bootstrap (runs ON the Colab VM).
#
# Two things, in the order that fails cheapest:
#   1. runtime  - ExLlamaV3, from a prebuilt wheel (default), source, or a mirror URL
#   2. weights  - the recipe's model (recipes.json), from Hugging Face at a PINNED revision
#
# Idempotent: existing, complete files are left alone, so a re-run after a VM
# hiccup costs seconds instead of 5 minutes. Each model has its own directory and a
# `.colabllm-revision` marker, so a box that once held another pack can never
# serve it under this recipe's name.
#
# Everything prints BOOTSTRAP_OK or BOOTSTRAP_FAILED at the end; scripts/up.sh polls for it
# and chains serve.sh after a successful run (exit 0), so the model loads without a second trip.
set -uo pipefail

: "${RUNTIME:=wheel}"
: "${CACHE_SIZE:=262144}"
: "${CACHE_QUANT:=4}"
: "${CPU_CACHE_GB:=0}"
: "${RECURRENT_CACHE_GB:=4}"
: "${NDT:=4}"
: "${GCS:=4096}"
: "${PORT:=8090}"
: "${VISION:=0}"
: "${YARN_FACTOR:=0}"
: "${CONCURRENCY:=1}"
: "${MTP:=1}"
: "${NGRAM:=auto}"
: "${RECIPE:=}"

MODEL_REPO=${MODEL_REPO:-turboderp/Qwen3.8-Flash-Next-exl3}
MODEL_REVISION=${MODEL_REVISION:-55a732e0c4c3d4614bc42b68493bb930d9b02c0a}
MODEL_DIR=${MODEL_DIR:-/content/exl3}
MODEL_ID=${MODEL_ID:-qwen3.8-flash-next-exl3}
export MODEL_REPO MODEL_REVISION MODEL_DIR
WHEEL_URL=${WHEEL_URL:-https://github.com/turboderp-org/exllamav3/releases/download/v1.7.0/exllamav3-1.7.0%2Bcu128.torch2.11.0-cp313-cp313-linux_x86_64.whl}
SRC_TAG=${SRC_TAG:-v1.7.0}
SRC_DIR=${SRC_DIR:-/content/exllamav3-src}

fail() { echo "BOOTSTRAP_FAILED: $*"; echo "$*" > /content/STATUS; exit 1; }
say()  { echo "[boot $(date -u +%H:%M:%S)] $*"; }
status() { echo "$*" > /content/STATUS; }

# ---------------------------------------------------------------- the image
say "image probe (variant=${VARIANT:-GPU})"
status "stage=probing"
python3 - <<'PY' || fail "image probe"
import os, sys
variant = os.environ.get("VARIANT", "GPU").upper()
if variant == "TPU":
    try:
        import jax
        print("python", sys.version.split()[0], "jax", jax.__version__, "devices", jax.devices())
    except Exception as e:
        raise SystemExit("jax/TPU missing: %r" % e)
else:
    try:
        import torch
        print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda)
    except Exception as e:
        raise SystemExit("torch missing: %r" % e)
PY
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader | sed 's/^/  /' || true

# ---------------------------------------------------- optional model cache flush
stop_active_servers() {
  local pats=(
    'api_serve[r].py'
    'serve/serve[r].py --engine strata'
    'vllm serv[e]'
    'vllm-r[s]'
    'sglang\.launch_serve[r]'
    'sglang::'
    'infernix-serv[e]'
    'ninfer-serv[e]'
    'project-may[a]'
    'llama-serve[r]'
    'status_prox[y].py'
    'cloudflare[d]'
    'llamacpp_war[m]_bg'
    'dd if=/content/model[s]/'
  )
  local pids=() pat p i
  for pat in "${pats[@]}"; do
    while IFS= read -r p; do
      [ -n "$p" ] && [ "$p" != "$$" ] && pids+=("$p")
    done < <(pgrep -f "$pat" 2>/dev/null || true)
  done
  [ "${#pids[@]}" -eq 0 ] && return 0

  _any_alive() {
    local x s
    for x in "${pids[@]}"; do
      kill -0 "$x" 2>/dev/null || continue
      s=$(ps -o stat= -p "$x" 2>/dev/null | tr -d ' ')
      [[ -n "$s" && "$s" != Z* ]] && return 0
    done
    return 1
  }

  for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null || true; done
  for i in $(seq 1 "${STOP_TERM_WAIT:-8}"); do
    _any_alive || return 0
    sleep 1
  done
  say "server process(es) did not exit after SIGTERM; escalating to SIGKILL"
  for p in "${pids[@]}"; do kill -KILL "$p" 2>/dev/null || true; done
  for i in $(seq 1 "${STOP_KILL_WAIT:-15}"); do
    _any_alive || return 0
    sleep 1
  done
}

if [ "${FLUSH_MODELS:-0}" = "1" ]; then
  say "FLUSH_MODELS=1: stopping active servers and clearing cached model weights"
  status "stage=flushing"
  stop_active_servers
  rm -rf /content/exl3 /content/models /content/strata-data /content/Maya-data/models /dev/shm/colabllm-gguf /dev/shm/colabllm-ninfer "${HF_HOME:-$HOME/.cache/huggingface}/hub"
  df -h /content | tail -n 1 | sed 's/^/  disk after flush: /' || true
fi

# ------------------------------------------------------ a Strata recipe instead
# Strata brings its own engine and server (strata.sh): the ExLlamaV3 runtime and the
# EXL3 weights below are not for it. The env block at the end is shared.
if [ "${ENGINE:-exl3}" = "maya" ]; then
  . /content/maya.sh
  maya_install || fail "Maya install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "strata" ]; then
  . /content/strata.sh
  strata_install || fail "Strata install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "vllm" ]; then
  . /content/vllm.sh
  vllm_install || fail "vLLM install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "sglang" ]; then
  . /content/sglang.sh
  sglang_install || fail "SGLang install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "infernix" ]; then
  . /content/infernix.sh
  infernix_install || fail "Infernix install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "ninfer" ]; then
  . /content/ninfer.sh
  ninfer_install || fail "NInfer install (see the lines above)"
elif [ "${ENGINE:-exl3}" = "llamacpp" ]; then
  . /content/llamacpp.sh
  llamacpp_install || fail "llama.cpp install (see the lines above)"
else
# ------------------------------------ ExLlamaV3: the runtime, then the weights

# ---------------------------------------------------------------- the runtime
status "stage=runtime"
if python -c "import exllamav3, sys; v=tuple(int(x) for x in getattr(exllamav3,'__version__','0').split('+')[0].split('.')[:3] if x.isdigit()); sys.exit(0 if v >= (1,7,0) else 1)" 2>/dev/null; then
  say "exllamav3 already importable: $(python -c 'import exllamav3;print(getattr(exllamav3,"__version__","?"))' 2>/dev/null)"
else
  case "$RUNTIME" in
    wheel)
      say "installing the prebuilt wheel (no compile)"
      t0=$(date +%s)
      pip install --no-cache-dir --upgrade "$WHEEL_URL" || fail "wheel install failed (ABI mismatch? probe python/torch/cuda and pick the matching release asset)"
      say "wheel installed in $(( $(date +%s) - t0 ))s"
      ;;
    source)
      say "building from source at $SRC_TAG (this costs metered minutes)"
      [ -d "$SRC_DIR/.git" ] || git clone --depth 1 --branch "$SRC_TAG" https://github.com/turboderp-org/exllamav3 "$SRC_DIR" || fail "clone"
      ( cd "$SRC_DIR" && pip install --no-cache-dir . ) || fail "source build failed"
      ;;
    *) fail "unknown RUNTIME=$RUNTIME (expected wheel|source)" ;;
  esac
  python -c "import exllamav3" || fail "exllamav3 still not importable after install"
fi
python -c "import exllamav3" || fail "exllamav3 import"

# ----------------------------------------------------------------- the weights
status "stage=weights"
want="$MODEL_REPO@$MODEL_REVISION"
if [ -f "$MODEL_DIR/config.json" ] && [ "$(cat "$MODEL_DIR/.colabllm-revision" 2>/dev/null)" = "$want" ]; then
  n=$(ls "$MODEL_DIR"/model-*-of-*.safetensors 2>/dev/null | wc -l)
  say "weights already present: $want, $n shards in $MODEL_DIR"
else
  # No marker (a pack from before markers, or a first run): snapshot_download
  # checks what is already in the directory and fetches only what is missing.
  say "downloading $want -> $MODEL_DIR"
  say "  (HF_HUB_DISABLE_XET=1 is the documented fallback when the Xet path stalls)"
  t0=$(date +%s)
  mkdir -p "$MODEL_DIR"
  # api_server's YaRN patch keeps the pack's own config as config.json.orig: put it
  # back before syncing, so the download sees the pack as it shipped and a later
  # patch starts from this revision's config, never an older one
  if [ -f "$MODEL_DIR/config.json.orig" ]; then
    mv -f "$MODEL_DIR/config.json.orig" "$MODEL_DIR/config.json"
  fi
  HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} python - <<PY || fail "model download"
import os
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id=os.environ["MODEL_REPO"],
    revision=os.environ["MODEL_REVISION"],
    local_dir=os.environ["MODEL_DIR"],
    max_workers=8,
)
print("snapshot at", p)
PY
  [ -f "$MODEL_DIR/config.json" ] && echo "$want" > "$MODEL_DIR/.colabllm-revision"
  say "weights in $(( $(date +%s) - t0 ))s"
fi
[ -f "$MODEL_DIR/config.json" ] || fail "no config.json in $MODEL_DIR - the pack is incomplete"
fi   # ExLlamaV3 / Strata

# ------------------------------------------------------------------ the env
# Everything serve.sh (and a later restart of it) launches with: the recipe's
# settings as up.sh resolved them, overrides included.
status "stage=env"
fixed="RECIPE ENGINE VARIANT MODEL_ID MODEL_DIR MODEL_REPO MODEL_REVISION CACHE_SIZE CACHE_QUANT CPU_CACHE_GB
       RECURRENT_CACHE_GB NDT GCS PORT VISION YARN_FACTOR CONCURRENCY MTP NGRAM
       MAYA_DIR MAYA_DATA_DIR MAYA_MODEL_DIR MAYA_REPO MAYA_COMMIT MAYA_MODEL MAYA_MODEL_REPO
       MAYA_MODEL_REVISION MAYA_CONTEXT MAYA_RESERVE_MB MAYA_GPU MAYA_MIN_DISK_GIB MAYA_MIN_VRAM_GIB MAYA_ENGINE
       MAYA_MODE MAYA_CUDA_ARCH MAYA_KV MAYA_SPEC_MIN_P MAYA_RAM_RESIDENT
       MAYA_DFLASH_REPO MAYA_DFLASH_REVISION MAYA_DFLASH_FILE MAYA_DFLASH_SHA256
       VLLM_VENV VLLM_PKG VLLM_EXTRA_INDEX_URL VLLM_PRE VLLM_DEVICE VLLM_DTYPE VLLM_TP_SIZE VLLM_ATTENTION_BACKEND VLLM_MAX_LEN VLLM_GPU_UTIL
       VLLM_KV_DTYPE VLLM_MAX_SEQS VLLM_MAX_BATCHED_TOKENS VLLM_PREFIX_CACHE VLLM_TOOL_PARSER
       VLLM_REASONING_PARSER VLLM_TRUST_REMOTE_CODE VLLM_EXTRA_ARGS
       LLAMACPP_DIR LLAMACPP_TAG LLAMACPP_BIN_URL LLAMACPP_BIN_SHA256 LLAMACPP_CUDART_URL LLAMACPP_CUDART_SHA256
       LLAMACPP_QUANT LLAMACPP_SHARD_SUBDIR LLAMACPP_SHARD_PREFIX LLAMACPP_SHARD_COUNT
       LLAMACPP_ENGRAM_FILE LLAMACPP_ENGRAM_SHARD LLAMACPP_MMPROJ_FILE LLAMACPP_SHM_SHARDS
       LLAMACPP_MIN_DISK_GIB LLAMACPP_MIN_VRAM_GIB LLAMACPP_MIN_SHM_GIB
       LLAMACPP_CONTEXT LLAMACPP_SLOTS LLAMACPP_MAX_PREDICT LLAMACPP_UBATCH LLAMACPP_KV_K LLAMACPP_KV_V
       LLAMACPP_MOE_CACHE_MIB LLAMACPP_THREADS LLAMACPP_REASONING_EFFORT LLAMACPP_VISION
       LLAMACPP_DSPARK LLAMACPP_DSPARK_REPO LLAMACPP_DSPARK_REVISION LLAMACPP_DSPARK_FILE
       LLAMACPP_DSPARK_SHA256 LLAMACPP_DSPARK_N_MAX LLAMACPP_EXTRA_ARGS"
{
  for k in $fixed; do printf '%s=%q\n' "$k" "${!k-}"; done
  # and whatever else the recipe carries (EXL3_VISION_PINNED, ...), as up.sh wrote it
  if [ -f /content/colabllm_env.sh ]; then
    grep -E '^export [A-Z][A-Z0-9_]*=' /content/colabllm_env.sh | while IFS= read -r line; do
      k=${line#export }; k=${k%%=*}
      case " $(echo $fixed) RUNTIME " in *" $k "*) ;; *) printf '%s\n' "$line" ;; esac
    done
  fi
} > /content/colabllm.env
say "wrote /content/colabllm.env (recipe ${RECIPE:-none})"
du -sh "$MODEL_DIR" 2>/dev/null || true
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true
echo "BOOTSTRAP_OK"
status "stage=bootstrapped"
