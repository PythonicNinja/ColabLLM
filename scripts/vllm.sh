#!/usr/bin/env bash
# vLLM adapter, sourced by bootstrap.sh / serve.sh on the Colab VM only.
#
# Runs open-weight AWQ / FP8 / NVFP4 / BF16 models (Gemma 4, Nemotron 3.5,
# Qwen3.8 FP8, etc.) inside an isolated /content/vllm-venv environment so its
# dependencies never clash with ExLlamaV3 or Colab's base packages.
set -uo pipefail

VLLM_DEVICE=${VLLM_DEVICE:-}
if [[ -z "$VLLM_DEVICE" && "${VARIANT:-GPU}" == "TPU" ]]; then
  VLLM_DEVICE=tpu
fi
if [[ "$VLLM_DEVICE" == "tpu" ]]; then
  VLLM_VENV=${VLLM_VENV:-/content/vllm-tpu-venv}
  VLLM_PKG=${VLLM_PKG:-vllm-tpu}
else
  VLLM_VENV=${VLLM_VENV:-/content/vllm-venv}
  VLLM_PKG=${VLLM_PKG:-vllm}
fi
VLLM_PY=$VLLM_VENV/bin/python
VLLM_BIN=$VLLM_VENV/bin/vllm
VLLM_EXTRA_INDEX_URL=${VLLM_EXTRA_INDEX_URL:-}
VLLM_PRE=${VLLM_PRE:-0}
VLLM_DTYPE=${VLLM_DTYPE:-}
VLLM_TP_SIZE=${VLLM_TP_SIZE:-}
VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-}
VLLM_MAX_LEN=${VLLM_MAX_LEN:-131072}
VLLM_GPU_UTIL=${VLLM_GPU_UTIL:-0.90}
VLLM_KV_DTYPE=${VLLM_KV_DTYPE:-auto}
VLLM_MAX_SEQS=${VLLM_MAX_SEQS:-2}
VLLM_MAX_BATCHED_TOKENS=${VLLM_MAX_BATCHED_TOKENS:-8192}
VLLM_PREFIX_CACHE=${VLLM_PREFIX_CACHE:-1}
VLLM_TOOL_PARSER=${VLLM_TOOL_PARSER:-}
VLLM_REASONING_PARSER=${VLLM_REASONING_PARSER:-}
VLLM_TRUST_REMOTE_CODE=${VLLM_TRUST_REMOTE_CODE:-0}
VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:-}

vllm_fail() { say "!! vLLM: $*"; return 1; }

vllm_install() {
  status "stage=runtime"
  local spec_file="$VLLM_VENV/.colabllm-vllm-spec"
  local want_spec="${VLLM_PKG}|${VLLM_EXTRA_INDEX_URL}|${VLLM_PRE}"
  local have_spec=""
  [[ -f "$spec_file" ]] && have_spec=$(cat "$spec_file" 2>/dev/null || true)
  local need_install=1
  local upgrading=0
  if [[ -x "$VLLM_BIN" ]] && "$VLLM_PY" -c "import vllm" 2>/dev/null; then
    if [[ "$have_spec" == "$want_spec" ]]; then
      need_install=0
    elif [[ -z "$have_spec" && -z "$VLLM_EXTRA_INDEX_URL" && "$VLLM_PRE" != "1" && ( "$VLLM_PKG" == "vllm" || "$VLLM_PKG" == "vllm-tpu" ) ]]; then
      need_install=0
    else
      upgrading=1
    fi
  fi
  if [[ "$need_install" -eq 0 ]]; then
    say "vllm already installed: $("$VLLM_PY" -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
  else
    if [[ "$upgrading" -eq 1 ]]; then
      say "updating $VLLM_VENV to $VLLM_PKG (device=${VLLM_DEVICE:-cuda}, pre=${VLLM_PRE})"
    else
      say "creating $VLLM_VENV and installing $VLLM_PKG (device=${VLLM_DEVICE:-cuda}, pre=${VLLM_PRE})"
    fi
    local t0
    t0=$(date +%s)
    local extra_pkgs=("huggingface-hub")
    [[ "$VLLM_DEVICE" != "tpu" ]] && extra_pkgs+=("ninja")
    if command -v uv >/dev/null 2>&1; then
      [[ -x "$VLLM_PY" ]] || uv venv "$VLLM_VENV" || { vllm_fail "uv venv failed"; return 1; }
      local uv_args=(pip install --python "$VLLM_PY")
      [[ "$upgrading" -eq 1 ]] && uv_args+=(--upgrade)
      if [[ -n "$VLLM_EXTRA_INDEX_URL" ]]; then
        uv_args+=(--extra-index-url "$VLLM_EXTRA_INDEX_URL" --index-strategy unsafe-best-match)
      fi
      [[ "$VLLM_PRE" == "1" ]] && uv_args+=(--prerelease=allow)
      uv "${uv_args[@]}" "$VLLM_PKG" "${extra_pkgs[@]}" || { vllm_fail "uv pip install failed"; return 1; }
    else
      [[ -x "$VLLM_PY" ]] || python3 -m venv "$VLLM_VENV" || { vllm_fail "venv creation failed"; return 1; }
      "$VLLM_PY" -m pip install --no-cache-dir --upgrade pip || true
      local pip_args=(-m pip install --no-cache-dir)
      [[ "$upgrading" -eq 1 ]] && pip_args+=(--upgrade)
      [[ -n "$VLLM_EXTRA_INDEX_URL" ]] && pip_args+=(--extra-index-url "$VLLM_EXTRA_INDEX_URL")
      [[ "$VLLM_PRE" == "1" ]] && pip_args+=(--pre)
      "$VLLM_PY" "${pip_args[@]}" "$VLLM_PKG" "${extra_pkgs[@]}" || { vllm_fail "pip install failed"; return 1; }
    fi
    "$VLLM_PY" -c "import vllm" || { vllm_fail "vllm still not importable after install"; return 1; }
    printf '%s\n' "$want_spec" > "$spec_file"
    say "vllm installed in $(( $(date +%s) - t0 ))s: $("$VLLM_PY" -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
  fi
  if [[ "$VLLM_DEVICE" == "tpu" ]]; then
    "$VLLM_PY" -c "import jax; print('[vllm-tpu] jax devices:', jax.devices())" || true
  else
    # Ensure ninja is present in $VLLM_VENV (even when reusing a venv from an earlier run)
    # so FlashInfer / TorchInductor JIT compilation never dies with FileNotFoundError: 'ninja'.
    if [[ ! -x "$VLLM_VENV/bin/ninja" ]] && ! command -v ninja >/dev/null 2>&1; then
      say "installing ninja into $VLLM_VENV for FlashInfer/JIT kernels"
      if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$VLLM_PY" ninja || say "warn: ninja install failed; FlashInfer JIT may fail"
      else
        "$VLLM_PY" -m pip install --no-cache-dir ninja || say "warn: ninja install failed; FlashInfer JIT may fail"
      fi
    fi
    # Pull precompiled FlashInfer kernels (flashinfer-cubin / flashinfer-jit-cache) so
    # Blackwell/Hopper FP4 & FP8 KV-cache kernels run natively without slow/fragile JIT builds.
    # Also refresh when flashinfer-python version changed after a vLLM upgrade.
    if ! "$VLLM_PY" - <<'PY' 2>/dev/null
import importlib.metadata, importlib.util, sys
if not importlib.util.find_spec("flashinfer_cubin"):
    sys.exit(1)
try:
    fi_ver = importlib.metadata.version("flashinfer-python")
    cb_ver = importlib.metadata.version("flashinfer-cubin")
    if fi_ver != cb_ver:
        sys.exit(1)
except importlib.metadata.PackageNotFoundError:
    pass
sys.exit(0)
PY
    then
      local kt0
      kt0=$(date +%s)
      say "downloading precompiled FlashInfer kernels (vllm download-kernels)"
      if VIRTUAL_ENV="$VLLM_VENV" PATH="$VLLM_VENV/bin:$PATH" "$VLLM_BIN" download-kernels; then
        say "FlashInfer kernels ready in $(( $(date +%s) - kt0 ))s"
      else
        say "warn: vllm download-kernels failed; falling back to JIT (ninja on PATH)"
      fi
    else
      say "FlashInfer kernels (flashinfer-cubin) already installed"
    fi
  fi

  status "stage=weights"
  local want="$MODEL_REPO@$MODEL_REVISION"
  if [[ -f "$MODEL_DIR/config.json" ]] && [[ "$(cat "$MODEL_DIR/.colabllm-revision" 2>/dev/null)" = "$want" ]]; then
    say "weights already present: $want in $MODEL_DIR"
  else
    say "downloading $want -> $MODEL_DIR"
    local t0
    t0=$(date +%s)
    mkdir -p "$MODEL_DIR"
    HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} "$VLLM_PY" - <<'PY' || { vllm_fail "model download failed"; return 1; }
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
    [[ -f "$MODEL_DIR/config.json" ]] && echo "$want" > "$MODEL_DIR/.colabllm-revision"
    say "weights in $(( $(date +%s) - t0 ))s"
  fi
  [[ -f "$MODEL_DIR/config.json" ]] || { vllm_fail "no config.json in $MODEL_DIR"; return 1; }
}

vllm_start() {
  [[ -n "${KEY:-}" ]] || { vllm_fail "API key not initialized"; return 1; }
  [[ -x "$VLLM_BIN" ]] || { vllm_fail "$VLLM_BIN missing"; return 1; }
  [[ -d "$MODEL_DIR" ]] || { vllm_fail "model directory $MODEL_DIR missing"; return 1; }
  say "starting vLLM on loopback :$PORT (api key via VLLM_API_KEY env)"
  local run_path="$VLLM_VENV/bin:$PATH"
  local cuda_home="${CUDA_HOME:-}"
  if [[ -z "$cuda_home" && -d /usr/local/cuda ]]; then
    cuda_home=/usr/local/cuda
  fi
  if [[ -n "$cuda_home" && -d "$cuda_home/bin" && ":$run_path:" != *":$cuda_home/bin:"* ]]; then
    run_path="$run_path:$cuda_home/bin"
  fi
  # Build argv safely via Python so optional JSON/quoted flags never break quoting,
  # and pass the API key solely through VLLM_API_KEY (never on the command line).
  VIRTUAL_ENV="$VLLM_VENV" PATH="$run_path" CUDA_HOME="$cuda_home" \
  VLLM_API_KEY="$KEY" nohup "$VLLM_PY" - "$VLLM_BIN" "$MODEL_DIR" "$MODEL_ID" "$PORT" <<'PY' > "$LOG" 2>&1 &
import os, shlex, sys
vllm_bin, model_dir, model_id, port = sys.argv[1:5]
argv = [
    vllm_bin, "serve", model_dir,
    "--served-model-name", model_id,
    "--host", "127.0.0.1",
    "--port", port,
    "--max-model-len", os.environ.get("VLLM_MAX_LEN", "131072"),
]
dev = os.environ.get("VLLM_DEVICE", "").strip()
if dev:
    argv += ["--device", dev]
tp_sz = os.environ.get("VLLM_TP_SIZE", "").strip()
if tp_sz:
    argv += ["--tensor-parallel-size", tp_sz]
dtype = os.environ.get("VLLM_DTYPE", "").strip()
if dtype:
    argv += ["--dtype", dtype]
util = os.environ.get("VLLM_GPU_UTIL", "0.90").strip()
if util:
    argv += ["--gpu-memory-utilization", util]
attn = os.environ.get("VLLM_ATTENTION_BACKEND", "").strip()
if attn:
    argv += ["--attention-backend", attn]
kv = os.environ.get("VLLM_KV_DTYPE", "").strip()
if kv and kv != "auto":
    argv += ["--kv-cache-dtype", kv]
if os.environ.get("VLLM_MAX_SEQS"):
    argv += ["--max-num-seqs", os.environ["VLLM_MAX_SEQS"]]
if os.environ.get("VLLM_MAX_BATCHED_TOKENS"):
    argv += ["--max-num-batched-tokens", os.environ["VLLM_MAX_BATCHED_TOKENS"]]
if os.environ.get("VLLM_PREFIX_CACHE", "1") == "1":
    argv.append("--enable-prefix-caching")
tp = os.environ.get("VLLM_TOOL_PARSER", "").strip()
if tp:
    argv += ["--enable-auto-tool-choice", "--tool-call-parser", tp]
rp = os.environ.get("VLLM_REASONING_PARSER", "").strip()
if rp:
    argv += ["--reasoning-parser", rp]
if os.environ.get("VLLM_TRUST_REMOTE_CODE", "0") == "1":
    argv.append("--trust-remote-code")
extra = os.environ.get("VLLM_EXTRA_ARGS", "").strip()
if extra:
    argv += shlex.split(extra)
# Remove colabllm's wrapper-only VLLM_* config vars so vLLM doesn't emit unknown-env warnings.
for k in (
    "VLLM_VENV", "VLLM_PKG", "VLLM_EXTRA_INDEX_URL", "VLLM_PRE",
    "VLLM_DEVICE", "VLLM_DTYPE", "VLLM_TP_SIZE", "VLLM_ATTENTION_BACKEND",
    "VLLM_MAX_LEN", "VLLM_GPU_UTIL", "VLLM_KV_DTYPE", "VLLM_MAX_SEQS",
    "VLLM_MAX_BATCHED_TOKENS", "VLLM_PREFIX_CACHE", "VLLM_TOOL_PARSER",
    "VLLM_REASONING_PARSER", "VLLM_TRUST_REMOTE_CODE", "VLLM_EXTRA_ARGS",
):
    os.environ.pop(k, None)
if not os.environ.get("CUDA_HOME"):
    os.environ.pop("CUDA_HOME", None)
os.execv(vllm_bin, argv)
PY
  SERVER_PID=$!
  VLLM_PROC='vllm serve'
}
