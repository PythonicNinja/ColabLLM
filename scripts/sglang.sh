#!/usr/bin/env bash
# SGLang adapter, sourced by bootstrap.sh / serve.sh on the Colab VM only.
#
# Runs Blackwell NVFP4 / FP8 / BF16 models (e.g. RadixArk Qwen4-35B-A3B-NVFP4
# with NEXTN speculative decoding) inside an isolated /content/sglang-venv
# environment so its dependencies never clash with ExLlamaV3, vLLM, or Colab's
# base packages. API key is passed exclusively via a 0600 YAML --config file
# (never in process argv).
set -uo pipefail

SGLANG_VENV=${SGLANG_VENV:-/content/sglang-venv}
SGLANG_SRC_DIR=${SGLANG_SRC_DIR:-/content/sglang-src}
SGLANG_PYTHON=${SGLANG_PYTHON:-3.12}
SGLANG_PY=$SGLANG_VENV/bin/python
SGLANG_PKG=${SGLANG_PKG:-sglang[all]}
SGLANG_EXTRA_INDEX_URL=${SGLANG_EXTRA_INDEX_URL:-}
SGLANG_PRE=${SGLANG_PRE:-0}
SGLANG_REPO=${SGLANG_REPO:-}
SGLANG_REF=${SGLANG_REF:-}
SGLANG_COMMIT=${SGLANG_COMMIT:-}
SGLANG_TP_SIZE=${SGLANG_TP_SIZE:-1}
SGLANG_CONTEXT=${SGLANG_CONTEXT:-1048576}
SGLANG_MEM_FRACTION=${SGLANG_MEM_FRACTION:-0.85}
SGLANG_CHUNKED_PREFILL=${SGLANG_CHUNKED_PREFILL:-8192}
SGLANG_KV_DTYPE=${SGLANG_KV_DTYPE:-auto}
SGLANG_MAX_RUNNING=${SGLANG_MAX_RUNNING:-}
SGLANG_TOOL_PARSER=${SGLANG_TOOL_PARSER:-}
SGLANG_REASONING_PARSER=${SGLANG_REASONING_PARSER:-}
SGLANG_TRUST_REMOTE_CODE=${SGLANG_TRUST_REMOTE_CODE:-0}
SGLANG_EXTRA_ARGS=${SGLANG_EXTRA_ARGS:-}

sglang_fail() { say "!! SGLang: $*"; return 1; }

sglang_install() {
  status "stage=runtime"
  local spec_file="$SGLANG_VENV/.colabllm-sglang-spec"
  local want_spec="${SGLANG_PYTHON}|${SGLANG_REPO}|${SGLANG_REF}|${SGLANG_COMMIT}|${SGLANG_PKG}|${SGLANG_EXTRA_INDEX_URL}|${SGLANG_PRE}"
  local have_spec=""
  [[ -f "$spec_file" ]] && have_spec=$(cat "$spec_file" 2>/dev/null || true)
  local need_install=1
  local upgrading=0
  if [[ -x "$SGLANG_PY" ]] && "$SGLANG_PY" -c "import sglang" 2>/dev/null; then
    if [[ "$have_spec" == "$want_spec" ]]; then
      need_install=0
    else
      upgrading=1
    fi
  fi

  if [[ "$need_install" -eq 0 ]]; then
    say "sglang already installed: $("$SGLANG_PY" -c 'import sglang; print(getattr(sglang, "__version__", "?"))' 2>/dev/null)"
  else
    local t0
    t0=$(date +%s)
    local target_label="${SGLANG_REPO:+${SGLANG_REPO}@${SGLANG_COMMIT:-$SGLANG_REF}}"
    target_label="${target_label:-$SGLANG_PKG}"
    if [[ "$upgrading" -eq 1 ]]; then
      say "updating $SGLANG_VENV to $target_label"
    else
      say "creating $SGLANG_VENV and installing $target_label"
    fi

    if command -v uv >/dev/null 2>&1; then
      # Use Python 3.12 by default: SGLang pins outlines==0.1.11 -> outlines-core==0.1.26,
      # which publishes cp312 wheels on PyPI (no cp313 wheel, which would require rustc/cargo).
      local cur_py=""
      [[ -x "$SGLANG_PY" ]] && cur_py=$("$SGLANG_PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || true)
      if [[ ! -x "$SGLANG_PY" || "$cur_py" != "$SGLANG_PYTHON" ]]; then
        UV_SYSTEM_PYTHON=0 UV_PYTHON_DOWNLOADS=automatic \
          uv venv --clear --python "$SGLANG_PYTHON" "$SGLANG_VENV" \
          || { sglang_fail "uv venv --python $SGLANG_PYTHON failed"; return 1; }
      fi
    else
      [[ -x "$SGLANG_PY" ]] || python3 -m venv "$SGLANG_VENV" || { sglang_fail "venv creation failed"; return 1; }
      "$SGLANG_PY" -m pip install --no-cache-dir --upgrade pip || true
    fi

    if [[ -n "$SGLANG_REPO" ]]; then
      # Pinned source/PR install (pure-Python editable install of python/; native kernels come from prebuilt wheels)
      if [[ ! -d "$SGLANG_SRC_DIR/.git" ]]; then
        rm -rf "$SGLANG_SRC_DIR"
        git clone --filter=blob:none --no-checkout "$SGLANG_REPO" "$SGLANG_SRC_DIR" \
          || { sglang_fail "git clone $SGLANG_REPO failed"; return 1; }
      fi
      local fetch_ref="${SGLANG_REF:-HEAD}"
      local want_sha="${SGLANG_COMMIT:-FETCH_HEAD}"
      (
        cd "$SGLANG_SRC_DIR" \
          && git fetch --depth 1 origin "$fetch_ref" \
          && git checkout --detach "$want_sha"
      ) || { sglang_fail "git fetch/checkout ($fetch_ref / $want_sha) failed"; return 1; }
      if [[ -n "$SGLANG_COMMIT" ]]; then
        local got_sha
        got_sha=$(git -C "$SGLANG_SRC_DIR" rev-parse HEAD 2>/dev/null || true)
        [[ "$got_sha" == "$SGLANG_COMMIT" ]] || { sglang_fail "commit mismatch: got $got_sha, expected $SGLANG_COMMIT"; return 1; }
      fi
      if command -v uv >/dev/null 2>&1; then
        local uv_args=(pip install --python "$SGLANG_PY")
        [[ -n "$SGLANG_EXTRA_INDEX_URL" ]] && uv_args+=(--extra-index-url "$SGLANG_EXTRA_INDEX_URL" --index-strategy unsafe-best-match)
        [[ "$SGLANG_PRE" == "1" ]] && uv_args+=(--prerelease=allow)
        UV_SYSTEM_PYTHON=0 SGLANG_BUILD_RUST_EXTS="${SGLANG_BUILD_RUST_EXTS:-none}" \
          uv "${uv_args[@]}" -e "$SGLANG_SRC_DIR/python" huggingface-hub ninja \
          || { sglang_fail "uv pip install -e $SGLANG_SRC_DIR/python failed"; return 1; }
      else
        local pip_args=(-m pip install --no-cache-dir)
        [[ -n "$SGLANG_EXTRA_INDEX_URL" ]] && pip_args+=(--extra-index-url "$SGLANG_EXTRA_INDEX_URL")
        [[ "$SGLANG_PRE" == "1" ]] && pip_args+=(--pre)
        SGLANG_BUILD_RUST_EXTS="${SGLANG_BUILD_RUST_EXTS:-none}" \
          "$SGLANG_PY" "${pip_args[@]}" -e "$SGLANG_SRC_DIR/python" huggingface-hub ninja \
          || { sglang_fail "pip install -e $SGLANG_SRC_DIR/python failed"; return 1; }
      fi
    else
      if command -v uv >/dev/null 2>&1; then
        local uv_args=(pip install --python "$SGLANG_PY")
        [[ "$upgrading" -eq 1 ]] && uv_args+=(--upgrade)
        [[ -n "$SGLANG_EXTRA_INDEX_URL" ]] && uv_args+=(--extra-index-url "$SGLANG_EXTRA_INDEX_URL" --index-strategy unsafe-best-match)
        [[ "$SGLANG_PRE" == "1" ]] && uv_args+=(--prerelease=allow)
        uv "${uv_args[@]}" "$SGLANG_PKG" huggingface-hub ninja \
          || { sglang_fail "uv pip install failed"; return 1; }
      else
        local pip_args=(-m pip install --no-cache-dir)
        [[ "$upgrading" -eq 1 ]] && pip_args+=(--upgrade)
        [[ -n "$SGLANG_EXTRA_INDEX_URL" ]] && pip_args+=(--extra-index-url "$SGLANG_EXTRA_INDEX_URL")
        [[ "$SGLANG_PRE" == "1" ]] && pip_args+=(--pre)
        "$SGLANG_PY" "${pip_args[@]}" "$SGLANG_PKG" huggingface-hub ninja \
          || { sglang_fail "pip install failed"; return 1; }
      fi
    fi

    "$SGLANG_PY" -c "import sglang" || { sglang_fail "sglang still not importable after install"; return 1; }
    printf '%s\n' "$want_spec" > "$spec_file"
    say "sglang installed in $(( $(date +%s) - t0 ))s: $("$SGLANG_PY" -c 'import sglang; print(getattr(sglang, "__version__", "?"))' 2>/dev/null)"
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
    HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} "$SGLANG_PY" - <<'PY' || { sglang_fail "model download failed"; return 1; }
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
  [[ -f "$MODEL_DIR/config.json" ]] || { sglang_fail "no config.json in $MODEL_DIR"; return 1; }
}

sglang_start() {
  [[ -n "${KEY:-}" ]] || { sglang_fail "API key not initialized"; return 1; }
  [[ -x "$SGLANG_PY" ]] || { sglang_fail "$SGLANG_PY missing"; return 1; }
  [[ -d "$MODEL_DIR" ]] || { sglang_fail "model directory $MODEL_DIR missing"; return 1; }
  local auth_cfg="${SGLANG_AUTH_CONFIG:-/content/sglang-auth.yaml}"
  say "starting SGLang on loopback :$PORT (api key via 0600 --config $auth_cfg)"
  local run_path="$SGLANG_VENV/bin:$PATH"
  local cuda_home="${CUDA_HOME:-}"
  if [[ -z "$cuda_home" && -d /usr/local/cuda ]]; then
    cuda_home=/usr/local/cuda
  fi
  if [[ -n "$cuda_home" && -d "$cuda_home/bin" && ":$run_path:" != *":$cuda_home/bin:"* ]]; then
    run_path="$run_path:$cuda_home/bin"
  fi
  # Write API key to a 0600 YAML file so it never appears in process argv, then exec sglang.launch_server.
  VIRTUAL_ENV="$SGLANG_VENV" PATH="$run_path" CUDA_HOME="$cuda_home" \
  COLABLLM_SGLANG_KEY="$KEY" nohup "$SGLANG_PY" - "$SGLANG_PY" "$MODEL_DIR" "$MODEL_ID" "$PORT" "$auth_cfg" <<'PY' > "$LOG" 2>&1 &
import json, os, shlex, sys
sglang_py, model_dir, model_id, port, auth_cfg = sys.argv[1:6]
key = os.environ.pop("COLABLLM_SGLANG_KEY", "")
os.makedirs(os.path.dirname(auth_cfg) or ".", exist_ok=True)
fd = os.open(auth_cfg, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
try:
    os.write(fd, ("api-key: " + json.dumps(key) + "\n").encode("utf-8"))
finally:
    os.close(fd)
os.chmod(auth_cfg, 0o600)

argv = [
    sglang_py, "-m", "sglang.launch_server",
    "--model-path", model_dir,
    "--served-model-name", model_id,
    "--host", "127.0.0.1",
    "--port", port,
    "--config", auth_cfg,
]
tp_sz = os.environ.get("SGLANG_TP_SIZE", "").strip()
if tp_sz:
    argv += ["--tp-size", tp_sz]
ctx = os.environ.get("SGLANG_CONTEXT", "").strip()
if ctx:
    argv += ["--context-length", ctx]
mem_frac = os.environ.get("SGLANG_MEM_FRACTION", "").strip()
if mem_frac:
    argv += ["--mem-fraction-static", mem_frac]
chunk = os.environ.get("SGLANG_CHUNKED_PREFILL", "").strip()
if chunk:
    argv += ["--chunked-prefill-size", chunk]
kv = os.environ.get("SGLANG_KV_DTYPE", "").strip()
if kv and kv != "auto":
    argv += ["--kv-cache-dtype", kv]
max_req = os.environ.get("SGLANG_MAX_RUNNING", "").strip()
if max_req:
    argv += ["--max-running-requests", max_req]
tp = os.environ.get("SGLANG_TOOL_PARSER", "").strip()
if tp:
    argv += ["--tool-call-parser", tp]
rp = os.environ.get("SGLANG_REASONING_PARSER", "").strip()
if rp:
    argv += ["--reasoning-parser", rp]
if os.environ.get("SGLANG_TRUST_REMOTE_CODE", "0") == "1":
    argv.append("--trust-remote-code")
extra = os.environ.get("SGLANG_EXTRA_ARGS", "").strip()
if extra:
    argv += shlex.split(extra)
for k in (
    "SGLANG_VENV", "SGLANG_SRC_DIR", "SGLANG_PYTHON", "SGLANG_PKG", "SGLANG_EXTRA_INDEX_URL",
    "SGLANG_PRE", "SGLANG_REPO", "SGLANG_REF", "SGLANG_COMMIT",
    "SGLANG_TP_SIZE", "SGLANG_CONTEXT", "SGLANG_MEM_FRACTION",
    "SGLANG_CHUNKED_PREFILL", "SGLANG_KV_DTYPE", "SGLANG_MAX_RUNNING",
    "SGLANG_TOOL_PARSER", "SGLANG_REASONING_PARSER",
    "SGLANG_TRUST_REMOTE_CODE", "SGLANG_EXTRA_ARGS", "SGLANG_AUTH_CONFIG",
):
    os.environ.pop(k, None)
if not os.environ.get("CUDA_HOME"):
    os.environ.pop("CUDA_HOME", None)
os.execv(sglang_py, argv)
PY
  SERVER_PID=$!
  SGLANG_PROC='sglang.launch_server'
}
