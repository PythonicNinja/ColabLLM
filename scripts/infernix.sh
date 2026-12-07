#!/usr/bin/env bash
# Infernix adapter, sourced by bootstrap.sh / serve.sh on the Colab VM only.
#
# Builds Wallawalla47/Infernix (C++/CUDA sm_120a Blackwell single-GPU engine)
# from a pinned commit with CUDA 13.4 + Ninja + PDFium, downloads the .infernix
# + .ngram artifacts, and launches infernix-serve on loopback behind
# status_proxy.py (which enforces Bearer auth and serves /v1/status & /slots).
set -uo pipefail

INFERNIX_REPO=${INFERNIX_REPO:-https://github.com/Wallawalla47/Infernix.git}
INFERNIX_COMMIT=${INFERNIX_COMMIT:-ec64030886d223e953c2d341a74235d3805271d0}
INFERNIX_SRC_DIR=${INFERNIX_SRC_DIR:-/content/Infernix}
INFERNIX_BUILD_DIR=${INFERNIX_BUILD_DIR:-/content/infernix-build}
INFERNIX_BIN=${INFERNIX_BIN:-$INFERNIX_BUILD_DIR/apps/infernix-serve}
INFERNIX_PDFIUM_DIR=${INFERNIX_PDFIUM_DIR:-/opt/pdfium}
INFERNIX_PDFIUM_URL=${INFERNIX_PDFIUM_URL:-https://github.com/bblanchon/pdfium-binaries/releases/download/chromium%2F8152/pdfium-linux-x64.tgz}
INFERNIX_PDFIUM_SHA256=${INFERNIX_PDFIUM_SHA256:-384ab5c51882408a143a21f9c14dcd2caf1f75280ae41c554d0489b46c3dba9f}
INFERNIX_CUDA_MIN_MINOR=${INFERNIX_CUDA_MIN_MINOR:-4}
INFERNIX_CUDA_ARCH=${INFERNIX_CUDA_ARCH:-120a}
INFERNIX_MODEL_FILE=${INFERNIX_MODEL_FILE:-}
INFERNIX_NGRAM_FILE=${INFERNIX_NGRAM_FILE:-}
INFERNIX_NGRAM_RESIDENCY=${INFERNIX_NGRAM_RESIDENCY:-ram}
INFERNIX_CONTEXT=${INFERNIX_CONTEXT:-auto}
INFERNIX_CONCURRENCY=${INFERNIX_CONCURRENCY:-2}
INFERNIX_KV_DTYPE=${INFERNIX_KV_DTYPE:-int8}
INFERNIX_SPEC=${INFERNIX_SPEC:-dflash2}
INFERNIX_DRAFT_TOKENS=${INFERNIX_DRAFT_TOKENS:-auto}
INFERNIX_LM_HEAD_DRAFT=${INFERNIX_LM_HEAD_DRAFT:-1}
INFERNIX_VISION=${INFERNIX_VISION:-1}
INFERNIX_PRESERVE_THINKING=${INFERNIX_PRESERVE_THINKING:-1}
INFERNIX_EXTRA_ARGS=${INFERNIX_EXTRA_ARGS:-}

infernix_fail() { say "!! Infernix: $*"; return 1; }

_infernix_find_cuda134() {
  local cand
  for cand in /usr/local/cuda-13.4 /usr/local/cuda-13.5 /usr/local/cuda; do
    if [[ -x "$cand/bin/nvcc" ]]; then
      local ver
      ver=$("$cand/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' | head -n 1 || true)
      local maj="${ver%%.*}"
      local min="${ver#*.}"
      if [[ "$maj" =~ ^[0-9]+$ && "$min" =~ ^[0-9]+$ ]]; then
        if (( maj > 13 || (maj == 13 && min >= INFERNIX_CUDA_MIN_MINOR) )); then
          printf '%s\n' "$cand"
          return 0
        fi
      fi
    fi
  done
  return 1
}

_infernix_ensure_cuda134() {
  local found
  found=$(_infernix_find_cuda134 || true)
  if [[ -n "$found" ]]; then
    say "CUDA toolkit ready: $found ($("$found/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -n 1))"
    INFERNIX_CUDA_HOME="$found"
    return 0
  fi
  say "installing CUDA 13.4 toolkit (Infernix CMake requires CUDA >= 13.4 for sm_${INFERNIX_CUDA_ARCH})"
  local t0
  t0=$(date +%s)
  local keyring="/tmp/cuda-keyring_1.1-1_all.deb"
  curl -fsSL -o "$keyring" \
    "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb" \
    || { infernix_fail "failed to download NVIDIA cuda-keyring"; return 1; }
  dpkg -i "$keyring" >/dev/null 2>&1 || { infernix_fail "dpkg -i cuda-keyring failed"; return 1; }
  rm -f "$keyring"
  DEBIAN_FRONTEND=noninteractive apt-get update -qq \
    || { infernix_fail "apt-get update failed"; return 1; }
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-toolkit-13-4 \
    || { infernix_fail "apt-get install cuda-toolkit-13-4 failed"; return 1; }
  # Optional minor-version forward compat for earlier CUDA 13 host drivers (non-fatal)
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-compat-13-4 >/dev/null 2>&1 || true
  found=$(_infernix_find_cuda134 || true)
  [[ -n "$found" ]] || { infernix_fail "nvcc >= 13.4 still not found after installing cuda-toolkit-13-4"; return 1; }
  INFERNIX_CUDA_HOME="$found"
  say "CUDA 13.4 toolkit installed in $(( $(date +%s) - t0 ))s ($found)"
}

infernix_install() {
  status "stage=runtime"
  local spec_file="$INFERNIX_BUILD_DIR/.colabllm-infernix-spec"
  local want_spec="${INFERNIX_REPO}|${INFERNIX_COMMIT}|${INFERNIX_CUDA_ARCH}"
  local have_spec=""
  [[ -f "$spec_file" ]] && have_spec=$(cat "$spec_file" 2>/dev/null || true)

  if [[ -x "$INFERNIX_BIN" && "$have_spec" == "$want_spec" ]]; then
    say "infernix-serve already built: $INFERNIX_COMMIT ($INFERNIX_BIN)"
  else
    local t0
    t0=$(date +%s)
    _infernix_ensure_cuda134 || return 1

    say "installing Infernix Linux build dependencies"
    DEBIAN_FRONTEND=noninteractive apt-get update -qq \
      || { infernix_fail "apt-get update failed"; return 1; }
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build pkg-config \
      libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
      libjpeg-turbo8-dev libcurl4-openssl-dev \
      || { infernix_fail "apt-get install build deps failed"; return 1; }

    # Optional PDFium library for PDF inputs (SHA-256 verified)
    local pdfium_cmake_arg=()
    if [[ -f "$INFERNIX_PDFIUM_DIR/lib/libpdfium.so" ]]; then
      pdfium_cmake_arg=("-DPDFIUM_ROOT=$INFERNIX_PDFIUM_DIR")
    elif [[ -n "$INFERNIX_PDFIUM_URL" ]]; then
      say "downloading PDFium -> $INFERNIX_PDFIUM_DIR"
      local ptmp="/tmp/infernix-pdfium.tgz"
      if curl -fsSL -o "$ptmp" "$INFERNIX_PDFIUM_URL"; then
        if [[ -z "$INFERNIX_PDFIUM_SHA256" ]] || echo "$INFERNIX_PDFIUM_SHA256  $ptmp" | sha256sum -c - >/dev/null 2>&1; then
          mkdir -p "$INFERNIX_PDFIUM_DIR"
          tar -xzf "$ptmp" -C "$INFERNIX_PDFIUM_DIR" \
            && pdfium_cmake_arg=("-DPDFIUM_ROOT=$INFERNIX_PDFIUM_DIR") \
            || say "warn: PDFium extract failed; building without PDF support"
        else
          say "warn: PDFium SHA-256 mismatch; building without PDF support"
        fi
        rm -f "$ptmp"
      else
        say "warn: PDFium download failed; building without PDF support"
      fi
    fi

    say "fetching $INFERNIX_REPO @ ${INFERNIX_COMMIT:0:12}"
    if [[ ! -d "$INFERNIX_SRC_DIR/.git" ]]; then
      rm -rf "$INFERNIX_SRC_DIR"
      git clone --filter=blob:none --no-checkout "$INFERNIX_REPO" "$INFERNIX_SRC_DIR" \
        || { infernix_fail "git clone $INFERNIX_REPO failed"; return 1; }
    fi
    (
      cd "$INFERNIX_SRC_DIR" \
        && git fetch --depth 1 origin "$INFERNIX_COMMIT" \
        && git checkout --detach "$INFERNIX_COMMIT"
    ) || (
      cd "$INFERNIX_SRC_DIR" \
        && git fetch origin \
        && git checkout --detach "$INFERNIX_COMMIT"
    ) || { infernix_fail "git checkout $INFERNIX_COMMIT failed"; return 1; }
    local got_sha
    got_sha=$(git -C "$INFERNIX_SRC_DIR" rev-parse HEAD 2>/dev/null || true)
    [[ "$got_sha" == "$INFERNIX_COMMIT" ]] || { infernix_fail "commit mismatch: got $got_sha, expected $INFERNIX_COMMIT"; return 1; }

    say "configuring & compiling infernix-serve (Release, sm_${INFERNIX_CUDA_ARCH}, CUDA $INFERNIX_CUDA_HOME)"
    mkdir -p "$INFERNIX_BUILD_DIR"
    CUDA_HOME="$INFERNIX_CUDA_HOME" \
    CUDACXX="$INFERNIX_CUDA_HOME/bin/nvcc" \
    PATH="$INFERNIX_CUDA_HOME/bin:$PATH" \
    cmake -S "$INFERNIX_SRC_DIR" -B "$INFERNIX_BUILD_DIR" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES="$INFERNIX_CUDA_ARCH" \
      -DINFERNIX_BUILD_APPS=ON \
      -DBUILD_TESTING=OFF \
      -DINFERNIX_BUILD_BENCHMARKS=OFF \
      "${pdfium_cmake_arg[@]}" \
      || { infernix_fail "cmake configure failed"; return 1; }

    CUDA_HOME="$INFERNIX_CUDA_HOME" \
    CUDACXX="$INFERNIX_CUDA_HOME/bin/nvcc" \
    PATH="$INFERNIX_CUDA_HOME/bin:$PATH" \
    cmake --build "$INFERNIX_BUILD_DIR" --parallel --target infernix infernix-serve \
      || { infernix_fail "cmake build failed"; return 1; }

    [[ -x "$INFERNIX_BIN" ]] || { infernix_fail "$INFERNIX_BIN missing after build"; return 1; }
    printf '%s\n' "$want_spec" > "$spec_file"
    say "Infernix built in $(( $(date +%s) - t0 ))s: $INFERNIX_BIN"
  fi

  status "stage=weights"
  [[ -n "$INFERNIX_MODEL_FILE" ]] || { infernix_fail "INFERNIX_MODEL_FILE not set"; return 1; }
  local want="$MODEL_REPO@$MODEL_REVISION"
  if [[ -f "$MODEL_DIR/$INFERNIX_MODEL_FILE" ]] && [[ "$(cat "$MODEL_DIR/.colabllm-revision" 2>/dev/null)" = "$want" ]]; then
    say "weights already present: $want in $MODEL_DIR"
  else
    say "downloading $want -> $MODEL_DIR"
    local t0
    t0=$(date +%s)
    mkdir -p "$MODEL_DIR"
    HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} \
    MODEL_REPO="$MODEL_REPO" \
    MODEL_REVISION="$MODEL_REVISION" \
    MODEL_DIR="$MODEL_DIR" \
    INFERNIX_MODEL_FILE="$INFERNIX_MODEL_FILE" \
    INFERNIX_NGRAM_FILE="$INFERNIX_NGRAM_FILE" \
    python3 - <<'PY' || { infernix_fail "model download failed"; return 1; }
import os
from huggingface_hub import snapshot_download
patterns = [os.environ["INFERNIX_MODEL_FILE"], "config.json"]
ng = os.environ.get("INFERNIX_NGRAM_FILE", "").strip()
if ng:
    patterns.append(ng)
p = snapshot_download(
    repo_id=os.environ["MODEL_REPO"],
    revision=os.environ["MODEL_REVISION"],
    local_dir=os.environ["MODEL_DIR"],
    allow_patterns=patterns,
    max_workers=8,
)
print("snapshot at", p)
PY
    [[ -f "$MODEL_DIR/$INFERNIX_MODEL_FILE" ]] && echo "$want" > "$MODEL_DIR/.colabllm-revision"
    say "weights in $(( $(date +%s) - t0 ))s"
  fi
  [[ -f "$MODEL_DIR/$INFERNIX_MODEL_FILE" ]] || { infernix_fail "missing $MODEL_DIR/$INFERNIX_MODEL_FILE"; return 1; }
  if [[ -n "$INFERNIX_NGRAM_FILE" ]]; then
    [[ -f "$MODEL_DIR/$INFERNIX_NGRAM_FILE" ]] || { infernix_fail "missing $MODEL_DIR/$INFERNIX_NGRAM_FILE"; return 1; }
  fi
}

infernix_start() {
  [[ -x "$INFERNIX_BIN" ]] || { infernix_fail "$INFERNIX_BIN missing"; return 1; }
  [[ -n "$INFERNIX_MODEL_FILE" && -f "$MODEL_DIR/$INFERNIX_MODEL_FILE" ]] \
    || { infernix_fail "model artifact $MODEL_DIR/$INFERNIX_MODEL_FILE missing"; return 1; }
  local cuda_home
  cuda_home=$(_infernix_find_cuda134 || echo "${CUDA_HOME:-/usr/local/cuda-13.4}")
  local ld_extra=""
  [[ -d "$cuda_home/compat" ]] && ld_extra="${ld_extra:+$ld_extra:}$cuda_home/compat"
  [[ -d "$cuda_home/lib64" ]] && ld_extra="${ld_extra:+$ld_extra:}$cuda_home/lib64"
  [[ -d "$INFERNIX_PDFIUM_DIR/lib" ]] && ld_extra="${ld_extra:+$ld_extra:}$INFERNIX_PDFIUM_DIR/lib"
  local run_ld="${ld_extra}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

  say "starting infernix-serve on loopback :$PORT (spec=$INFERNIX_SPEC kv=$INFERNIX_KV_DTYPE ctx=$INFERNIX_CONTEXT ngram=$INFERNIX_NGRAM_RESIDENCY vision=$INFERNIX_VISION)"
  LD_LIBRARY_PATH="$run_ld" \
  INFERNIX_NGRAM_FILE="$INFERNIX_NGRAM_FILE" \
  INFERNIX_NGRAM_RESIDENCY="$INFERNIX_NGRAM_RESIDENCY" \
  INFERNIX_CONTEXT="$INFERNIX_CONTEXT" \
  INFERNIX_CONCURRENCY="$INFERNIX_CONCURRENCY" \
  INFERNIX_KV_DTYPE="$INFERNIX_KV_DTYPE" \
  INFERNIX_SPEC="$INFERNIX_SPEC" \
  INFERNIX_DRAFT_TOKENS="$INFERNIX_DRAFT_TOKENS" \
  INFERNIX_LM_HEAD_DRAFT="$INFERNIX_LM_HEAD_DRAFT" \
  INFERNIX_VISION="$INFERNIX_VISION" \
  INFERNIX_PRESERVE_THINKING="$INFERNIX_PRESERVE_THINKING" \
  INFERNIX_EXTRA_ARGS="$INFERNIX_EXTRA_ARGS" \
  nohup python3 - "$INFERNIX_BIN" "$MODEL_DIR/$INFERNIX_MODEL_FILE" "$MODEL_ID" "$PORT" "$MODEL_DIR" <<'PY' > "$LOG" 2>&1 &
import os, shlex, sys
bin_path, model_file, model_id, port, model_dir = sys.argv[1:6]
argv = [
    bin_path,
    model_file,
    "--model-id", model_id,
    "--host", "127.0.0.1",
    "--port", port,
]
ng = os.environ.get("INFERNIX_NGRAM_FILE", "").strip()
if ng:
    ng_path = ng if os.path.isabs(ng) else os.path.join(model_dir, ng)
    argv += ["--ngram-volume", ng_path]
    ng_res = os.environ.get("INFERNIX_NGRAM_RESIDENCY", "ram").strip()
    if ng_res:
        argv += ["--ngram-residency", ng_res]
ctx = os.environ.get("INFERNIX_CONTEXT", "auto").strip()
if ctx:
    argv += ["--max-context", ctx]
conc = os.environ.get("INFERNIX_CONCURRENCY", "").strip()
if conc:
    argv += ["--max-concurrency", conc]
kv = os.environ.get("INFERNIX_KV_DTYPE", "int8").strip()
if kv:
    argv += ["--kv-dtype", kv]
spec = os.environ.get("INFERNIX_SPEC", "").strip()
if spec:
    argv += ["--spec", spec]
draft_toks = os.environ.get("INFERNIX_DRAFT_TOKENS", "").strip()
if draft_toks and spec != "off":
    argv += ["--draft-tokens", draft_toks]
if os.environ.get("INFERNIX_LM_HEAD_DRAFT", "0") == "1" and spec != "off":
    argv.append("--lm-head-draft")
if os.environ.get("INFERNIX_VISION", "0") == "1":
    argv.append("--vision")
if os.environ.get("INFERNIX_PRESERVE_THINKING", "1") == "1":
    argv.append("--preserve-thinking")
extra = os.environ.get("INFERNIX_EXTRA_ARGS", "").strip()
if extra:
    argv += shlex.split(extra)
for k in (
    "INFERNIX_REPO", "INFERNIX_COMMIT", "INFERNIX_SRC_DIR", "INFERNIX_BUILD_DIR",
    "INFERNIX_BIN", "INFERNIX_PDFIUM_DIR", "INFERNIX_PDFIUM_URL", "INFERNIX_PDFIUM_SHA256",
    "INFERNIX_CUDA_MIN_MINOR", "INFERNIX_CUDA_ARCH", "INFERNIX_MODEL_FILE",
    "INFERNIX_NGRAM_FILE", "INFERNIX_NGRAM_RESIDENCY", "INFERNIX_CONTEXT",
    "INFERNIX_CONCURRENCY", "INFERNIX_KV_DTYPE", "INFERNIX_SPEC",
    "INFERNIX_DRAFT_TOKENS", "INFERNIX_LM_HEAD_DRAFT", "INFERNIX_VISION",
    "INFERNIX_PRESERVE_THINKING", "INFERNIX_EXTRA_ARGS",
):
    os.environ.pop(k, None)
os.execv(bin_path, argv)
PY
  SERVER_PID=$!
  INFERNIX_PROC='infernix-serve'
}
