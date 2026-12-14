#!/usr/bin/env bash
# colabllm: NInfer (ninfer-serve) adapter, sourced by bootstrap.sh and serve.sh on the VM.
#
# Runs NInfer v3 (.ninfer) artifacts (e.g. DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M + DSpark)
# on Blackwell G4 (sm_120a) behind status_proxy.py (Bearer auth, /v1/status, /slots):
#   - Tries SHA-256-verified prebuilt Linux x64 CUDA 13.4 archive first (~15s); automatically
#     falls back to a pinned native Ubuntu 24.04 sm_120a build if host glibc is older than
#     the Debian 13 release build, then deletes source/build trees before downloading weights
#   - Supports multi-part .ninfer + .part-XXXX artifacts with optional /dev/shm tmpfs split
#     (NINFER_SHM_FILES) so 223+ GiB models leave ~40 GiB free on Colab's 236 GiB disk
#   - Raises ulimit -l unlimited for --expert-residency host pinned memory (106+ GiB)
set -uo pipefail

NINFER_REPO=${NINFER_REPO:-https://github.com/iamwavecut/ninfer-all.git}
NINFER_COMMIT=${NINFER_COMMIT:-}
NINFER_TAG=${NINFER_TAG:-}
NINFER_BIN_URL=${NINFER_BIN_URL:-}
NINFER_BIN_SHA256=${NINFER_BIN_SHA256:-}
NINFER_CUDA_MIN_MINOR=${NINFER_CUDA_MIN_MINOR:-4}
NINFER_CUDA_ARCH=${NINFER_CUDA_ARCH:-120a}
NINFER_DIR=${NINFER_DIR:-/content/ninfer}
NINFER_SRC_DIR=${NINFER_SRC_DIR:-/content/ninfer-src}
NINFER_BUILD_DIR=${NINFER_BUILD_DIR:-/content/ninfer-build}
NINFER_SHM_ROOT=${NINFER_SHM_ROOT:-/dev/shm/colabllm-ninfer}
NINFER_BIN=${NINFER_BIN:-}
NINFER_MODEL_FILE=${NINFER_MODEL_FILE:-}
NINFER_NGRAM_FILE=${NINFER_NGRAM_FILE:-}
NINFER_SHM_FILES=${NINFER_SHM_FILES:-}
NINFER_EXPERT_RESIDENCY=${NINFER_EXPERT_RESIDENCY:-host}
NINFER_NGRAM_RESIDENCY=${NINFER_NGRAM_RESIDENCY:-disk}
NINFER_CONTEXT=${NINFER_CONTEXT:-131072}
NINFER_CONCURRENCY=${NINFER_CONCURRENCY:-2}
NINFER_SPEC=${NINFER_SPEC:-dspark}
NINFER_DRAFT_TOKENS=${NINFER_DRAFT_TOKENS:-3}
NINFER_DRAFT_CONFIDENCE=${NINFER_DRAFT_CONFIDENCE:-}
NINFER_VISION=${NINFER_VISION:-0}
NINFER_EXTRA_ARGS=${NINFER_EXTRA_ARGS:-}
NINFER_MIN_DISK_GIB=${NINFER_MIN_DISK_GIB:-198}
NINFER_MIN_VRAM_GIB=${NINFER_MIN_VRAM_GIB:-88}
NINFER_MIN_SHM_GIB=${NINFER_MIN_SHM_GIB:-0}

NINFER_PROC='ninfer-serv[e]'

ninfer_fail() { say "!! NInfer: $*"; return 1; }

ninfer_dir_gib() {
  local d=$1
  if [[ -d "$d" ]]; then
    du -sBG "$d" 2>/dev/null | awk '{gsub(/G/,"",$1); print int($1)}'
  else
    echo 0
  fi
}

ninfer_avail_gib() {
  python3 - "$1" <<'PY' 2>/dev/null || echo 0
import shutil, sys
print(shutil.disk_usage(sys.argv[1]).free // (1024 ** 3))
PY
}

ninfer_find_server() {
  if [[ -n "${NINFER_BIN:-}" && -x "$NINFER_BIN" ]]; then
    printf '%s\n' "$NINFER_BIN"
    return 0
  fi
  find "$NINFER_DIR" -maxdepth 4 -type f -name 'ninfer-serve' -perm -111 2>/dev/null | head -1
}

_ninfer_find_cuda134() {
  local cand
  for cand in /usr/local/cuda-13.4 /usr/local/cuda-13.5 /usr/local/cuda; do
    if [[ -x "$cand/bin/nvcc" ]]; then
      local ver maj min
      ver=$("$cand/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}' | head -n 1 || true)
      maj="${ver%%.*}"
      min="${ver#*.}"
      if [[ "$maj" =~ ^[0-9]+$ && "$min" =~ ^[0-9]+$ ]]; then
        if (( maj > 13 || (maj == 13 && min >= NINFER_CUDA_MIN_MINOR) )); then
          printf '%s\n' "$cand"
          return 0
        fi
      fi
    fi
  done
  return 1
}

_ninfer_ensure_cuda_repo() {
  if [[ ! -f /etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list && ! -f /usr/share/keyrings/cuda-archive-keyring.gpg ]]; then
    local keyring="/tmp/cuda-keyring_1.1-1_all.deb"
    curl -fsSL -o "$keyring" \
      "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb" \
      || return 1
    dpkg -i "$keyring" >/dev/null 2>&1 || { rm -f "$keyring"; return 1; }
    rm -f "$keyring"
  fi
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
}

_ninfer_ensure_cuda_compat() {
  [[ -d /usr/local/cuda-13.4/compat ]] && return 0
  if _ninfer_ensure_cuda_repo >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-compat-13-4 >/dev/null 2>&1 || true
  fi
}

_ninfer_ensure_cuda134() {
  local found
  found=$(_ninfer_find_cuda134 || true)
  if [[ -n "$found" ]]; then
    say "CUDA toolkit ready: $found ($("$found/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -n 1))"
    NINFER_CUDA_HOME="$found"
    _ninfer_ensure_cuda_compat
    return 0
  fi
  say "installing CUDA 13.4 toolkit (required for NInfer sm_${NINFER_CUDA_ARCH} build)"
  local t0; t0=$(date +%s)
  _ninfer_ensure_cuda_repo || { ninfer_fail "failed to add NVIDIA CUDA apt repository"; return 1; }
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-toolkit-13-4 \
    || { ninfer_fail "apt-get install cuda-toolkit-13-4 failed"; return 1; }
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-compat-13-4 >/dev/null 2>&1 || true
  found=$(_ninfer_find_cuda134 || true)
  [[ -n "$found" ]] || { ninfer_fail "nvcc >= 13.4 still not found after installing cuda-toolkit-13-4"; return 1; }
  NINFER_CUDA_HOME="$found"
  say "CUDA 13.4 toolkit installed in $(( $(date +%s) - t0 ))s ($found)"
}

ninfer_preflight() {
  local want="$MODEL_REPO@$MODEL_REVISION model=$NINFER_MODEL_FILE ngram=$NINFER_NGRAM_FILE shm=$NINFER_SHM_FILES"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    ninfer_fail "nvidia-smi not found (GPU required)"
    return 1
  fi
  local vram_mib total_gib gpu_name driver
  vram_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
  gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r')
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r')
  [[ "$vram_mib" =~ ^[0-9]+$ ]] || { ninfer_fail "cannot read GPU VRAM"; return 1; }
  total_gib=$(( vram_mib / 1024 ))
  if (( total_gib < NINFER_MIN_VRAM_GIB )); then
    ninfer_fail "GPU ${gpu_name:-unknown} has ${total_gib} GiB VRAM; need >= ${NINFER_MIN_VRAM_GIB} GiB"
    return 1
  fi
  say "GPU preflight ok: ${gpu_name:-GPU} (${total_gib} GiB VRAM, driver ${driver:-?})"

  local check_root="$MODEL_DIR"
  while [[ ! -d "$check_root" && "$check_root" != "/" ]]; do
    check_root=$(dirname "$check_root")
  done
  local free_disk existing_disk eff_disk
  free_disk=$(df -BG --output=avail "$check_root" 2>/dev/null | tail -1 | tr -dc '0-9')
  [[ "$free_disk" =~ ^[0-9]+$ ]] || { ninfer_fail "cannot determine free disk under $check_root"; return 1; }
  existing_disk=$(ninfer_dir_gib "$MODEL_DIR")
  eff_disk=$(( free_disk + existing_disk ))
  if [[ "$(cat "$MODEL_DIR/.colabllm-revision" 2>/dev/null)" != "$want" ]] && (( eff_disk < NINFER_MIN_DISK_GIB )); then
    ninfer_fail "need ${NINFER_MIN_DISK_GIB} GiB disk under $check_root (free ${free_disk} + cached ${existing_disk} = ${eff_disk} GiB); enable Flush all to clear old models first"
    return 1
  fi
  say "disk preflight ok: ${free_disk} GiB free (+${existing_disk} GiB cached in $MODEL_DIR)"

  # Reclaim stale /dev/shm tmpfs files from a DIFFERENT model on hot-swap
  local keep_shm=""
  [[ -n "$NINFER_SHM_FILES" ]] && keep_shm="$(basename "$MODEL_DIR")"
  if [[ -d "$NINFER_SHM_ROOT" ]]; then
    local entry
    for entry in "$NINFER_SHM_ROOT"/*; do
      [[ -e "$entry" ]] || continue
      if [[ -z "$keep_shm" || "$(basename "$entry")" != "$keep_shm" ]]; then
        say "releasing stale /dev/shm cache from previous model: $entry"
        rm -rf "$entry" 2>/dev/null || true
      fi
    done
  fi

  if [[ -n "$NINFER_SHM_FILES" && "$NINFER_MIN_SHM_GIB" -gt 0 ]]; then
    local shm_dir="$NINFER_SHM_ROOT/$(basename "$MODEL_DIR")"
    local free_shm existing_shm eff_shm
    free_shm=$(df -BG --output=avail /dev/shm 2>/dev/null | tail -1 | tr -dc '0-9')
    [[ "$free_shm" =~ ^[0-9]+$ ]] || { ninfer_fail "cannot determine /dev/shm free space"; return 1; }
    existing_shm=$(ninfer_dir_gib "$shm_dir")
    eff_shm=$(( free_shm + existing_shm ))
    if (( eff_shm < NINFER_MIN_SHM_GIB )); then
      ninfer_fail "need ${NINFER_MIN_SHM_GIB} GiB in /dev/shm for split files ($NINFER_SHM_FILES); found ${eff_shm} GiB"
      return 1
    fi
    say "/dev/shm preflight ok: ${free_shm} GiB free (+${existing_shm} GiB cached in $shm_dir)"
  fi
}

_ninfer_try_prebuilt() {
  [[ -n "$NINFER_BIN_URL" && -n "$NINFER_BIN_SHA256" ]] || return 1
  local t0; t0=$(date +%s)
  if ! command -v zstd >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 || true
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends zstd >/dev/null 2>&1 || return 1
  fi
  local arch="/tmp/ninfer-${NINFER_TAG:-prebuilt}.tar.zst"
  say "downloading NInfer prebuilt archive (${NINFER_TAG:-pinned})..."
  curl -fsSL -o "$arch" "$NINFER_BIN_URL" || { rm -f "$arch"; say "warn: prebuilt archive download failed; falling back to source build"; return 1; }
  if ! echo "$NINFER_BIN_SHA256  $arch" | sha256sum -c --status -; then
    rm -f "$arch"
    ninfer_fail "prebuilt archive SHA-256 mismatch"
    return 2
  fi
  say "NInfer archive verified (${NINFER_BIN_SHA256:0:16})"
  rm -rf "$NINFER_DIR"
  mkdir -p "$NINFER_DIR"
  if ! tar --zstd -xf "$arch" -C "$NINFER_DIR"; then
    rm -f "$arch"
    say "warn: prebuilt archive extract failed; falling back to source build"
    return 1
  fi
  rm -f "$arch"
  local srv; srv=$(ninfer_find_server)
  if [[ -x "$srv" ]] && "$srv" --version >/dev/null 2>&1; then
    _ninfer_ensure_cuda_compat
    say "NInfer prebuilt ready at $srv in $(( $(date +%s) - t0 ))s ($("$srv" --version 2>&1 | head -n 1))"
    return 0
  fi
  local err
  err=$("$srv" --version 2>&1 | head -n 2 || true)
  say "prebuilt binary incompatible with host glibc/libs (${err:-unknown}); falling back to native source build"
  rm -rf "$NINFER_DIR"
  return 1
}

_ninfer_build_source() {
  [[ -n "$NINFER_COMMIT" ]] || { ninfer_fail "NINFER_COMMIT is required for source build"; return 1; }
  local t0; t0=$(date +%s)
  _ninfer_ensure_cuda134 || return 1

  say "installing NInfer Ubuntu 24.04 build dependencies"
  DEBIAN_FRONTEND=noninteractive apt-get update -qq \
    || { ninfer_fail "apt-get update failed"; return 1; }
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    build-essential gcc-13 g++-13 cmake ninja-build pkg-config \
    meson nasm zlib1g-dev libzstd-dev ca-certificates curl \
    || { ninfer_fail "apt-get install build deps failed"; return 1; }

  say "fetching $NINFER_REPO @ ${NINFER_COMMIT:0:12}"
  if [[ ! -d "$NINFER_SRC_DIR/.git" ]]; then
    rm -rf "$NINFER_SRC_DIR"
    git clone --filter=blob:none --no-checkout "$NINFER_REPO" "$NINFER_SRC_DIR" \
      || { ninfer_fail "git clone $NINFER_REPO failed"; return 1; }
  fi
  (
    cd "$NINFER_SRC_DIR" \
      && git fetch --depth 1 origin "$NINFER_COMMIT" \
      && git checkout --detach "$NINFER_COMMIT"
  ) || (
    cd "$NINFER_SRC_DIR" \
      && git fetch origin \
      && git checkout --detach "$NINFER_COMMIT"
  ) || { ninfer_fail "git checkout $NINFER_COMMIT failed"; return 1; }
  local got_sha
  got_sha=$(git -C "$NINFER_SRC_DIR" rev-parse HEAD 2>/dev/null || true)
  [[ "$got_sha" == "$NINFER_COMMIT" ]] || { ninfer_fail "commit mismatch: got $got_sha, expected $NINFER_COMMIT"; return 1; }

  if [[ -x "$NINFER_SRC_DIR/scripts/fetch-media-sources.sh" ]]; then
    say "fetching NInfer media library sources (SHA-256 verified)"
    (cd "$NINFER_SRC_DIR" && bash scripts/fetch-media-sources.sh) \
      || { ninfer_fail "fetch-media-sources.sh failed"; return 1; }
  fi

  local jobs
  jobs=$(nproc 2>/dev/null || echo 4)
  (( jobs > 12 )) && jobs=12
  say "configuring & compiling ninfer-serve (Release, sm_${NINFER_CUDA_ARCH}, CUDA $NINFER_CUDA_HOME, -j$jobs)"
  rm -rf "$NINFER_BUILD_DIR"
  mkdir -p "$NINFER_BUILD_DIR"
  CC=/usr/bin/gcc-13 \
  CXX=/usr/bin/g++-13 \
  CUDAHOSTCXX=/usr/bin/g++-13 \
  CUDA_HOME="$NINFER_CUDA_HOME" \
  CUDACXX="$NINFER_CUDA_HOME/bin/nvcc" \
  PATH="$NINFER_CUDA_HOME/bin:$PATH" \
  cmake -S "$NINFER_SRC_DIR" -B "$NINFER_BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
    -DCMAKE_CUDA_COMPILER="$NINFER_CUDA_HOME/bin/nvcc" \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
    -DCMAKE_CUDA_ARCHITECTURES="$NINFER_CUDA_ARCH" \
    -DNINFER_BUILD_APPS=ON \
    -DBUILD_TESTING=OFF \
    -DNINFER_BUILD_BENCHMARKS=OFF \
    || { ninfer_fail "cmake configure failed"; return 1; }

  CC=/usr/bin/gcc-13 \
  CXX=/usr/bin/g++-13 \
  CUDAHOSTCXX=/usr/bin/g++-13 \
  CUDA_HOME="$NINFER_CUDA_HOME" \
  CUDACXX="$NINFER_CUDA_HOME/bin/nvcc" \
  PATH="$NINFER_CUDA_HOME/bin:$PATH" \
  cmake --build "$NINFER_BUILD_DIR" --parallel "$jobs" --target ninfer-serve \
    || { ninfer_fail "cmake build failed"; return 1; }

  local built_bin="$NINFER_BUILD_DIR/apps/ninfer-serve"
  [[ -x "$built_bin" ]] || { ninfer_fail "$built_bin missing after build"; return 1; }
  rm -rf "$NINFER_DIR"
  mkdir -p "$NINFER_DIR"
  cp -a "$built_bin" "$NINFER_DIR/ninfer-serve"
  [[ -d "$NINFER_BUILD_DIR/apps/help" ]] && cp -a "$NINFER_BUILD_DIR/apps/help" "$NINFER_DIR/" || true
  [[ -d "$NINFER_BUILD_DIR/apps/backends" ]] && cp -a "$NINFER_BUILD_DIR/apps/backends" "$NINFER_DIR/" || true
  # Reclaim ~3-4 GiB of intermediate build/source artifacts before downloading 223+ GiB weights
  rm -rf "$NINFER_BUILD_DIR" "$NINFER_SRC_DIR"
  say "NInfer built in $(( $(date +%s) - t0 ))s: $NINFER_DIR/ninfer-serve"
}

ninfer_install_runtime() {
  status "stage=runtime"
  local marker="$NINFER_DIR/.colabllm-ninfer-spec"
  local want_spec="${NINFER_TAG}:${NINFER_COMMIT}:${NINFER_CUDA_ARCH}:${NINFER_BIN_SHA256}"
  local srv; srv=$(ninfer_find_server || true)
  if [[ -x "$srv" && "$(cat "$marker" 2>/dev/null)" == "$want_spec" ]]; then
    say "NInfer already installed at $srv"
    return 0
  fi
  local rc=0
  _ninfer_try_prebuilt || rc=$?
  if [[ "$rc" -eq 2 ]]; then
    return 1
  elif [[ "$rc" -ne 0 ]]; then
    _ninfer_build_source || return 1
  fi
  srv=$(ninfer_find_server || true)
  [[ -x "$srv" ]] || { ninfer_fail "ninfer-serve executable not found under $NINFER_DIR"; return 1; }
  printf '%s\n' "$want_spec" > "$marker"
}

ninfer_weights() {
  status "stage=weights"
  [[ -n "$NINFER_MODEL_FILE" ]] || { ninfer_fail "NINFER_MODEL_FILE not set"; return 1; }
  local want="$MODEL_REPO@$MODEL_REVISION model=$NINFER_MODEL_FILE ngram=$NINFER_NGRAM_FILE shm=$NINFER_SHM_FILES"
  local shm_dir="$NINFER_SHM_ROOT/$(basename "$MODEL_DIR")"

  if [[ -f "$MODEL_DIR/$NINFER_MODEL_FILE" && "$(cat "$MODEL_DIR/.colabllm-revision" 2>/dev/null)" = "$want" ]]; then
    say "NInfer weights already present: $want"
    return 0
  fi

  mkdir -p "$MODEL_DIR"
  [[ -n "$NINFER_SHM_FILES" ]] && mkdir -p "$shm_dir"
  python3 -c "import hf_xet" 2>/dev/null || python3 -m pip install -q hf_xet >/dev/null 2>&1 \
    || say "  (no hf_xet: falling back to standard HTTP)"

  say "downloading $want -> $MODEL_DIR"
  local t0; t0=$(date +%s)
  local -a dl_env=(HF_XET_HIGH_PERFORMANCE=1 "HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0}")
  if [[ -n "$NINFER_SHM_FILES" && -z "${HF_XET_CACHE:-}" ]]; then
    local shm_avail shm_cached shm_spare
    shm_avail=$(ninfer_avail_gib "$shm_dir")
    shm_cached=$(ninfer_dir_gib "$shm_dir")
    shm_spare=$(( shm_avail + shm_cached - NINFER_MIN_SHM_GIB ))
    if (( shm_spare >= 20 )); then
      mkdir -p "$shm_dir/.xet-cache"
      dl_env+=("HF_XET_CACHE=$shm_dir/.xet-cache")
    fi
  fi

  env "${dl_env[@]}" \
  python3 - "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR" "$NINFER_MODEL_FILE" \
    "$NINFER_NGRAM_FILE" "$NINFER_SHM_FILES" "$shm_dir" <<'PY' || { rm -rf "$shm_dir/.xet-cache"; ninfer_fail "NInfer weight download failed"; return 1; }
import pathlib, sys
from huggingface_hub import snapshot_download

repo, rev, model_dir, model_file, ngram_file, shm_csv, shm_dir = sys.argv[1:]
model_path = pathlib.Path(model_dir)
shm_path = pathlib.Path(shm_dir)
shm_files = [s.strip() for s in shm_csv.split(",") if s.strip()]

# 1. Download selected .ninfer part files to /dev/shm and symlink into MODEL_DIR
if shm_files:
    shm_path.mkdir(parents=True, exist_ok=True)
    print(f"[ninfer] downloading {len(shm_files)} file(s) to {shm_path}: {shm_files}", flush=True)
    snapshot_download(repo_id=repo, revision=rev, local_dir=str(shm_path),
                      allow_patterns=shm_files, max_workers=8)
    for rel in shm_files:
        src = shm_path / rel
        dst = model_path / rel
        if not src.is_file():
            sys.exit(f"missing /dev/shm artifact after download: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
        print(f"  linked {dst} -> {src} ({src.stat().st_size / (1024**3):.2f} GiB)", flush=True)

# 2. Download remaining .ninfer + .part-* files to /content (excluding shm_files)
allow = [model_file, f"{model_file}.part-*", "SHA256SUMS"]
if ngram_file:
    allow += [ngram_file, f"{ngram_file}.part-*"]
print(f"[ninfer] downloading artifact files to {model_path}: allow={allow} ignore={shm_files}", flush=True)
snapshot_download(
    repo_id=repo,
    revision=rev,
    local_dir=str(model_path),
    allow_patterns=allow,
    ignore_patterns=shm_files or None,
    max_workers=8,
)

# Re-ensure symlinks survived (in case snapshot_download touched anything)
for rel in shm_files:
    src = shm_path / rel
    dst = model_path / rel
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src)

if not (model_path / model_file).is_file():
    sys.exit(f"missing model artifact after download: {model_path / model_file}")
if ngram_file and not (model_path / ngram_file).is_file():
    sys.exit(f"missing ngram artifact after download: {model_path / ngram_file}")
PY
  rm -rf "$shm_dir/.xet-cache" "$shm_dir/.cache" "$MODEL_DIR/.cache" 2>/dev/null || true
  echo "$want" > "$MODEL_DIR/.colabllm-revision"
  say "weights ready in $(( $(date +%s) - t0 ))s"
}

ninfer_install() {
  ninfer_preflight || return 1
  ninfer_install_runtime || return 1
  ninfer_weights || return 1
}

ninfer_start() {
  local srv; srv=$(ninfer_find_server || true)
  [[ -x "$srv" ]] || { ninfer_fail "ninfer-serve missing under $NINFER_DIR"; return 1; }
  [[ -n "$NINFER_MODEL_FILE" && -f "$MODEL_DIR/$NINFER_MODEL_FILE" ]] \
    || { ninfer_fail "model artifact $MODEL_DIR/$NINFER_MODEL_FILE missing"; return 1; }

  # Raise memlock limit for --expert-residency host (106+ GiB pinned host RAM)
  ulimit -l unlimited 2>/dev/null || true

  local cuda_home
  cuda_home=$(_ninfer_find_cuda134 || echo "${CUDA_HOME:-/usr/local/cuda-13.4}")
  local ld_extra=""
  [[ -d "$cuda_home/compat" ]] && ld_extra="${ld_extra:+$ld_extra:}$cuda_home/compat"
  [[ -d "$cuda_home/lib64" ]] && ld_extra="${ld_extra:+$ld_extra:}$cuda_home/lib64"
  local srv_dir; srv_dir=$(dirname "$srv")
  [[ -d "$srv_dir/backends/cuda13" ]] && ld_extra="${ld_extra:+$ld_extra:}$srv_dir/backends/cuda13"
  local run_ld="${ld_extra}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

  say "starting ninfer-serve on loopback :$PORT (spec=$NINFER_SPEC draft=$NINFER_DRAFT_TOKENS ctx=$NINFER_CONTEXT conc=$NINFER_CONCURRENCY experts=$NINFER_EXPERT_RESIDENCY ngram=$NINFER_NGRAM_RESIDENCY vision=$NINFER_VISION)"
  LD_LIBRARY_PATH="$run_ld" \
  NINFER_NGRAM_FILE="$NINFER_NGRAM_FILE" \
  NINFER_EXPERT_RESIDENCY="$NINFER_EXPERT_RESIDENCY" \
  NINFER_NGRAM_RESIDENCY="$NINFER_NGRAM_RESIDENCY" \
  NINFER_CONTEXT="$NINFER_CONTEXT" \
  NINFER_CONCURRENCY="$NINFER_CONCURRENCY" \
  NINFER_SPEC="$NINFER_SPEC" \
  NINFER_DRAFT_TOKENS="$NINFER_DRAFT_TOKENS" \
  NINFER_DRAFT_CONFIDENCE="$NINFER_DRAFT_CONFIDENCE" \
  NINFER_VISION="$NINFER_VISION" \
  NINFER_EXTRA_ARGS="$NINFER_EXTRA_ARGS" \
  nohup python3 - "$srv" "$MODEL_DIR/$NINFER_MODEL_FILE" "$MODEL_ID" "$PORT" "$MODEL_DIR" <<'PY' > "$LOG" 2>&1 &
import os, shlex, sys
bin_path, model_file, model_id, port, model_dir = sys.argv[1:6]
argv = [
    bin_path,
    model_file,
    "--model-id", model_id,
    "--host", "127.0.0.1",
    "--port", port,
]
ng = os.environ.get("NINFER_NGRAM_FILE", "").strip()
if ng:
    ng_path = ng if os.path.isabs(ng) else os.path.join(model_dir, ng)
    argv += ["--ngram-table", ng_path]
    ng_res = os.environ.get("NINFER_NGRAM_RESIDENCY", "disk").strip()
    if ng_res:
        argv += ["--ngram-residency", ng_res]
exp_res = os.environ.get("NINFER_EXPERT_RESIDENCY", "").strip()
if exp_res:
    argv += ["--expert-residency", exp_res]
ctx = os.environ.get("NINFER_CONTEXT", "").strip()
if ctx:
    argv += ["--max-context", ctx]
conc = os.environ.get("NINFER_CONCURRENCY", "").strip()
if conc:
    argv += ["--max-concurrency", conc]
spec = os.environ.get("NINFER_SPEC", "").strip()
if spec and spec.lower() not in ("off", "none"):
    argv += ["--spec", spec]
    draft_toks = os.environ.get("NINFER_DRAFT_TOKENS", "").strip()
    if draft_toks and draft_toks.lower() != "auto":
        argv += ["--draft-tokens", draft_toks]
    draft_conf = os.environ.get("NINFER_DRAFT_CONFIDENCE", "").strip()
    if draft_conf:
        argv += ["--draft-confidence", draft_conf]
elif spec.lower() == "none":
    argv += ["--spec", "none"]
if os.environ.get("NINFER_VISION", "0") == "1":
    argv.append("--vision")
extra = os.environ.get("NINFER_EXTRA_ARGS", "").strip()
if extra:
    argv += shlex.split(extra)
for k in list(os.environ):
    if k.startswith("NINFER_"):
        os.environ.pop(k, None)
print("[ninfer] exec:", " ".join(shlex.quote(a) for a in argv), flush=True)
os.execv(bin_path, argv)
PY
  SERVER_PID=$!
}
