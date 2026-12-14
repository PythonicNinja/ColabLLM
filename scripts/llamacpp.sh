#!/usr/bin/env bash
# colabllm: llama.cpp (llama-server) adapter, sourced by bootstrap.sh and serve.sh on the VM.
#
# Runs GGUF models (e.g. DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder & IQ1_M) using
# pinned, SHA-256-verified prebuilt CUDA Linux binaries from ggml-org/llama.cpp:
#   - Zero compilation (extracts llama-server + cudart in ~15s)
#   - Supports full-VRAM placement (-ngl 99) or hybrid RAM + VRAM hot-expert cache
#     (-ot _exps=CPU --moe-cache-mib N)
#   - Optional /dev/shm tmpfs split for selected backbone shards (LLAMACPP_SHM_SHARDS)
#     so 215+ GiB multi-shard models fit inside Colab's 236 GiB disk without duplicating RAM
#   - Lazy mmap (--lazy-mode auto) for sparse 103 GiB Engram lookup tables
#   - Optional DSpark speculative drafter (--spec-type draft-dspark) and vision (--mmproj)
#   - API key supplied exclusively via --api-key-file /content/api-key.txt (never in argv)
set -uo pipefail

LLAMACPP_DIR=${LLAMACPP_DIR:-/content/llamacpp}
LLAMACPP_ARCHIVE_DIR=${LLAMACPP_ARCHIVE_DIR:-/content/llamacpp-archives}
LLAMACPP_SHM_ROOT=${LLAMACPP_SHM_ROOT:-/dev/shm/colabllm-gguf}
LLAMACPP_TAG=${LLAMACPP_TAG:-}
LLAMACPP_BIN_URL=${LLAMACPP_BIN_URL:-}
LLAMACPP_BIN_SHA256=${LLAMACPP_BIN_SHA256:-}
LLAMACPP_CUDART_URL=${LLAMACPP_CUDART_URL:-}
LLAMACPP_CUDART_SHA256=${LLAMACPP_CUDART_SHA256:-}
LLAMACPP_QUANT=${LLAMACPP_QUANT:-}
LLAMACPP_SHARD_SUBDIR=${LLAMACPP_SHARD_SUBDIR:-}
LLAMACPP_SHARD_PREFIX=${LLAMACPP_SHARD_PREFIX:-}
LLAMACPP_SHARD_COUNT=${LLAMACPP_SHARD_COUNT:-6}
LLAMACPP_ENGRAM_FILE=${LLAMACPP_ENGRAM_FILE:-}
LLAMACPP_ENGRAM_SHARD=${LLAMACPP_ENGRAM_SHARD:-}
LLAMACPP_MMPROJ_FILE=${LLAMACPP_MMPROJ_FILE:-}
LLAMACPP_SHM_SHARDS=${LLAMACPP_SHM_SHARDS:-}
LLAMACPP_MIN_DISK_GIB=${LLAMACPP_MIN_DISK_GIB:-175}
LLAMACPP_MIN_VRAM_GIB=${LLAMACPP_MIN_VRAM_GIB:-88}
LLAMACPP_MIN_SHM_GIB=${LLAMACPP_MIN_SHM_GIB:-0}
LLAMACPP_CONTEXT=${LLAMACPP_CONTEXT:-131072}
LLAMACPP_SLOTS=${LLAMACPP_SLOTS:-2}
LLAMACPP_MAX_PREDICT=${LLAMACPP_MAX_PREDICT:-16384}
LLAMACPP_UBATCH=${LLAMACPP_UBATCH:-2048}
LLAMACPP_KV_K=${LLAMACPP_KV_K:-q8_0}
LLAMACPP_KV_V=${LLAMACPP_KV_V:-q8_0}
LLAMACPP_MOE_CACHE_MIB=${LLAMACPP_MOE_CACHE_MIB:-0}
LLAMACPP_THREADS=${LLAMACPP_THREADS:-auto}
LLAMACPP_REASONING_EFFORT=${LLAMACPP_REASONING_EFFORT:-50}
LLAMACPP_VISION=${LLAMACPP_VISION:-0}
LLAMACPP_DSPARK=${LLAMACPP_DSPARK:-0}
LLAMACPP_DSPARK_REPO=${LLAMACPP_DSPARK_REPO:-}
LLAMACPP_DSPARK_REVISION=${LLAMACPP_DSPARK_REVISION:-}
LLAMACPP_DSPARK_FILE=${LLAMACPP_DSPARK_FILE:-}
LLAMACPP_DSPARK_SHA256=${LLAMACPP_DSPARK_SHA256:-}
LLAMACPP_DSPARK_N_MAX=${LLAMACPP_DSPARK_N_MAX:-3}
LLAMACPP_EXTRA_ARGS=${LLAMACPP_EXTRA_ARGS:-}

LLAMACPP_PROC='llama-serve[r]'

llamacpp_fail() { say "!! llama.cpp: $*"; return 1; }

llamacpp_dir_gib() {
  local d=$1
  if [[ -d "$d" ]]; then
    du -sBG "$d" 2>/dev/null | awk '{gsub(/G/,"",$1); print int($1)}'
  else
    echo 0
  fi
}

llamacpp_avail_gib() {
  python3 - "$1" <<'PY' 2>/dev/null || echo 0
import shutil, sys
print(shutil.disk_usage(sys.argv[1]).free // (1024 ** 3))
PY
}

llamacpp_preflight() {
  local want="$MODEL_REPO@$MODEL_REVISION quant=$LLAMACPP_QUANT dspark=$LLAMACPP_DSPARK vision=$LLAMACPP_VISION shm=$LLAMACPP_SHM_SHARDS"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    llamacpp_fail "nvidia-smi not found (GPU required)"
    return 1
  fi
  local vram_mib total_gib gpu_name driver
  vram_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
  gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r')
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' \r')
  [[ "$vram_mib" =~ ^[0-9]+$ ]] || { llamacpp_fail "cannot read GPU VRAM"; return 1; }
  total_gib=$(( vram_mib / 1024 ))
  if (( total_gib < LLAMACPP_MIN_VRAM_GIB )); then
    llamacpp_fail "GPU ${gpu_name:-unknown} has ${total_gib} GiB VRAM; need >= ${LLAMACPP_MIN_VRAM_GIB} GiB"
    return 1
  fi
  say "GPU preflight ok: ${gpu_name:-GPU} (${total_gib} GiB VRAM, driver ${driver:-?})"

  # Disk check (count existing bytes in MODEL_DIR so resumed downloads pass)
  local check_root="$MODEL_DIR"
  while [[ ! -d "$check_root" && "$check_root" != "/" ]]; do
    check_root=$(dirname "$check_root")
  done
  local free_disk existing_disk eff_disk
  free_disk=$(df -BG --output=avail "$check_root" 2>/dev/null | tail -1 | tr -dc '0-9')
  [[ "$free_disk" =~ ^[0-9]+$ ]] || { llamacpp_fail "cannot determine free disk under $check_root"; return 1; }
  existing_disk=$(llamacpp_dir_gib "$MODEL_DIR")
  eff_disk=$(( free_disk + existing_disk ))
  if [[ "$(cat "$MODEL_DIR/.colabllm-revision" 2>/dev/null)" != "$want" ]] && (( eff_disk < LLAMACPP_MIN_DISK_GIB )); then
    llamacpp_fail "need ${LLAMACPP_MIN_DISK_GIB} GiB disk under $check_root (free ${free_disk} + cached ${existing_disk} = ${eff_disk} GiB); enable Flush all to clear old models first"
    return 1
  fi
  say "disk preflight ok: ${free_disk} GiB free (+${existing_disk} GiB cached in $MODEL_DIR)"

  # Reclaim any stale /dev/shm tmpfs shards left by a DIFFERENT model on hot-swap
  # so host RAM is freed for this recipe and its Engram cache even without Flush all.
  local keep_shm=""
  [[ -n "$LLAMACPP_SHM_SHARDS" ]] && keep_shm="$(basename "$MODEL_DIR")"
  if [[ -d "$LLAMACPP_SHM_ROOT" ]]; then
    local entry
    for entry in "$LLAMACPP_SHM_ROOT"/*; do
      [[ -e "$entry" ]] || continue
      if [[ -z "$keep_shm" || "$(basename "$entry")" != "$keep_shm" ]]; then
        say "releasing stale /dev/shm cache from previous model: $entry"
        rm -rf "$entry" 2>/dev/null || true
      fi
    done
  fi

  # Optional /dev/shm tmpfs check when splitting large multi-shard models
  if [[ -n "$LLAMACPP_SHM_SHARDS" && "$LLAMACPP_MIN_SHM_GIB" -gt 0 ]]; then
    local shm_dir="$LLAMACPP_SHM_ROOT/$(basename "$MODEL_DIR")"
    local free_shm existing_shm eff_shm
    free_shm=$(df -BG --output=avail /dev/shm 2>/dev/null | tail -1 | tr -dc '0-9')
    [[ "$free_shm" =~ ^[0-9]+$ ]] || { llamacpp_fail "cannot determine /dev/shm free space"; return 1; }
    existing_shm=$(llamacpp_dir_gib "$shm_dir")
    eff_shm=$(( free_shm + existing_shm ))
    if (( eff_shm < LLAMACPP_MIN_SHM_GIB )); then
      llamacpp_fail "need ${LLAMACPP_MIN_SHM_GIB} GiB in /dev/shm for split shards ($LLAMACPP_SHM_SHARDS); found ${eff_shm} GiB"
      return 1
    fi
    say "/dev/shm preflight ok: ${free_shm} GiB free (+${existing_shm} GiB cached in $shm_dir)"
  fi
}

llamacpp_find_server() {
  find "$LLAMACPP_DIR" -maxdepth 4 -type f -name 'llama-server' -perm -111 2>/dev/null | head -1
}

llamacpp_lib_path() {
  local dirs
  dirs=$(find "$LLAMACPP_DIR" -maxdepth 4 -type f \( -name '*.so' -o -name '*.so.*' \) -exec dirname {} \; 2>/dev/null | sort -u | paste -sd ':' -)
  echo "$dirs"
}

llamacpp_fetch_tarball() {
  local url=$1 sha=$2 dest=$3 label=$4
  mkdir -p "$LLAMACPP_ARCHIVE_DIR"
  if ! echo "$sha  $dest" | sha256sum -c --status - 2>/dev/null; then
    say "downloading $label (${LLAMACPP_TAG})..."
    local tmp="${dest}.part"
    curl -fsSL -o "$tmp" "$url" || { rm -f "$tmp"; llamacpp_fail "$label download failed"; return 1; }
    echo "$sha  $tmp" | sha256sum -c --status - \
      || { rm -f "$tmp"; llamacpp_fail "$label SHA-256 mismatch"; return 1; }
    mv -f "$tmp" "$dest"
  fi
  say "$label verified (${sha:0:16})"
}

llamacpp_install_runtime() {
  status "stage=runtime"
  [[ -n "$LLAMACPP_BIN_URL" && -n "$LLAMACPP_BIN_SHA256" ]] \
    || { llamacpp_fail "LLAMACPP_BIN_URL and LLAMACPP_BIN_SHA256 are required"; return 1; }
  local marker="$LLAMACPP_DIR/.colabllm-sha256"
  local want_bin="${LLAMACPP_TAG}:${LLAMACPP_BIN_SHA256}:${LLAMACPP_CUDART_SHA256}"
  if [[ -n "$(llamacpp_find_server)" && "$(cat "$marker" 2>/dev/null)" = "$want_bin" ]]; then
    say "llama.cpp ${LLAMACPP_TAG} already installed at $(llamacpp_find_server)"
    return 0
  fi
  local t0; t0=$(date +%s)
  local bin_tgz="$LLAMACPP_ARCHIVE_DIR/llama-${LLAMACPP_TAG}.tar.gz"
  llamacpp_fetch_tarball "$LLAMACPP_BIN_URL" "$LLAMACPP_BIN_SHA256" "$bin_tgz" "llama.cpp binary" || return 1
  local cudart_tgz=""
  if [[ -n "$LLAMACPP_CUDART_URL" && -n "$LLAMACPP_CUDART_SHA256" ]]; then
    cudart_tgz="$LLAMACPP_ARCHIVE_DIR/cudart-${LLAMACPP_TAG}.tar.gz"
    llamacpp_fetch_tarball "$LLAMACPP_CUDART_URL" "$LLAMACPP_CUDART_SHA256" "$cudart_tgz" "CUDA runtime" || return 1
  fi
  rm -rf "$LLAMACPP_DIR"
  mkdir -p "$LLAMACPP_DIR"
  tar -xzf "$bin_tgz" -C "$LLAMACPP_DIR" || { llamacpp_fail "failed to extract $bin_tgz"; return 1; }
  if [[ -n "$cudart_tgz" ]]; then
    tar -xzf "$cudart_tgz" -C "$LLAMACPP_DIR" || { llamacpp_fail "failed to extract $cudart_tgz"; return 1; }
  fi
  # Remove archives immediately to preserve Colab's ephemeral disk headroom (~785 MB)
  rm -f "$bin_tgz" ${cudart_tgz:+"$cudart_tgz"}
  local srv; srv=$(llamacpp_find_server)
  [[ -x "$srv" ]] || { llamacpp_fail "llama-server executable not found under $LLAMACPP_DIR"; return 1; }
  echo "$want_bin" > "$marker"
  say "llama.cpp ${LLAMACPP_TAG} ready at $srv in $(( $(date +%s) - t0 ))s"
}

llamacpp_weights() {
  status "stage=weights"
  local want="$MODEL_REPO@$MODEL_REVISION quant=$LLAMACPP_QUANT dspark=$LLAMACPP_DSPARK vision=$LLAMACPP_VISION shm=$LLAMACPP_SHM_SHARDS"
  local shard_dir="$MODEL_DIR"
  [[ -n "$LLAMACPP_SHARD_SUBDIR" ]] && shard_dir="$MODEL_DIR/$LLAMACPP_SHARD_SUBDIR"
  local shm_dir="$LLAMACPP_SHM_ROOT/$(basename "$MODEL_DIR")"
  local shard1="$shard_dir/${LLAMACPP_SHARD_PREFIX}-00001-of-$(printf '%05d' "$LLAMACPP_SHARD_COUNT").gguf"

  if [[ -f "$shard1" && "$(cat "$MODEL_DIR/.colabllm-revision" 2>/dev/null)" = "$want" ]]; then
    say "GGUF weights already present: $want"
    return 0
  fi

  mkdir -p "$MODEL_DIR" "$shard_dir"
  [[ -n "$LLAMACPP_SHM_SHARDS" ]] && mkdir -p "$shm_dir"
  python3 -c "import hf_xet" 2>/dev/null || python3 -m pip install -q hf_xet >/dev/null 2>&1 \
    || say "  (no hf_xet: falling back to standard HTTP)"

  say "downloading $want -> $MODEL_DIR"
  local t0; t0=$(date +%s)
  local -a dl_env=(HF_XET_HIGH_PERFORMANCE=1 "HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0}")
  if [[ -n "$LLAMACPP_SHM_SHARDS" && -z "${HF_XET_CACHE:-}" ]]; then
    local shm_avail shm_cached shm_spare
    shm_avail=$(llamacpp_avail_gib "$shm_dir")
    shm_cached=$(llamacpp_dir_gib "$shm_dir")
    shm_spare=$(( shm_avail + shm_cached - LLAMACPP_MIN_SHM_GIB ))
    if (( shm_spare >= 20 )); then
      mkdir -p "$shm_dir/.xet-cache"
      dl_env+=("HF_XET_CACHE=$shm_dir/.xet-cache")
    fi
  fi
  env "${dl_env[@]}" \
  python3 - "$MODEL_REPO" "$MODEL_REVISION" "$MODEL_DIR" "$LLAMACPP_SHARD_SUBDIR" \
    "$LLAMACPP_SHARD_PREFIX" "$LLAMACPP_SHARD_COUNT" "$LLAMACPP_ENGRAM_FILE" \
    "$LLAMACPP_ENGRAM_SHARD" "$LLAMACPP_SHM_SHARDS" "$shm_dir" \
    "$LLAMACPP_VISION" "$LLAMACPP_MMPROJ_FILE" <<'PY' || { rm -rf "$shm_dir/.xet-cache"; llamacpp_fail "GGUF weight download failed"; return 1; }
import os, pathlib, sys
from huggingface_hub import snapshot_download

(repo, rev, model_dir, subdir, prefix, count_s, engram_file, engram_shard,
 shm_csv, shm_dir, vision_s, mmproj_file) = sys.argv[1:]
count = int(count_s)
model_path = pathlib.Path(model_dir)
shard_path = model_path / subdir if subdir else model_path
shm_path = pathlib.Path(shm_dir)
shm_set = {s.strip().zfill(5) for s in shm_csv.split(",") if s.strip()}
engram_idx = engram_shard.strip().zfill(5) if engram_shard.strip() else ""

def rel_shard(idx_s):
    name = f"{prefix}-{idx_s}-of-{count:05d}.gguf"
    return f"{subdir}/{name}" if subdir else name

disk_patterns = []
shm_patterns = []
for i in range(1, count + 1):
    idx_s = f"{i:05d}"
    if engram_file and idx_s == engram_idx:
        continue
    rel = rel_shard(idx_s)
    if idx_s in shm_set:
        shm_patterns.append(rel)
    else:
        disk_patterns.append(rel)

if engram_file:
    disk_patterns.append(engram_file)
if vision_s == "1" and mmproj_file:
    disk_patterns.append(mmproj_file)

# 1. Download /dev/shm shards first (fast tmpfs, keeps /content disk lean)
if shm_patterns:
    shm_path.mkdir(parents=True, exist_ok=True)
    print(f"[llamacpp] downloading {len(shm_patterns)} shard(s) to {shm_path}: {shm_patterns}", flush=True)
    snapshot_download(repo_id=repo, revision=rev, local_dir=str(shm_path),
                      allow_patterns=shm_patterns, max_workers=8)
    for rel in shm_patterns:
        src = shm_path / rel
        dst = model_path / rel
        if not src.is_file():
            sys.exit(f"missing /dev/shm shard after download: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
        print(f"  linked {dst} -> {src} ({src.stat().st_size / (1024**3):.2f} GiB)", flush=True)

# 2. Download remaining shards + Engram + optional mmproj to /content
if disk_patterns:
    print(f"[llamacpp] downloading {len(disk_patterns)} file(s) to {model_path}: {disk_patterns}", flush=True)
    snapshot_download(repo_id=repo, revision=rev, local_dir=str(model_path),
                      allow_patterns=disk_patterns, max_workers=8)

# 3. Link shared Engram file as the designated split shard (e.g. 00006-of-00006)
if engram_file and engram_idx:
    eng_src = model_path / engram_file
    if not eng_src.is_file():
        sys.exit(f"missing Engram file after download: {eng_src}")
    eng_dst = model_path / rel_shard(engram_idx)
    eng_dst.parent.mkdir(parents=True, exist_ok=True)
    if eng_dst.is_symlink() or eng_dst.exists():
        eng_dst.unlink()
    rel_target = os.path.relpath(eng_src, eng_dst.parent)
    eng_dst.symlink_to(rel_target)
    print(f"  linked Engram {eng_dst.name} -> {rel_target} ({eng_src.stat().st_size / (1024**3):.2f} GiB)", flush=True)

# Verify all expected shards exist
for i in range(1, count + 1):
    p = model_path / rel_shard(f"{i:05d}")
    if not p.exists():
        sys.exit(f"missing expected shard: {p}")
PY
  # Reclaim HF/Xet download scratch immediately to preserve Colab's disk & /dev/shm headroom
  rm -rf "$shm_dir/.xet-cache" "$shm_dir/.cache" "$MODEL_DIR/.cache" 2>/dev/null || true

  # Optional DSpark speculative drafter (pinned SHA-256). When /dev/shm split is active,
  # store DSpark in tmpfs and symlink under $MODEL_DIR/dspark to save ~7-8 GiB on /content.
  if [[ "$LLAMACPP_DSPARK" = "1" && -n "$LLAMACPP_DSPARK_REPO" && -n "$LLAMACPP_DSPARK_FILE" ]]; then
    local df_dir="$MODEL_DIR/dspark"
    local df_name; df_name=$(basename "$LLAMACPP_DSPARK_FILE")
    local df_path="$df_dir/$df_name"
    local df_store="$df_path"
    mkdir -p "$df_dir"
    if [[ -n "$LLAMACPP_SHM_SHARDS" ]]; then
      local shm_avail_df
      shm_avail_df=$(llamacpp_avail_gib "$shm_dir")
      if (( shm_avail_df >= 12 )) || [[ -f "$shm_dir/dspark/$df_name" ]]; then
        mkdir -p "$shm_dir/dspark"
        df_store="$shm_dir/dspark/$df_name"
      fi
    fi
    if [[ -n "$LLAMACPP_DSPARK_SHA256" ]] && echo "$LLAMACPP_DSPARK_SHA256  $df_store" | sha256sum -c --status - 2>/dev/null; then
      [[ "$df_store" != "$df_path" ]] && ln -sfn "$df_store" "$df_path"
      say "DSpark drafter verified (${LLAMACPP_DSPARK_SHA256:0:16})"
    else
      say "downloading DSpark drafter $LLAMACPP_DSPARK_REPO@$LLAMACPP_DSPARK_REVISION:$LLAMACPP_DSPARK_FILE"
      local tmp_df="${df_store}.part"
      curl -fsSL -o "$tmp_df" \
        "https://huggingface.co/${LLAMACPP_DSPARK_REPO}/resolve/${LLAMACPP_DSPARK_REVISION}/${LLAMACPP_DSPARK_FILE}" \
        || { rm -f "$tmp_df"; llamacpp_fail "DSpark download failed"; return 1; }
      if [[ -n "$LLAMACPP_DSPARK_SHA256" ]]; then
        echo "$LLAMACPP_DSPARK_SHA256  $tmp_df" | sha256sum -c --status - \
          || { rm -f "$tmp_df"; llamacpp_fail "DSpark SHA-256 mismatch"; return 1; }
      fi
      mv -f "$tmp_df" "$df_store"
      [[ "$df_store" != "$df_path" ]] && ln -sfn "$df_store" "$df_path"
      say "DSpark drafter ready: $df_path"
    fi
  fi

  echo "$want" > "$MODEL_DIR/.colabllm-revision"
  say "weights ready in $(( $(date +%s) - t0 ))s"
}

llamacpp_install() {
  llamacpp_preflight || return 1
  llamacpp_install_runtime || return 1
  llamacpp_weights || return 1
}

llamacpp_start() {
  [[ -n "${KEY:-}" && -f "${KEY_FILE:-/content/api-key.txt}" ]] \
    || { llamacpp_fail "API key file missing"; return 1; }
  local srv; srv=$(llamacpp_find_server)
  [[ -x "$srv" ]] || { llamacpp_fail "llama-server missing under $LLAMACPP_DIR"; return 1; }
  local shard_dir="$MODEL_DIR"
  [[ -n "$LLAMACPP_SHARD_SUBDIR" ]] && shard_dir="$MODEL_DIR/$LLAMACPP_SHARD_SUBDIR"
  local shard1="$shard_dir/${LLAMACPP_SHARD_PREFIX}-00001-of-$(printf '%05d' "$LLAMACPP_SHARD_COUNT").gguf"
  [[ -f "$shard1" ]] || { llamacpp_fail "shard 1 missing: $shard1"; return 1; }

  local libp; libp=$(llamacpp_lib_path)
  local ld_path="${libp}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  say "starting llama-server on loopback :$PORT (key via --api-key-file, ctx=$LLAMACPP_CONTEXT, moe_cache=${LLAMACPP_MOE_CACHE_MIB}MiB, dspark=$LLAMACPP_DSPARK, vision=$LLAMACPP_VISION)"

  LD_LIBRARY_PATH="$ld_path" nohup python3 - "$srv" "$shard1" "$MODEL_ID" "$PORT" \
    "${KEY_FILE:-/content/api-key.txt}" "$MODEL_DIR" <<'PY' > "$LOG" 2>&1 &
import os, pathlib, shlex, subprocess, sys

srv, shard1, model_id, port, key_file, model_dir = sys.argv[1:7]

def detect_threads():
    raw = os.environ.get("LLAMACPP_THREADS", "auto").strip().lower()
    if raw and raw != "auto":
        try:
            n = int(raw)
            if n > 0:
                return n
        except ValueError:
            pass
    # Prefer physical cores over hyperthreads for memory-bandwidth-bound CPU MoE
    try:
        out = subprocess.check_output(["lscpu", "-p=CORE,SOCKET"], text=True, stderr=subprocess.DEVNULL)
        cores = {ln.strip() for ln in out.splitlines() if ln and not ln.startswith("#")}
        if cores:
            return max(1, min(len(cores), 24))
    except Exception:
        pass
    return max(1, min((os.cpu_count() or 8) // 2 or 4, 24))

slots = max(1, int(os.environ.get("LLAMACPP_SLOTS", "2") or 2))
argv = [
    srv,
    "-m", shard1,
    "--alias", model_id,
    "--host", "127.0.0.1",
    "--port", port,
    "--api-key-file", key_file,
    "-c", os.environ.get("LLAMACPP_CONTEXT", "131072"),
    "-np", str(slots),
    "--slots",
    "-ngl", "99",
    "-t", str(detect_threads()),
    "-ub", os.environ.get("LLAMACPP_UBATCH", "2048"),
    "-fa", "on",
    "--lazy-mode", "auto",
    "--jinja",
    "--cache-type-k", os.environ.get("LLAMACPP_KV_K", "q8_0"),
    "--cache-type-v", os.environ.get("LLAMACPP_KV_V", "q8_0"),
]
if slots > 1:
    argv.append("--kv-unified")

max_pred_raw = os.environ.get("LLAMACPP_MAX_PREDICT", "16384").strip()
if max_pred_raw:
    try:
        max_pred = int(max_pred_raw)
        if max_pred > 0:
            argv += ["-n", str(max_pred)]
    except ValueError:
        pass

effort = os.environ.get("LLAMACPP_REASONING_EFFORT", "50").strip()
if effort and effort.lower() != "off":
    argv += ["--reasoning", "on", "--reasoning-effort", effort]

moe_cache = int(os.environ.get("LLAMACPP_MOE_CACHE_MIB", "0") or 0)
if moe_cache > 0:
    argv += ["-ot", "_exps=CPU", "--moe-cache-mib", str(moe_cache)]

if os.environ.get("LLAMACPP_DSPARK", "0") == "1":
    df_file = os.environ.get("LLAMACPP_DSPARK_FILE", "").strip()
    if df_file:
        df_path = pathlib.Path(model_dir) / "dspark" / pathlib.Path(df_file).name
        if df_path.is_file():
            argv += [
                "--spec-type", "draft-dspark",
                "-md", str(df_path),
                "-ngld", "99",
                "--spec-draft-n-max", os.environ.get("LLAMACPP_DSPARK_N_MAX", "3"),
            ]

if os.environ.get("LLAMACPP_VISION", "0") == "1":
    mm = os.environ.get("LLAMACPP_MMPROJ_FILE", "").strip()
    if mm:
        mm_path = pathlib.Path(model_dir) / mm
        if mm_path.is_file():
            argv += ["--mmproj", str(mm_path)]

extra = os.environ.get("LLAMACPP_EXTRA_ARGS", "").strip()
if extra:
    argv += shlex.split(extra)

print("[llamacpp] exec:", " ".join(shlex.quote(a) for a in argv), flush=True)
os.execv(srv, argv)
PY
}

# Resolve the Engram file path for either layout:
#   - External Engram file (ISTA-DASLab): LLAMACPP_ENGRAM_FILE under MODEL_DIR
#   - Inline Engram shard (AtomicChat / Unsloth): LLAMACPP_ENGRAM_SHARD with empty LLAMACPP_ENGRAM_FILE
llamacpp_engram_path() {
  if [[ -n "${LLAMACPP_ENGRAM_FILE:-}" ]]; then
    echo "$MODEL_DIR/$LLAMACPP_ENGRAM_FILE"
  elif [[ "${LLAMACPP_ENGRAM_SHARD:-}" =~ ^[0-9]+$ && "${LLAMACPP_SHARD_COUNT:-6}" =~ ^[0-9]+$ && -n "${LLAMACPP_SHARD_PREFIX:-}" ]]; then
    local shard_dir="$MODEL_DIR"
    [[ -n "${LLAMACPP_SHARD_SUBDIR:-}" ]] && shard_dir="$MODEL_DIR/$LLAMACPP_SHARD_SUBDIR"
    local idx_s count_s
    idx_s=$(printf '%05d' "$((10#${LLAMACPP_ENGRAM_SHARD}))")
    count_s=$(printf '%05d' "$((10#${LLAMACPP_SHARD_COUNT:-6}))")
    echo "$shard_dir/${LLAMACPP_SHARD_PREFIX}-${idx_s}-of-${count_s}.gguf"
  fi
}

# Pre-warm a lazily-mmapped Engram lookup file (e.g. 103 GiB IQ4_NL) into Linux page cache
# in the background when host RAM has comfortable headroom (size + 12 GiB free). Avoids
# cold PersistentDisk random IOPS (~25-30 ms/tok) without blocking /health or risking OOM.
llamacpp_warm() {
  local eng
  eng=$(llamacpp_engram_path)
  [[ -n "$eng" && -f "$eng" ]] || return 0
  if [[ -L "$eng" ]]; then
    case "$(readlink "$eng" 2>/dev/null || true)" in
      "$LLAMACPP_SHM_ROOT"/*|/dev/shm/*) return 0 ;;
    esac
  fi
  pkill -f 'llamacpp_war[m]_bg' 2>/dev/null || true
  pkill -f 'dd if=/content/model[s]/' 2>/dev/null || true
  setsid nohup bash -c '
    eng="$1"
    state_file="/content/engram-warm.json"
    write_state() {
      python3 - "$state_file" "$@" <<'\''PY'\''
import json, os, sys, time
out = sys.argv[1]
d = {"updated_at": round(time.time(), 1)}
for kv in sys.argv[2:]:
    k, _, v = kv.partition("=")
    if v.isdigit():
        d[k] = int(v)
    else:
        try:
            d[k] = float(v)
        except ValueError:
            d[k] = v
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(d, fh)
os.replace(tmp, out)
PY
    }
    sz_bytes=$(stat -c%s "$eng" 2>/dev/null || echo 0)
    sz_kb=$(( sz_bytes / 1024 ))
    avail_kb=$(awk "/^MemAvailable:/ {print \$2}" /proc/meminfo 2>/dev/null || echo 0)
    need_kb=$(( sz_kb + 12 * 1024 * 1024 ))
    if [[ "$sz_kb" -le 0 || "$avail_kb" -lt "$need_kb" ]]; then
      echo "[warm $(date -u +%H:%M:%S)] skipping Engram RAM warm (need $((need_kb/1048576)) GiB, avail $((avail_kb/1048576)) GiB)"
      write_state "state=skipped" "file=$eng" "total_bytes=$sz_bytes" "need_gib=$((need_kb/1048576))" "avail_gib=$((avail_kb/1048576))" "reason=low_ram"
      exit 0
    fi
    t0=$(date +%s)
    # On Colab overlayfs-over-loopback, O_DIRECT populates the loop backing cache ONCE
    # instead of double-caching (2x 103 GiB > 177 GiB RAM). Fall back to buffered if needed.
    dd if="$eng" of=/dev/null bs=16M iflag=direct status=none 2>/dev/null &
    dd_pid=$!
    method="O_DIRECT"
    write_state "state=warming" "file=$eng" "total_bytes=$sz_bytes" "started_at=$t0" "pid=$dd_pid" "method=$method"
    if ! wait "$dd_pid"; then
      dd if="$eng" of=/dev/null bs=16M status=none &
      dd_pid=$!
      method="buffered"
      write_state "state=warming" "file=$eng" "total_bytes=$sz_bytes" "started_at=$t0" "pid=$dd_pid" "method=$method"
      wait "$dd_pid" || { write_state "state=cold" "file=$eng" "total_bytes=$sz_bytes"; exit 1; }
    fi
    elapsed=$(( $(date +%s) - t0 ))
    [ "$elapsed" -lt 1 ] && elapsed=1
    write_state "state=warm" "file=$eng" "total_bytes=$sz_bytes" "started_at=$t0" "finished_at=$(date +%s)" "elapsed_s=$elapsed" "method=$method"
    echo "[warm $(date -u +%H:%M:%S)] warmed $((sz_kb/1048576)) GiB Engram into RAM cache in ${elapsed}s"
  ' llamacpp_warm_bg "$eng" >> /content/llamacpp-warm.log 2>&1 < /dev/null &
  say "Engram table: warming into RAM page cache in background (/content/llamacpp-warm.log)"
}
