#!/usr/bin/env bash
# colabllm serve (runs ON the Colab VM).
#
#   bash /content/serve.sh          (reads /content/colabllm.env itself)
#
# Starts the OpenAI-compatible API (scripts/api_server.py) with the measured-best
# ExLlamaV3 settings, then a cloudflared quick tunnel, and writes /content/STATUS.
# scripts/up.sh chains this after bootstrap.sh; run it by hand to restart the API.
set -uo pipefail

LOG=/content/serve.log
TUNNEL_LOG=/content/tunnel.log
STATUS=/content/STATUS
KEY_FILE=/content/api-key.txt
PY=${PY:-python3}

say() { echo "[serve $(date -u +%H:%M:%S)] $*"; }
status() { echo "$*" > "$STATUS"; }

# Exported, not merely set: api_server.py reads CACHE_SIZE, CPU_CACHE_GB, GCS ... from
# its environment. A plain `source` sets them for this shell only, so the log line
# below printed the intended values while the server quietly ran on its defaults
# (262144 tokens, no pinned-RAM tier, gcs 4096).
if [[ -f /content/colabllm.env ]]; then set -a; source /content/colabllm.env; set +a; fi
: "${PORT:=8090}"

[[ -f "$KEY_FILE" ]] || $PY - <<'PY'
import pathlib, secrets
pathlib.Path("/content/api-key.txt").write_text("sk-colabllm-" + secrets.token_hex(10))
PY
KEY=$(cat "$KEY_FILE")
chmod 600 "$KEY_FILE"

# stop any previous instance (this script is safe to re-run)
# Older serve.sh processes must go too: otherwise a superseded instance watches its
# own child get killed and prints "api_server died" over the new run's log.
for pid in $(pgrep -f 'bash /content/serve.sh' 2>/dev/null); do
  [ "$pid" = "$$" ] || kill "$pid" 2>/dev/null || true
done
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
stop_active_servers
# Reclaim stale /dev/shm tmpfs shards from any other model so hot-swaps never starve host RAM
if [[ -d /dev/shm/colabllm-gguf ]]; then
  _keep_shm=""
  [[ "${ENGINE:-exl3}" = "llamacpp" && -n "${LLAMACPP_SHM_SHARDS:-}" && -n "${MODEL_DIR:-}" ]] && _keep_shm="$(basename "$MODEL_DIR")"
  for _e in /dev/shm/colabllm-gguf/*; do
    [[ -e "$_e" ]] || continue
    [[ -n "$_keep_shm" && "$(basename "$_e")" = "$_keep_shm" ]] || rm -rf "$_e" 2>/dev/null || true
  done
fi
if [[ -d /dev/shm/colabllm-ninfer ]]; then
  _keep_nshm=""
  [[ "${ENGINE:-exl3}" = "ninfer" && -n "${NINFER_SHM_FILES:-}" && -n "${MODEL_DIR:-}" ]] && _keep_nshm="$(basename "$MODEL_DIR")"
  for _e in /dev/shm/colabllm-ninfer/*; do
    [[ -e "$_e" ]] || continue
    [[ -n "$_keep_nshm" && "$(basename "$_e")" = "$_keep_nshm" ]] || rm -rf "$_e" 2>/dev/null || true
  done
fi

status "stage=loading"
SERVER_PID=""
PUBLIC_PORT="$PORT"
BACKEND_PORT="$PORT"
USE_STATUS_PROXY=0
if [[ "${ENGINE:-exl3}" = "vllm" || "${ENGINE:-exl3}" = "sglang" || "${ENGINE:-exl3}" = "infernix" || "${ENGINE:-exl3}" = "ninfer" || "${ENGINE:-exl3}" = "llamacpp" ]] && [[ -f /content/status_proxy.py ]]; then
  BACKEND_PORT=$((PORT + 1))
  USE_STATUS_PROXY=1
fi
if [ "${ENGINE:-exl3}" = "maya" ]; then
  . /content/maya.sh
  say "starting Maya for ${RECIPE:-no recipe} (${MAYA_MODEL:-Maya-L}, context ${MAYA_CONTEXT:-32768})"
  maya_start || { status "stage=serve_failed"; exit 1; }
  PROC="$MAYA_PROC"
elif [ "${ENGINE:-exl3}" = "strata" ]; then
  # Strata's own server (strata.sh): same port, same key, same tunnel below
  . /content/strata.sh
  say "starting Strata for ${RECIPE:-no recipe} (${MODEL_ID:-?}: ${STRATA_MODEL:-?}, context ${STRATA_CONTEXT:-262144}, kv ${STRATA_KV:-int8})"
  strata_start || { status "stage=serve_failed"; exit 1; }
  PROC="$STRATA_PROC"
elif [ "${ENGINE:-exl3}" = "vllm" ]; then
  . /content/vllm.sh
  say "starting vLLM for ${RECIPE:-no recipe} (${MODEL_ID:-?}: max_len=${VLLM_MAX_LEN:-131072} kv=${VLLM_KV_DTYPE:-auto} util=${VLLM_GPU_UTIL:-0.90}, backend=:$BACKEND_PORT)"
  PORT="$BACKEND_PORT" vllm_start || { status "stage=serve_failed"; exit 1; }
  PROC="$VLLM_PROC"
elif [ "${ENGINE:-exl3}" = "sglang" ]; then
  . /content/sglang.sh
  say "starting SGLang for ${RECIPE:-no recipe} (${MODEL_ID:-?}: ctx=${SGLANG_CONTEXT:-1048576} kv=${SGLANG_KV_DTYPE:-auto} mem=${SGLANG_MEM_FRACTION:-0.85}, backend=:$BACKEND_PORT)"
  PORT="$BACKEND_PORT" sglang_start || { status "stage=serve_failed"; exit 1; }
  PROC="$SGLANG_PROC"
elif [ "${ENGINE:-exl3}" = "infernix" ]; then
  . /content/infernix.sh
  say "starting Infernix for ${RECIPE:-no recipe} (${MODEL_ID:-?}: spec=${INFERNIX_SPEC:-dflash2} kv=${INFERNIX_KV_DTYPE:-int8} ctx=${INFERNIX_CONTEXT:-auto}, backend=:$BACKEND_PORT)"
  PORT="$BACKEND_PORT" infernix_start || { status "stage=serve_failed"; exit 1; }
  PROC="$INFERNIX_PROC"
elif [ "${ENGINE:-exl3}" = "ninfer" ]; then
  . /content/ninfer.sh
  say "starting NInfer for ${RECIPE:-no recipe} (${MODEL_ID:-?}: spec=${NINFER_SPEC:-dspark} draft=${NINFER_DRAFT_TOKENS:-3} ctx=${NINFER_CONTEXT:-131072} experts=${NINFER_EXPERT_RESIDENCY:-host} ngram=${NINFER_NGRAM_RESIDENCY:-disk}, backend=:$BACKEND_PORT)"
  PORT="$BACKEND_PORT" ninfer_start || { status "stage=serve_failed"; exit 1; }
  PROC="$NINFER_PROC"
elif [ "${ENGINE:-exl3}" = "llamacpp" ]; then
  . /content/llamacpp.sh
  say "starting llama.cpp for ${RECIPE:-no recipe} (${MODEL_ID:-?}: ctx=${LLAMACPP_CONTEXT:-131072} slots=${LLAMACPP_SLOTS:-2} moe_cache=${LLAMACPP_MOE_CACHE_MIB:-0}MiB dspark=${LLAMACPP_DSPARK:-0}, backend=:$BACKEND_PORT)"
  PORT="$BACKEND_PORT" llamacpp_start || { status "stage=serve_failed"; exit 1; }
  PROC="$LLAMACPP_PROC"
else
  say "starting the API for ${RECIPE:-no recipe} (${MODEL_ID:-?}: cache=${CACHE_SIZE:-262144} cq=${CACHE_QUANT:-4} ccs=${CPU_CACHE_GB:-0}GB rcs=${RECURRENT_CACHE_GB:-4}GB ndt=${NDT:-4} gcs=${GCS:-4096} vision=${VISION:-0} yarn=${YARN_FACTOR:-0})"
  nohup $PY -u /content/api_server.py --port "$PORT" > "$LOG" 2>&1 &
  SERVER_PID=$!
  PROC='/content/api_server.py'
fi

server_alive() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill -0 "$SERVER_PID" 2>/dev/null && return 0
  fi
  pgrep -f "$PROC" >/dev/null 2>&1
}

# Give the launched server (and execv wrappers like vllm_start) a moment before the first check
sleep 3
polls=120
[[ "${ENGINE:-exl3}" == "maya" || "${ENGINE:-exl3}" == "infernix" || "${VARIANT:-GPU}" == "TPU" ]] && polls=180  # Maya/Infernix warm-up or TPU XLA compile
[[ "${ENGINE:-exl3}" == "llamacpp" || "${ENGINE:-exl3}" == "ninfer" ]] && polls=240  # Large 70-120 GiB cold load + host-pinned expert/VRAM cache warm-up
for _ in $(seq 1 "$polls"); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:$BACKEND_PORT/health" || true)
  [[ "$code" == "200" ]] && break
  if ! server_alive; then
    say "!! the model server died"; tail -80 "$LOG"; status "stage=serve_failed"; exit 1
  fi
  sleep 5
done
[[ "${code:-}" == "200" ]] || { say "!! never became healthy"; tail -80 "$LOG"; status "stage=serve_timeout"; exit 1; }
if [[ "$USE_STATUS_PROXY" = "1" ]]; then
  say "starting status_proxy on :$PUBLIC_PORT -> :$BACKEND_PORT (live /v1/status telemetry + VM abort)"
  nohup $PY -u /content/status_proxy.py --port "$PUBLIC_PORT" --backend-port "$BACKEND_PORT" --key-file "$KEY_FILE" > /content/status_proxy.log 2>&1 &
  pcode=""
  for _ in $(seq 1 15); do
    pcode=$(curl -s -o /dev/null -w '%{http_code}' -m 3 "http://127.0.0.1:$PUBLIC_PORT/health" || true)
    [[ "$pcode" == "200" ]] && break
    sleep 1
  done
  [[ "$pcode" == "200" ]] || { say "!! status_proxy failed to start"; tail -40 /content/status_proxy.log; status "stage=serve_failed"; exit 1; }
fi
PORT="$PUBLIC_PORT"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | sed 's/^/  /' || true
[ "${ENGINE:-exl3}" = "strata" ] && strata_warm   # its n-gram table into RAM (strata.sh)
[ "${ENGINE:-exl3}" = "llamacpp" ] && llamacpp_warm   # Engram table into RAM page cache when headroom permits

[[ -x /content/cloudflared ]] || curl -fsSL -o /content/cloudflared \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
  && chmod +x /content/cloudflared
# TUNNEL_TOKEN=<token from `cloudflared tunnel token <name>`> gives a STABLE hostname
# (a named tunnel with its public hostname already pointing at http://localhost:$PORT).
# Without it we get a quick tunnel, whose hostname changes on every restart.
if [[ -n "${TUNNEL_TOKEN:-}" ]]; then
  say "starting the NAMED tunnel (stable hostname)"
  nohup /content/cloudflared tunnel --no-autoupdate run --token "$TUNNEL_TOKEN" > "$TUNNEL_LOG" 2>&1 &
  URL="${PUBLIC_URL:-}"
  sleep 5
else
  URL=""
  for attempt in 1 2 3 4 5 6; do
    pkill -f 'cloudflare[d]' 2>/dev/null || true
    sleep 1
    : > "$TUNNEL_LOG"
    nohup /content/cloudflared tunnel --url "http://127.0.0.1:$PORT" --no-autoupdate > "$TUNNEL_LOG" 2>&1 &
    hit_429=0
    for _ in $(seq 1 20); do
      URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -1 || true)
      [[ -n "$URL" ]] && break
      if grep -qE 'status 429|Tunnelstore request failed' "$TUNNEL_LOG" 2>/dev/null; then
        hit_429=1
        break
      fi
      sleep 2
    done
    [[ -n "$URL" ]] && break
    wait_s=$(( attempt * 4 ))
    (( wait_s > 20 )) && wait_s=20
    if [[ "$hit_429" = "1" ]]; then
      say "quick tunnel rate-limited (HTTP 429, attempt $attempt/6); retrying in ${wait_s}s..."
    else
      say "quick tunnel did not publish URL (attempt $attempt/6); retrying in ${wait_s}s..."
    fi
    sleep "$wait_s"
  done
fi

if [[ -n "$URL" ]]; then
  say "waiting for tunnel DNS/edge to answer /health ($URL) ..."
  for _ in $(seq 1 15); do
    tcode=$(curl -fsS -o /dev/null -w '%{http_code}' -m 5 "$URL/health" 2>/dev/null || true)
    if [[ "$tcode" == "200" ]]; then
      say "tunnel /health answered 200"
      break
    fi
    pgrep -f '/content/cloudflared' >/dev/null 2>&1 || break
    sleep 3
  done
fi

# Everything the frontend needs to couple, in one file: it is fetched with a single
# `colab download` (the contents API -- `colab exec` goes through the kernel and can
# hang). Written before STATUS says ready, so a reader never sees a stale URL.
$PY - "$URL" "$PORT" "${RECIPE:-}" "${MODEL_ID:-}" <<'PY'
import json, pathlib, sys, time
url, port, recipe, model = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
key = pathlib.Path("/content/api-key.txt").read_text().strip()
pathlib.Path("/content/endpoint.json").write_text(json.dumps(
    {"url": url or None, "port": port, "key": key, "at": int(time.time()),
     "recipe": recipe or None, "model": model or None}))
PY

if [[ -n "$URL" ]]; then
  printf '%s\n' "$URL" > /content/url.txt
  status "stage=ready url=$URL port=$PORT"
  # never the key itself: this log is read back over `colab exec`, and a key in it is a key
  # anyone holding that output can spend the box with
  say "ready: $URL   (api key in $KEY_FILE)"
else
  status "stage=ready_no_tunnel port=$PORT"
  say "ready locally on :$PORT; no tunnel url (check $TUNNEL_LOG)"
fi
