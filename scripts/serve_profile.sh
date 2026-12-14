#!/usr/bin/env bash
# serve_profile.sh -- llama-server with the parallel-slot profile: N slots,
# continuous batching, quantised KV cache, and a context sized PER SLOT.
#
#   bash scripts/serve_profile.sh --slots 6 --model /srv/model.gguf \
#        --n-layers 48 --kv-heads 8 --head-dim 128
#   bash scripts/serve_profile.sh --dry-run --slots 6 \
#        --n-layers 48 --kv-heads 8 --head-dim 128 --weights-gb 15.5
#
# Why (debate-cc.md / debate-dsh.md, "the throughput lever"): decode is ~97% of
# model time and batch-1 decode is memory-bandwidth bound -- every token re-reads
# the weights for ONE sequence. With -np N --cont-batching a batched step reads
# the weights once for all N live slots, so AGGREGATE decode scales until the GPU
# is compute-bound. q8_0 KV halves the cache so N slots fit beside the weights.
# The gain is not asserted here; scripts/bench_throughput.py measures it.
#
# CONTEXT IS PER SLOT (--no-kv-unified). Current llama.cpp defaults --kv-unified
# on (a shared pool where one long slot can exceed SLOT_CTX and starve peers).
# Passing --no-kv-unified enforces classic split-KV (n_ctx_slot = n_ctx / -np),
# so N slots that EACH need SLOT_CTX tokens need -c N*SLOT_CTX. The literal
# "-c 6144 -np 6" would leave 1024 tokens per slot -- under the prompt alone.
#
# VRAM BUDGET (checked against nvidia-smi free VRAM before starting; refuses to
# start if total > free VRAM):
#   KV_per_slot = n_layers x n_kv_heads x head_dim x SLOT_CTX x 2 (K and V)
#                 x bytes_per_value            (q8_0: 34 B per 32 values = 1.0625)
#   total       = weights + N x KV_per_slot + compute_buffer
#
# NO SILENT GEOMETRY DEFAULTS: --n-layers, --kv-heads and --head-dim are
# required flags (read them from llama-server's startup log or gguf_dump.py).
# Weights come from the GGUF file size when the file is on this box, or from
# --weights-gb. Note: this formula assumes uniform full-attention GQA with
# head_dim_k == head_dim_v; hybrid SWA / MLA models may differ.
set -euo pipefail

usage() {
  cat <<EOF
usage: $0 --n-layers L --kv-heads H --head-dim D
                 [--slots N] [--slot-ctx C] [--model PATH | --model-file NAME]
                 [--port P] [--ngl L] [--api-key K] [--host H]
                 [--work DIR] [--server PATH] [--pidfile PATH]
                 [--kv-bytes B] [--weights-gb G] [--compute-gb G]
                 [--vram-gb G] [--dry-run] [--] [extra llama-server args]
  N slots each with C tokens of context (--no-kv-unified), continuous batching,
  q8_0 K/V cache. Required model KV geometry flags have no silent defaults:
    --n-layers L   number of transformer layers
    --kv-heads H   number of KV attention heads (n_head_kv)
    --head-dim D   head dimension (head_dim)
  Checks computed VRAM budget against nvidia-smi free VRAM (or --vram-gb) and
  refuses to start when the budget does not fit. --dry-run prints the VRAM
  budget and the exact command line (with --api-key redacted) without starting
  or stopping anything; it still exits non-zero if geometry is missing or the
  computed budget exceeds available VRAM.
EOF
}

SLOTS="${SLOTS:-6}"
SLOT_CTX="${SLOT_CTX:-6144}"
PORT="${PORT:-8080}"
NGL="${NGL:-99}"
API_KEY="${API_KEY:-}"
BIND_HOST="${HOST:-0.0.0.0}"
WORK="${WORK:-$PWD/.serve_work}"
SERVER="${SERVER:-$WORK/llama.cpp/build/bin/llama-server}"
PIDFILE="${PIDFILE:-}"
MODEL_PATH="${MODEL_PATH:-}"
MODEL_FILE="${MODEL_FILE:-}"
# No silent geometry defaults: must be passed explicitly on the CLI.
N_LAYERS=""
KV_HEADS=""
HEAD_DIM=""
KV_BYTES="${KV_BYTES:-1.0625}"
WEIGHTS_GB="${WEIGHTS_GB:-}"
COMPUTE_GB="${COMPUTE_GB:-1.0}"
VRAM_GB="${VRAM_GB:-}"
DRY_RUN=0
EXTRA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --slots)      SLOTS="${2:?--slots requires a value}"; shift 2 ;;
    --slot-ctx)   SLOT_CTX="${2:?--slot-ctx requires a value}"; shift 2 ;;
    --model)      MODEL_PATH="${2:?--model requires a value}"; shift 2 ;;
    --model-file) MODEL_FILE="${2:?--model-file requires a value}"; shift 2 ;;
    --port)       PORT="${2:?--port requires a value}"; shift 2 ;;
    --ngl)        NGL="${2:?--ngl requires a value}"; shift 2 ;;
    --api-key)    API_KEY="${2:?--api-key requires a value}"; shift 2 ;;
    --host)       BIND_HOST="${2:?--host requires a value}"; shift 2 ;;
    --work)       WORK="${2:?--work requires a value}"; shift 2 ;;
    --server)     SERVER="${2:?--server requires a value}"; shift 2 ;;
    --pidfile)    PIDFILE="${2:?--pidfile requires a value}"; shift 2 ;;
    --n-layers)   N_LAYERS="${2:?--n-layers requires a value}"; shift 2 ;;
    --kv-heads)   KV_HEADS="${2:?--kv-heads requires a value}"; shift 2 ;;
    --head-dim)   HEAD_DIM="${2:?--head-dim requires a value}"; shift 2 ;;
    --kv-bytes)   KV_BYTES="${2:?--kv-bytes requires a value}"; shift 2 ;;
    --weights-gb) WEIGHTS_GB="${2:?--weights-gb requires a value}"; shift 2 ;;
    --compute-gb) COMPUTE_GB="${2:?--compute-gb requires a value}"; shift 2 ;;
    --vram-gb)    VRAM_GB="${2:?--vram-gb requires a value}"; shift 2 ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    --)           shift; EXTRA+=("$@"); break ;;
    *)            echo "!! unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# --- required explicit geometry (no silent defaults) -----------------------
MISSING_GEOM=()
[ -n "$N_LAYERS" ] || MISSING_GEOM+=(--n-layers)
[ -n "$KV_HEADS" ] || MISSING_GEOM+=(--kv-heads)
[ -n "$HEAD_DIM" ] || MISSING_GEOM+=(--head-dim)
if [ ${#MISSING_GEOM[@]} -gt 0 ]; then
  echo "!! missing required model KV geometry flag(s): ${MISSING_GEOM[*]}" >&2
  echo "   pass --n-layers L --kv-heads H --head-dim D (read from llama-server startup log or gguf_dump.py)" >&2
  exit 2
fi

for pair in "slots:$SLOTS" "slot-ctx:$SLOT_CTX" "port:$PORT" \
            "n-layers:$N_LAYERS" "kv-heads:$KV_HEADS" "head-dim:$HEAD_DIM"; do
  name="${pair%%:*}"; val="${pair#*:}"
  [[ "$val" =~ ^[1-9][0-9]*$ ]] || { echo "!! --$name must be a positive integer (got '$val')" >&2; exit 2; }
done
[[ "$NGL" =~ ^[0-9]+$ ]] || { echo "!! --ngl must be a non-negative integer (got '$NGL')" >&2; exit 2; }

check_positive_num() {
  local name="$1" val="$2"
  [[ "$val" =~ ^[0-9]+(\.[0-9]+)?$ ]] && awk -v v="$val" 'BEGIN{exit !(v > 0)}' \
    || { echo "!! --$name must be a positive number (got '$val')" >&2; exit 2; }
}
check_nonneg_num() {
  local name="$1" val="$2"
  [[ "$val" =~ ^[0-9]+(\.[0-9]+)?$ ]] \
    || { echo "!! --$name must be a non-negative number (got '$val')" >&2; exit 2; }
}

check_positive_num "kv-bytes" "$KV_BYTES"
check_nonneg_num "compute-gb" "$COMPUTE_GB"
[ -z "$WEIGHTS_GB" ] || check_nonneg_num "weights-gb" "$WEIGHTS_GB"
[ -z "$VRAM_GB" ] || check_positive_num "vram-gb" "$VRAM_GB"

[ -n "$PIDFILE" ] || PIDFILE="$WORK/llama-server-${PORT}.pid"

# --- model + weights -------------------------------------------------------
if [ -z "$MODEL_PATH" ] && [ -n "$MODEL_FILE" ]; then
  MODEL_PATH="$WORK/models/$MODEL_FILE"
fi

if [ "$DRY_RUN" != 1 ]; then
  [ -x "$SERVER" ] || { echo "!! no llama-server at $SERVER -- run serve_remote.sh / the build cell first, or pass --server PATH" >&2; exit 1; }
  [ -n "$MODEL_PATH" ] || { echo "!! no model specified -- pass --model PATH or --model-file NAME" >&2; exit 1; }
  [ -f "$MODEL_PATH" ] || { echo "!! no model at $MODEL_PATH -- pass --model PATH or download MODEL_FILE into $WORK/models" >&2; exit 1; }
fi

MODEL_CMD_ARG="${MODEL_PATH:-MODEL.gguf}"
if [ -n "$WEIGHTS_GB" ]; then
  WEIGHTS_NUM="$WEIGHTS_GB"
  WEIGHTS_DISPLAY="$WEIGHTS_GB  (--weights-gb)"
elif [ -n "$MODEL_PATH" ] && [ -f "$MODEL_PATH" ]; then
  WEIGHTS_BYTES="$(stat -c %s "$MODEL_PATH" 2>/dev/null || stat -f %z "$MODEL_PATH")"
  WEIGHTS_NUM="$(awk -v b="$WEIGHTS_BYTES" 'BEGIN{printf "%.2f", b/1073741824}')"
  WEIGHTS_DISPLAY="$WEIGHTS_NUM  (file size of $MODEL_PATH)"
else
  WEIGHTS_NUM="0"
  WEIGHTS_DISPLAY="UNKNOWN (${MODEL_PATH:-no --model} not found and --weights-gb unset) -- total below EXCLUDES weights"
fi

# --- VRAM budget + GPU free-memory check -----------------------------------
CTX=$(( SLOTS * SLOT_CTX ))
KV_PER_SLOT="$(awk -v L="$N_LAYERS" -v H="$KV_HEADS" -v D="$HEAD_DIM" -v C="$SLOT_CTX" -v B="$KV_BYTES" \
  'BEGIN{printf "%.3f", L*H*D*C*2*B/1073741824}')"
KV_TOTAL="$(awk -v k="$KV_PER_SLOT" -v n="$SLOTS" 'BEGIN{printf "%.2f", k*n}')"
TOTAL_GB="$(awk -v w="$WEIGHTS_NUM" -v kv="$KV_TOTAL" -v cb="$COMPUTE_GB" 'BEGIN{printf "%.2f", w+kv+cb}')"

FREE_VRAM_GB=""
VRAM_SOURCE=""
if [ -n "$VRAM_GB" ]; then
  FREE_VRAM_GB="$(awk -v v="$VRAM_GB" 'BEGIN{printf "%.2f", v}')"
  VRAM_SOURCE="--vram-gb"
elif command -v nvidia-smi >/dev/null 2>&1; then
  SMI_RAW="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null || true)"
  FREE_VRAM_GB="$(printf '%s\n' "$SMI_RAW" | awk '/^[[:space:]]*[0-9]+(\.[0-9]+)?[[:space:]]*$/ {s+=$1; n++} END{if (n>0 && s>0) printf "%.2f", s/1024}')"
  [ -z "$FREE_VRAM_GB" ] || VRAM_SOURCE="nvidia-smi free VRAM"
fi

# --- the command -----------------------------------------------------------
# -fa on: llama.cpp requires flash attention for a quantised (q8_0) V cache.
# --no-kv-unified: current llama.cpp defaults to a unified KV pool where one
#   long slot can starve peers; disabling it enforces per-slot -c / -np = SLOT_CTX.
# --cont-batching: passed explicitly so the profile is legible in `ps` / dry-run.
CMD=("$SERVER" -m "$MODEL_CMD_ARG" -ngl "$NGL" -c "$CTX" -np "$SLOTS"
     --cont-batching --no-kv-unified
     --cache-type-k q8_0 --cache-type-v q8_0 -fa on
     --host "$BIND_HOST" --port "$PORT")
DISPLAY_CMD=("${CMD[@]}")
if [ -n "$API_KEY" ]; then
  CMD+=(--api-key "$API_KEY")
  DISPLAY_CMD+=(--api-key "REDACTED")
fi
CMD+=(${EXTRA[@]+"${EXTRA[@]}"})
DISPLAY_CMD+=(${EXTRA[@]+"${EXTRA[@]}"})

print_budget() {
  echo ">> VRAM budget (GiB) = weights + $SLOTS x KV_per_slot($SLOT_CTX ctx) + compute buffer; must fit free GPU VRAM"
  echo "   weights         : $WEIGHTS_DISPLAY"
  echo "   KV per slot     : $KV_PER_SLOT  = $N_LAYERS layers x $KV_HEADS kv-heads x $HEAD_DIM head-dim x $SLOT_CTX ctx x 2 (K,V) x $KV_BYTES B/value"
  echo "   x $SLOTS slots    : $KV_TOTAL"
  echo "   compute buffer  : $COMPUTE_GB  (estimate; llama-server prints the real figure at startup)"
  echo "   total           : $TOTAL_GB   [$SLOTS slots x $SLOT_CTX ctx = -c $CTX, --no-kv-unified, q8_0 KV, cont-batching]"
  if [ -n "$FREE_VRAM_GB" ]; then
    echo "   available VRAM  : $FREE_VRAM_GB  ($VRAM_SOURCE)"
  else
    echo "   available VRAM  : UNKNOWN (nvidia-smi unavailable and --vram-gb unset)"
  fi
}

print_budget

# Refuse whenever the computed budget exceeds available VRAM (runs BEFORE any
# server stop/start, and also fails --dry-run when the budget does not fit).
if [ -n "$FREE_VRAM_GB" ]; then
  if awk -v t="$TOTAL_GB" -v f="$FREE_VRAM_GB" 'BEGIN{exit !(t > f)}'; then
    echo "!! REFUSING: computed VRAM budget (${TOTAL_GB} GiB) exceeds available VRAM (${FREE_VRAM_GB} GiB from ${VRAM_SOURCE})" >&2
    echo "   reduce --slots or --slot-ctx, or use smaller weights" >&2
    exit 1
  fi
elif [ "$DRY_RUN" != 1 ]; then
  echo "!! REFUSING to start: cannot read free GPU VRAM (nvidia-smi unavailable or returned no GPU)" >&2
  echo "   pass --vram-gb G only if you know the available VRAM" >&2
  exit 1
fi

if [ "$DRY_RUN" = 1 ]; then
  echo ">> command (dry run -- nothing started, nothing killed):"
  printf '   '; printf '%q ' "${DISPLAY_CMD[@]}"; echo
  exit 0
fi

# Stop ONLY the previous server recorded in our per-port pidfile (never
# `pkill -f llama-server`, which matches this script's own argv when --server
# .../llama-server is passed, and never before the refusal checks above).
stop_previous_server() {
  [ -f "$PIDFILE" ] || return 0
  local old_pid old_args server_base
  old_pid="$(tr -d '[:space:]' < "$PIDFILE" 2>/dev/null || true)"
  server_base="$(basename "$SERVER")"
  if [[ "$old_pid" =~ ^[1-9][0-9]*$ ]] && [ "$old_pid" != "$$" ] && kill -0 "$old_pid" 2>/dev/null; then
    old_args="$(ps -p "$old_pid" -o args= 2>/dev/null || true)"
    if [[ "$old_args" == *"$server_base"* || "$old_args" == *"llama-server"* ]]; then
      echo ">> stopping previous server on port $PORT (pid $old_pid from $PIDFILE)"
      kill "$old_pid" 2>/dev/null || true
      sleep 1
    fi
  fi
  rm -f "$PIDFILE"
}

stop_previous_server
mkdir -p "$(dirname "$PIDFILE")"
echo "$$" > "$PIDFILE"
echo ">> serving on $BIND_HOST:$PORT  ($SLOTS slots x $SLOT_CTX ctx, --no-kv-unified, cont-batching, q8_0 KV, -ngl $NGL, flash-attn)"
exec "${CMD[@]}"
