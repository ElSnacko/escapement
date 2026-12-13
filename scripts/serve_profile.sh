#!/usr/bin/env bash
# serve_profile.sh -- llama-server with the parallel-slot profile: N slots,
# continuous batching, quantised KV cache, and a context sized PER SLOT.
#
#   bash scripts/serve_profile.sh                              # 6 slots, defaults
#   bash scripts/serve_profile.sh --slots 8 --model /srv/model.gguf
#   bash scripts/serve_profile.sh --dry-run --slots 6           # print command + VRAM budget
#
# Why (debate-cc.md / debate-dsh.md, "the throughput lever"): decode is ~97% of
# model time and batch-1 decode is memory-bandwidth bound -- every token re-reads
# the weights for ONE sequence. With -np N --cont-batching a batched step reads
# the weights once for all N live slots, so AGGREGATE decode scales until the GPU
# is compute-bound. q8_0 KV halves the cache so N slots fit beside the weights.
# The gain is not asserted here; scripts/bench_throughput.py measures it.
#
# CONTEXT IS PER SLOT. llama.cpp splits -c evenly across the -np slots
# (n_ctx_slot = n_ctx / n_parallel), so N slots that EACH need SLOT_CTX tokens
# need -c N*SLOT_CTX. The literal "-c 6144 -np 6" would leave 1024 tokens per
# slot -- under the prompt alone. --slot-ctx (6144) is the chosen per-slot
# context: the observed working context is ~6-8k against an 8192 ceiling, and
# 6144 bounds the KV bill; raise it if bench trials end status=context_full.
#
# VRAM BUDGET (printed below; weights + N x KV at the chosen context must fit
# with headroom). Arithmetic, with every input a flag:
#   KV_per_slot = n_layers x n_kv_heads x head_dim x SLOT_CTX x 2 (K and V)
#                 x bytes_per_value            (q8_0: 34 B per 32 values = 1.0625)
#   total       = weights + N x KV_per_slot + compute_buffer
# Worked example with the defaults (30B-class dense: 48 layers, 8 KV heads,
# head_dim 128; 6144 ctx; q8_0; 15.5 GiB weights; ~1 GiB compute buffer):
#   48 x 8 x 128 x 6144 x 2 x 1.0625 B = 0.598 GiB per slot
#   6 slots -> 3.59 GiB;  + 15.5 + 1.0  = 20.1 GiB on a 24 GiB card (3.9 GiB spare)
# The architecture defaults are the reference model's, NOT yours: set
# --n-layers/--kv-heads/--head-dim from llama-server's startup log (or
# gguf-py/scripts/gguf_dump.py). Weights come from the GGUF file size when the
# file is on this box, else --weights-gb.
set -euo pipefail

usage() {
  cat <<EOF
usage: $0 [--slots N] [--slot-ctx C] [--model PATH | --model-file NAME]
                 [--port P] [--ngl L] [--api-key K] [--host H]
                 [--work DIR] [--server PATH]
                 [--n-layers L] [--kv-heads H] [--head-dim D] [--kv-bytes B]
                 [--weights-gb G] [--compute-gb G] [--dry-run] [--] [extra llama-server args]
  N slots each with C tokens of context, continuous batching, q8_0 K/V cache.
  Same env/defaults as serve_remote.sh / swap_model.sh (PORT, NGL, API_KEY,
  WORK, MODEL_FILE). --dry-run prints the VRAM budget and the exact command
  line without starting or stopping anything.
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
MODEL_PATH="${MODEL_PATH:-}"
MODEL_FILE="${MODEL_FILE:-gemma-4-E4B-it-UD-Q5_K_XL.gguf}"
N_LAYERS="${N_LAYERS:-48}"
KV_HEADS="${KV_HEADS:-8}"
HEAD_DIM="${HEAD_DIM:-128}"
KV_BYTES="${KV_BYTES:-1.0625}"
WEIGHTS_GB="${WEIGHTS_GB:-}"
COMPUTE_GB="${COMPUTE_GB:-1.0}"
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
    --n-layers)   N_LAYERS="${2:?--n-layers requires a value}"; shift 2 ;;
    --kv-heads)   KV_HEADS="${2:?--kv-heads requires a value}"; shift 2 ;;
    --head-dim)   HEAD_DIM="${2:?--head-dim requires a value}"; shift 2 ;;
    --kv-bytes)   KV_BYTES="${2:?--kv-bytes requires a value}"; shift 2 ;;
    --weights-gb) WEIGHTS_GB="${2:?--weights-gb requires a value}"; shift 2 ;;
    --compute-gb) COMPUTE_GB="${2:?--compute-gb requires a value}"; shift 2 ;;
    --dry-run)    DRY_RUN=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    --)           shift; EXTRA+=("$@"); break ;;
    *)            echo "!! unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for pair in "slots:$SLOTS" "slot-ctx:$SLOT_CTX" "n-layers:$N_LAYERS" "kv-heads:$KV_HEADS" "head-dim:$HEAD_DIM"; do
  name="${pair%%:*}"; val="${pair#*:}"
  [[ "$val" =~ ^[1-9][0-9]*$ ]] || { echo "!! --$name must be a positive integer (got '$val')" >&2; exit 2; }
done
[[ "$KV_BYTES" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "!! --kv-bytes must be a positive number (got '$KV_BYTES')" >&2; exit 2; }

# --- model + weights -------------------------------------------------------
[ -n "$MODEL_PATH" ] || MODEL_PATH="$WORK/models/$MODEL_FILE"
if [ -f "$MODEL_PATH" ]; then
  WEIGHTS_BYTES="$(stat -c %s "$MODEL_PATH" 2>/dev/null || stat -f %z "$MODEL_PATH")"
  WEIGHTS_NUM="$(awk -v b="$WEIGHTS_BYTES" 'BEGIN{printf "%.2f", b/1073741824}')"
  WEIGHTS_DISPLAY="$WEIGHTS_NUM  (file size of $MODEL_PATH)"
elif [ -n "$WEIGHTS_GB" ]; then
  WEIGHTS_NUM="$WEIGHTS_GB"
  WEIGHTS_DISPLAY="$WEIGHTS_GB  (--weights-gb; $MODEL_PATH not on this box)"
else
  WEIGHTS_NUM="0"
  WEIGHTS_DISPLAY="UNKNOWN ($MODEL_PATH not found and --weights-gb unset) -- total below EXCLUDES weights"
fi

# --- the command -----------------------------------------------------------
# -fa on: llama.cpp requires flash attention for a quantised (q8_0) V cache.
# --cont-batching is default-on in current builds; passed explicitly so the
# profile is legible in `ps` and in the dry run.
CTX=$(( SLOTS * SLOT_CTX ))
CMD=("$SERVER" -m "$MODEL_PATH" -ngl "$NGL" -c "$CTX" -np "$SLOTS" --cont-batching
     --cache-type-k q8_0 --cache-type-v q8_0 -fa on
     --host "$BIND_HOST" --port "$PORT")
[ -n "$API_KEY" ] && CMD+=(--api-key "$API_KEY")
CMD+=(${EXTRA[@]+"${EXTRA[@]}"})

print_budget() {
  local kv_per_slot kv_total total
  kv_per_slot="$(awk -v L="$N_LAYERS" -v H="$KV_HEADS" -v D="$HEAD_DIM" -v C="$SLOT_CTX" -v B="$KV_BYTES" \
    'BEGIN{printf "%.3f", L*H*D*C*2*B/1073741824}')"
  kv_total="$(awk -v k="$kv_per_slot" -v n="$SLOTS" 'BEGIN{printf "%.2f", k*n}')"
  total="$(awk -v w="$WEIGHTS_NUM" -v kv="$kv_total" -v cb="$COMPUTE_GB" 'BEGIN{printf "%.2f", w+kv+cb}')"
  echo ">> VRAM budget (GiB) = weights + $SLOTS x KV_per_slot($SLOT_CTX ctx) + compute buffer; must fit the card with headroom"
  echo "   weights         : $WEIGHTS_DISPLAY"
  echo "   KV per slot     : $kv_per_slot  = $N_LAYERS layers x $KV_HEADS kv-heads x $HEAD_DIM head-dim x $SLOT_CTX ctx x 2 (K,V) x $KV_BYTES B/value"
  echo "   x $SLOTS slots    : $kv_total"
  echo "   compute buffer  : $COMPUTE_GB  (estimate; llama-server prints the real figure at startup)"
  echo "   total           : $total   [$SLOTS slots x $SLOT_CTX ctx = -c $CTX, q8_0 KV, cont-batching]"
}

if [ "$DRY_RUN" = 1 ]; then
  print_budget
  echo ">> command (dry run -- nothing started, nothing killed):"
  printf '   '; printf '%q ' "${CMD[@]}"; echo
  exit 0
fi

[ -x "$SERVER" ] || { echo "!! no llama-server at $SERVER -- run serve_remote.sh / the build cell first, or pass --server PATH" >&2; exit 1; }
[ -f "$MODEL_PATH" ] || { echo "!! no model at $MODEL_PATH -- pass --model PATH or download MODEL_FILE into $WORK/models" >&2; exit 1; }

print_budget
pkill -f llama-server 2>/dev/null || true
sleep 2
echo ">> serving on $BIND_HOST:$PORT  ($SLOTS slots x $SLOT_CTX ctx, cont-batching, q8_0 KV, -ngl $NGL, flash-attn)"
exec "${CMD[@]}"
