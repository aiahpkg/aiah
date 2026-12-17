#!/usr/bin/env bash
set -euo pipefail

chmod +x "$TOK_DIR/aiah-metal-tokenizer"
pre_sig=''
if [[ -d "$PREFIX_CACHE_DIR" ]]; then
  pre_sig=$(find "$PREFIX_CACHE_DIR" -type f -printf '%P %s %T@\n' 2>/dev/null | sort | sha256sum | awk '{print $1}')
fi
pre_slots_sig=''
if [[ -d "$PREFIX_SLOTS_CACHE_DIR" ]]; then
  pre_slots_sig=$(find "$PREFIX_SLOTS_CACHE_DIR" -type f -printf '%P %s %T@\n' 2>/dev/null | sort | sha256sum | awk '{print $1}')
fi
serve_pidfile="$RUNNER_TEMP/metal-serve.pid"
rm -f "$serve_pidfile"
# Overlap tokenizer integration tests with serve.mts startup.
(
  AIAH_METAL_TOKENIZER_BIN="$TOK_DIR/aiah-metal-tokenizer" \
  AIAH_METAL_TOKENIZER_MODEL="$GEMMA_GUEST/model.gguf" \
    node --test test/integration/metal/tokenizer.test.mts
) &
tok_test_pid=$!
# The runner owns the log. Only the child needs the KVM group.
# shellcheck disable=SC2024
serve_entry='scripts/boot/metal/serve.mts'
if [[ -s dist/metal-serve.mjs ]]; then
  serve_entry='dist/metal-serve.mjs'
fi
setsid sudo runuser -u "$USER" -g kvm -- env AIAH_REQUIRE_KVM=true AIAH_NODE="$(command -v node)" AIAH_METAL_KVM_BIN="$AIAH_METAL_KVM_BIN" AIAH_METAL_PREFIX_CACHE_DIR="$PREFIX_CACHE_DIR" AIAH_METAL_PREFIX_SLOTS_CACHE_DIR="$PREFIX_SLOTS_CACHE_DIR" AIAH_METAL_MODEL_FAMILY="${AIAH_METAL_MODEL_FAMILY:-}" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-q6k}" AIAH_METAL_REPACK_TILE4="${AIAH_METAL_REPACK_TILE4:-0}" \
  node "$serve_entry" --guest-dir "$GEMMA_GUEST" --model "$GEMMA_GUEST/model.gguf" \
  --tokenizer-bin "$TOK_DIR/aiah-metal-tokenizer" --port 8403 --pidfile "$serve_pidfile" >"$RUNNER_TEMP/metal-serve.log" 2>&1 &
pid=$!
stop_serve() {
  local stop_pid=''
  if [[ -f "$serve_pidfile" ]]; then
    stop_pid=$(cat "$serve_pidfile" 2>/dev/null || true)
  fi
  if [[ -n "$stop_pid" ]] && kill -0 "$stop_pid" 2>/dev/null; then
    kill "$stop_pid" 2>/dev/null || true
    for ((w=0; w<100; w++)); do
      if ! kill -0 "$stop_pid" 2>/dev/null; then break; fi
      sleep 0.05
    done
  elif kill -0 "$pid" 2>/dev/null; then
    kill -- -"$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
    for ((w=0; w<100; w++)); do
      if ! kill -0 "$pid" 2>/dev/null; then break; fi
      sleep 0.05
    done
  fi
  rm -f "$serve_pidfile"
}
trap stop_serve EXIT
wait "$tok_test_pid"
serve_ready=false
for ((i=0; i<300; i++)); do
  if curl -fsS --max-time 1 http://127.0.0.1:8403/health >/dev/null 2>&1; then
    serve_ready=true
    break
  fi
  serve_pid=$(cat "$serve_pidfile" 2>/dev/null || true)
  if [[ -n "$serve_pid" ]]; then
    if ! kill -0 "$serve_pid" 2>/dev/null; then break; fi
  elif [[ ! -d /proc/$pid ]] && ! kill -0 "$pid" 2>/dev/null; then
    break
  fi
  sleep 0.05
done
[[ "$serve_ready" == "true" ]]
node scripts/boot/metal/check/review.mts http://127.0.0.1:8403/v1 --with-tools
stop_serve
grep -E '^metal-generation ' "$RUNNER_TEMP/metal-serve.log" | tail -20 || true
node scripts/boot/metal/ci/roofline-summary.mts --mode publish || true
save_pids=()
if [[ "${PREFIX_RUNNER_TEMP:-}" == /dev/shm/* ]]; then mkdir -p "$PREFIX_RUNNER_TEMP"; fi
if [[ -d "$PREFIX_CACHE_DIR" ]]; then
  post_sig=$(find "$PREFIX_CACHE_DIR" -type f -printf '%P %s %T@\n' 2>/dev/null | sort | sha256sum | awk '{print $1}')
  if [[ -n "$post_sig" && "$post_sig" != "$pre_sig" ]]; then
    (RUNNER_TEMP="${PREFIX_RUNNER_TEMP:-$RUNNER_TEMP}" node .vowen/scripts/cache/save.mts --key "$PREFIX_KEY" --path "$PREFIX_CACHE_DIR" || true) &
    save_pids+=($!)
  fi
fi
if [[ -f "$PREFIX_SLOTS_CACHE_DIR/prefix-cache-slots.json" ]]; then
  post_slots_sig=$(find "$PREFIX_SLOTS_CACHE_DIR" -type f -printf '%P %s %T@\n' 2>/dev/null | sort | sha256sum | awk '{print $1}')
  if [[ -n "$post_slots_sig" && "$post_slots_sig" != "$pre_slots_sig" ]]; then
    (RUNNER_TEMP="${PREFIX_RUNNER_TEMP:-$RUNNER_TEMP}" node .vowen/scripts/cache/save.mts --key "$PREFIX_SLOTS_KEY" --path "$PREFIX_SLOTS_CACHE_DIR" || true) &
    save_pids+=($!)
  fi
fi
# Pre-seed aiah-metal-tok-v1-<sha256> using prepare.sh's exact path so post-publish review runs hit immediately.
tok_stage_dir="$RUNNER_TEMP/aiah-metal-bin"
if [[ -x "$TOK_DIR/aiah-metal-tokenizer" ]]; then
  tok_bin_sha=$(sha256sum "$TOK_DIR/aiah-metal-tokenizer" | awk '{print $1}')
  mkdir -p "$tok_stage_dir"
  cp -f "$TOK_DIR/aiah-metal-tokenizer" "$tok_stage_dir/aiah-metal-tokenizer"
  (node .vowen/scripts/cache/save.mts --key "aiah-metal-tok-v1-${tok_bin_sha}" --path "$tok_stage_dir" || true) &
  save_pids+=($!)
fi
if [[ "${ORACLE_HIT:-false}" != "true" && -f "$ORACLE_DIR/oracle.json" ]]; then
  (node .vowen/scripts/cache/save.mts --key "$ORACLE_KEY" --path "$ORACLE_DIR" || true) &
  save_pids+=($!)
fi
if [[ "${KVM_HIT:-false}" != "true" && -x "$KVM_DIR/aiah-kvm" ]]; then
  (node .vowen/scripts/cache/save.mts --key "$KVM_KEY" --path "$KVM_DIR" || true) &
  save_pids+=($!)
fi
for spid in "${save_pids[@]+"${save_pids[@]}"}"; do
  wait "$spid" || true
done
if [[ "${PREFIX_RUNNER_TEMP:-}" == /dev/shm/* ]]; then rm -rf -- "$PREFIX_RUNNER_TEMP"; fi
rm -rf -- "$tok_stage_dir"
