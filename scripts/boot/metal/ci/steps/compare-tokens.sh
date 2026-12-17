#!/usr/bin/env bash
set -euo pipefail

stop_direct_oracle() {
  if [[ -f "$RUNNER_TEMP/direct.pid" ]]; then
    local llama_pid=''
    read -r llama_pid < "$RUNNER_TEMP/direct.pid" 2>/dev/null || true
    if [[ -n "$llama_pid" ]] && kill -0 "$llama_pid" 2>/dev/null; then
      kill "$llama_pid" 2>/dev/null || true
      for ((w=0; w<60; w++)); do
        if ! kill -0 "$llama_pid" 2>/dev/null; then break; fi
        sleep 0.05
      done
      if kill -0 "$llama_pid" 2>/dev/null; then
        kill -9 "$llama_pid" 2>/dev/null || true
      fi
    fi
    rm -f -- "$RUNNER_TEMP/direct.pid"
  fi
}
trap stop_direct_oracle EXIT
# Hoist persistent prefix cache restores (Slot 0 + RAM slots, parallel Range) and ELF loader
# fuzzing off Prepare virtualization's critical path while token verification runs.
(
  if [[ "${PREFIX_RUNNER_TEMP:-}" == /dev/shm/* ]]; then mkdir -p "$PREFIX_RUNNER_TEMP"; fi
  RUNNER_TEMP="${PREFIX_RUNNER_TEMP:-$RUNNER_TEMP}" node scripts/boot/metal/restore-caches.mts \
    --job --key "$PREFIX_KEY" --restore-key "$PREFIX_RESTORE_KEY" --path "$PREFIX_CACHE_DIR" --parallel-download \
    --job --key "$PREFIX_SLOTS_KEY" --restore-key "$PREFIX_SLOTS_RESTORE_KEY" --path "$PREFIX_SLOTS_CACHE_DIR" --parallel-download || true
  if [[ "${PREFIX_RUNNER_TEMP:-}" == /dev/shm/* ]]; then rm -rf -- "$PREFIX_RUNNER_TEMP"; fi
) &
prefix_restore_pid=$!
(
  nice -n 19 gcc -O1 -fsanitize=address,undefined -Wall -Wextra scripts/boot/metal/fuzz-kvm-elf.c -o "$RUNNER_TEMP/fuzz-kvm-elf"
  nice -n 19 "$RUNNER_TEMP/fuzz-kvm-elf"
) &
fuzz_pid=$!
check_rc=0
if [[ "${ORACLE_HIT:-false}" == "true" && -f "$ORACLE_DIR/oracle.json" ]]; then
  sudo runuser -u "$USER" -g kvm -- env AIAH_CONTEXT=2048 AIAH_REQUIRE_KVM=true AIAH_REQUIRE_SMP=true AIAH_METAL_VCPUS=4 AIAH_METAL_KVM_BIN="$AIAH_METAL_KVM_BIN" AIAH_METAL_MODEL_FAMILY="${AIAH_METAL_MODEL_FAMILY:-}" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-q6k}" AIAH_METAL_REPACK_TILE4="${AIAH_METAL_REPACK_TILE4:-0}" "$(command -v node)" scripts/boot/metal/check/index.mts "$GEMMA_GUEST" --oracle-file "$ORACLE_DIR/oracle.json" || check_rc=$?
else
  ready=false
  for ((i=0; i<400; i++)); do
    if curl -fsS --max-time 1 http://127.0.0.1:8402/health >/dev/null 2>&1; then
      ready=true
      break
    fi
    sleep 0.05
  done
  if [[ "$ready" != "true" ]]; then
    check_rc=1
  else
    sudo runuser -u "$USER" -g kvm -- env AIAH_CONTEXT=2048 AIAH_REQUIRE_KVM=true AIAH_REQUIRE_SMP=true AIAH_METAL_VCPUS=4 AIAH_METAL_KVM_BIN="$AIAH_METAL_KVM_BIN" AIAH_METAL_MODEL_FAMILY="${AIAH_METAL_MODEL_FAMILY:-}" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-q6k}" AIAH_METAL_REPACK_TILE4="${AIAH_METAL_REPACK_TILE4:-0}" "$(command -v node)" scripts/boot/metal/check/index.mts "$GEMMA_GUEST" http://127.0.0.1:8402 --oracle-file "$ORACLE_DIR/oracle.json" || check_rc=$?
  fi
fi
stop_direct_oracle
wait "$prefix_restore_pid" || true
fuzz_rc=0
wait "$fuzz_pid" || fuzz_rc=$?
if (( check_rc != 0 )); then exit "$check_rc"; fi
exit "$fuzz_rc"
