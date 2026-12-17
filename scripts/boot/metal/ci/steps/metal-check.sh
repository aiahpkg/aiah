#!/usr/bin/env bash
set -euo pipefail

bash scripts/boot/tune-runner.sh || true
metal_bin_dir="$RUNNER_TEMP/aiah-metal-bin"
metal_kvm_dir="$RUNNER_TEMP/metal-kvm"
tok_sha=$(awk '{print $4}' scripts/boot/metal/guest.pin)
bin_key="aiah-metal-tok-v1-${tok_sha}"
kvm_key="aiah-kvm-v1-$(cat scripts/boot/metal/aiah-kvm.c scripts/boot/metal/elf32-loader.h scripts/boot/metal/build/mtp-pack.c scripts/boot/metal/kernel/q6k_tile4.h scripts/boot/metal/kernel/q4_0_repack.h | sha256sum | awk '{print $1}')"
bin_hit_file="$RUNNER_TEMP/metal-bin.hit"
kvm_hit_file="$RUNNER_TEMP/metal-kvm.hit"
kvm_restore_hit_file="$RUNNER_TEMP/metal-kvm-restore.hit"
kvm_restore_ready="$RUNNER_TEMP/metal-kvm-restore.ready"
guest_cache_ready="$RUNNER_TEMP/metal-bin.ready"
rm -f "$bin_hit_file" "$kvm_hit_file" "$kvm_restore_hit_file" "$kvm_restore_ready" "$guest_cache_ready"
weights=$(bash scripts/boot/weights-dir.sh "$RUNNER_TEMP" 2048 metal)
echo "WEIGHTS_DIR=$weights" >> "$GITHUB_ENV"
guest="$weights/metal"
(
  node scripts/boot/metal/restore-caches.mts \
    --job --key "$bin_key" --path "$metal_bin_dir" --ensure-dir --hit-file "$bin_hit_file" --ready-file "$guest_cache_ready" \
    --job --key "$kvm_key" --path "$metal_kvm_dir" --ensure-dir --hit-file "$kvm_restore_hit_file" --ready-file "$kvm_restore_ready" || true
) &
caches_restore_pid=$!
(
  while [[ ! -f $kvm_restore_ready ]] && kill -0 "$caches_restore_pid" 2>/dev/null; do
    sleep 0.01
  done
  kvm_hit=$(cat "$kvm_restore_hit_file" 2>/dev/null || echo false)
  mkdir -p "$metal_kvm_dir"
  if [[ "${kvm_hit:-false}" == "true" && -x "$metal_kvm_dir/aiah-kvm" && -x "$metal_kvm_dir/aiah-mtp-pack" ]]; then
    echo true > "$kvm_hit_file"
    bash scripts/boot/metal/setup-kvm.sh --udev-only
  else
    echo false > "$kvm_hit_file"
    nice -n 19 bash scripts/boot/metal/setup-kvm.sh "$metal_kvm_dir/aiah-kvm"
  fi
  nice -n 19 gcc -O1 -fsanitize=address,undefined -Wall -Wextra scripts/boot/metal/fuzz-kvm-elf.c -o "$RUNNER_TEMP/fuzz-kvm-elf"
  nice -n 19 "$RUNNER_TEMP/fuzz-kvm-elf"
) &
kvm_pid=$!
if [[ "${AIAH_METAL_QUANT_PROFILE:-q6_k}" == "q6_k" ]]; then
  AIAH_METAL_GUEST_CACHE_DIR="$metal_bin_dir" AIAH_METAL_GUEST_CACHE_READY_FILE="$guest_cache_ready" AIAH_METAL_CACHE_TOKENIZER_ONLY=true node scripts/boot/metal/guest.mts fetch "$guest"
else
  AIAH_METAL_GUEST_CACHE_DIR="$metal_bin_dir" AIAH_METAL_GUEST_CACHE_READY_FILE="$guest_cache_ready" AIAH_METAL_CACHE_TOKENIZER_ONLY=true node scripts/boot/metal/guest.mts fetch-quant "$guest" --quant "${AIAH_METAL_QUANT_PROFILE}"
fi
wait "$caches_restore_pid" || true
wait "$kvm_pid"
sudo runuser -u "$USER" -g kvm -- env AIAH_REQUIRE_KVM=true AIAH_METAL_KVM_BIN="$metal_kvm_dir/aiah-kvm" AIAH_METAL_MODEL_FAMILY="${AIAH_METAL_MODEL_FAMILY:-}" AIAH_METAL_QUANT_PROFILE="${AIAH_METAL_QUANT_PROFILE:-q6_k}" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-q6k}" AIAH_METAL_REPACK_TILE4="${AIAH_METAL_REPACK_TILE4:-0}" "$(command -v node)" \
  scripts/boot/metal/guest.mts run "$guest" 248045,846,198,3710,369,220,17,478,220,17,30,248046,198,248045,74455,198,248068,271,248069,271 3 | tee "$RUNNER_TEMP/metal.log"
if [[ "${AIAH_METAL_QUANT_PROFILE:-q6_k}" == "q6_k" ]]; then
  diff -u <(printf '%s\n' 'token 760' 'token 4087' 'token 369') <(grep '^token ' "$RUNNER_TEMP/metal.log")
fi
save_pids=()
if [[ "$(cat "$bin_hit_file" 2>/dev/null || echo false)" != "true" ]]; then
  (node .vowen/scripts/cache/save.mts --key "$bin_key" --path "$metal_bin_dir" || true) &
  save_pids+=($!)
fi
if [[ "$(cat "$kvm_hit_file" 2>/dev/null || echo false)" != "true" && -x "$metal_kvm_dir/aiah-kvm" ]]; then
  (node .vowen/scripts/cache/save.mts --key "$kvm_key" --path "$metal_kvm_dir" || true) &
  save_pids+=($!)
fi
for spid in "${save_pids[@]+"${save_pids[@]}"}"; do
  wait "$spid" || true
done
