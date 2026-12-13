#!/usr/bin/env bash
# Select a fresh directory for a single hosted boot. Leave room for the server or VM.
set -euo pipefail
size=$(sed -n '5p' scripts/smolmaxxing/model.pin)
draft_size=0
if [[ ${3:-direct} == metal && ${AIAH_METAL_DISABLE_DRAFT:-false} != true ]]; then
  if [[ -f scripts/smolmaxxing/mtp.pin ]]; then
    # Reserve 384 MiB when staging BF16 MTP shards (~230 MiB) + packed mtp.bin (~94 MiB),
    # or 128 MiB when pulling pre-packed mtp.bin directly from GHCR Layer 2.
    guest_pin_fields=0
    if [[ -f scripts/boot/metal/guest.pin ]]; then
      guest_pin_fields=$(awk '{print NF; exit}' scripts/boot/metal/guest.pin)
    fi
    if [[ ${AIAH_METAL_STAGE_MTP_SHARDS:-false} == true || ${AIAH_METAL_BUILD_RELEASE:-false} == true || $guest_pin_fields -lt 6 ]]; then
      draft_size=$((384 * 1048576))
    else
      draft_size=$((128 * 1048576))
    fi
  elif [[ -f scripts/smolmaxxing/draft.pin ]]; then
    draft_size=$(sed -n '5p' scripts/smolmaxxing/draft.pin)
  fi
fi
total_size=$((size + draft_size))
base=$1
reserve_mib=$2
if (( $(df -B1 --output=avail /dev/shm | tail -1) >= total_size &&
      $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) * 1024 >= total_size + reserve_mib * 1048576 )); then
  base=/dev/shm
fi
dir=$(mktemp -d "$base/aiah-weights.XXXXXXXX")
if [[ ${3:-direct} == metal && $base == /dev/shm ]]; then
  # Keep the huge-page policy local to this job's weights. Leave headroom
  # for the model tail, companion draft model, guest ELF and metadata on the same filesystem.
  options="huge=always,size=$((total_size + 64 * 1048576)),mode=0700,uid=$(id -u),gid=$(id -g),nodev,nosuid,noexec"
  if ! sudo -n mount -t tmpfs -o "$options" tmpfs "$dir"; then
    echo 'Using ordinary shared memory for model weights.' >&2
  fi
fi
printf '%s\n' "$dir"
