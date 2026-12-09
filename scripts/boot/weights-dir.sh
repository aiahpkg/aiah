#!/usr/bin/env bash
# Select a fresh directory for a single hosted boot. Leave room for the server or VM.
set -euo pipefail
{ read -r _; read -r _; read -r _; read -r _; read -r size; } < scripts/smolmaxxing/model.pin
if [[ -n ${AIAH_WEIGHTS_MODEL_BYTES:-} ]]; then
  size=$AIAH_WEIGHTS_MODEL_BYTES
fi
draft_size=0
mode=${3:-direct}
if [[ $mode == metal && ${AIAH_METAL_DISABLE_DRAFT:-false} != true ]]; then
  if [[ -f scripts/smolmaxxing/mtp.pin ]]; then
    # Reserve 384 MiB when staging BF16 MTP shards (~230 MiB) + packed mtp.bin (~94 MiB),
    # or 128 MiB when pulling pre-packed mtp.bin directly from GHCR Layer 2.
    guest_pin_fields=0
    if [[ -f scripts/boot/metal/guest.pin ]]; then
      read -ra _guest_pin_cols < scripts/boot/metal/guest.pin || true
      guest_pin_fields=${#_guest_pin_cols[@]}
    fi
    if [[ ${AIAH_METAL_STAGE_MTP_SHARDS:-false} == true || ${AIAH_METAL_BUILD_RELEASE:-false} == true || $guest_pin_fields -lt 6 ]]; then
      draft_size=$((384 * 1048576))
    else
      draft_size=$((128 * 1048576))
    fi
  elif [[ -f scripts/smolmaxxing/draft.pin ]]; then
    { read -r _; read -r _; read -r _; read -r _; read -r draft_size; } < scripts/smolmaxxing/draft.pin
  fi
fi
total_size=$((size + draft_size))
orig_base=$1
base=$orig_base
reserve_mib=$2
existing_dir=${4:-}
has_private_tmpfs=false
shm_avail_kb=0
if [[ -n $existing_dir ]]; then
  dir=$existing_dir
  if [[ $mode == metal && $dir == /dev/shm/* ]]; then
    has_private_tmpfs=true
  fi
else
  if [[ -d /dev/shm && -w /dev/shm ]]; then
    mem_avail_kb=0
    if [[ -r /proc/meminfo ]]; then
      while read -r _k _v _; do
        if [[ $_k == MemAvailable: ]]; then
          mem_avail_kb=$_v
          break
        fi
      done < /proc/meminfo
    fi
    if [[ $mode == metal ]] && sudo -n true 2>/dev/null; then
      # A private tmpfs mount draws directly from MemAvailable and consumes
      # 0 bytes of /dev/shm's default 50% quota (critical for >8 GiB MoE models).
      has_private_tmpfs=true
      if (( mem_avail_kb * 1024 >= total_size + reserve_mib * 1048576 )); then
        base=/dev/shm
      fi
    else
      { read -r _; read -r _ _ _ shm_avail_kb _; } < <(df -Pk /dev/shm 2>/dev/null) || shm_avail_kb=0
      if (( shm_avail_kb * 1024 >= total_size &&
            mem_avail_kb * 1024 >= total_size + reserve_mib * 1048576 )); then
        base=/dev/shm
      fi
    fi
  fi
  dir=$(mktemp -d "$base/aiah-weights.XXXXXXXX")
fi
if [[ $mode == metal && $dir == /dev/shm/* ]]; then
  # Keep the huge-page policy local to this job's weights. Leave headroom
  # for the model tail, companion draft model, guest ELF and metadata on the same filesystem.
  gid=${GROUPS[0]:-$(id -g)}
  options="huge=always,size=$((total_size + 64 * 1048576)),mode=0700,uid=$UID,gid=$gid,nodev,nosuid,noexec"
  if ! sudo -n mount -t tmpfs -o "$options" tmpfs "$dir"; then
    if [[ $has_private_tmpfs == true ]]; then
      { read -r _; read -r _ _ _ shm_avail_kb _; } < <(df -Pk /dev/shm 2>/dev/null) || shm_avail_kb=0
      if (( shm_avail_kb * 1024 < total_size )); then
        disk_dir=$(mktemp -d "$orig_base/aiah-weights.XXXXXXXX")
        if [[ -n $existing_dir ]]; then
          rmdir "$dir" 2>/dev/null && ln -s "$disk_dir" "$dir" || true
        else
          rmdir "$dir" 2>/dev/null || true
        fi
        dir=$disk_dir
        echo 'Private tmpfs mount failed and /dev/shm is too small; falling back to disk.' >&2
      else
        echo 'Using ordinary shared memory for model weights.' >&2
      fi
    else
      echo 'Using ordinary shared memory for model weights.' >&2
    fi
  fi
fi
printf '%s\n' "$dir"
