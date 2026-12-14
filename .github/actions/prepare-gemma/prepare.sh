#!/usr/bin/env bash
set -euo pipefail
pin="$AIAH_ROOT/scripts/smolmaxxing/model.pin"
_pin_quant=$(printf '%s' "${AIAH_METAL_QUANT_PROFILE:-q6_k}" | tr '[:upper:]-' '[:lower:]_')
_quant_has_pin=true
if [[ $_pin_quant == q5_k_m || $_pin_quant == q4_k_m ]]; then
  if [[ -f "$AIAH_ROOT/scripts/smolmaxxing/model.${_pin_quant}.pin" ]]; then
    pin="$AIAH_ROOT/scripts/smolmaxxing/model.${_pin_quant}.pin"
  else
    _quant_has_pin=false
  fi
fi
if [[ -n ${GITHUB_PATH:-} && -n ${AIAH_NODE:-} ]]; then
  if [[ $AIAH_NODE == */* ]]; then
    printf '%s\n' "${AIAH_NODE%/*}" >> "$GITHUB_PATH"
  else
    printf '.\n' >> "$GITHUB_PATH"
  fi
fi
{ read -r repo; read -r revision; read -r filename; read -r digest; read -r model_size; } < "$pin"
cached="${AIAH_MODEL_CACHE_DIR:-$HOME/.cache/aiah/models}/$digest.gguf"
key="aiah-gguf-v1-$digest"
cache() {
  "$AIAH_NODE" "$AIAH_ROOT/.vowen/scripts/cache/$1.mts" --key "$key" --path "$cached"
}
if [[ ${1:-} == save ]]; then
  if [[ -n ${STATE_metal_pidfile:-} || -n ${STATE_metal_pid:-} ]]; then
    stop_pid=''
    if [[ -n ${STATE_metal_pidfile:-} && -f ${STATE_metal_pidfile:-} ]]; then
      read -r stop_pid < "$STATE_metal_pidfile" 2>/dev/null || true
    fi
    if [[ -n $stop_pid ]]; then
      kill "$stop_pid" >/dev/null 2>&1 || true
      # Wait briefly for serve.mts's SIGTERM handler to finish any in-flight async prefix-cache flush.
      for ((w=0; w<100; w++)); do
        if ! kill -0 "$stop_pid" 2>/dev/null; then break; fi
        sleep 0.05
      done
    elif [[ -n ${STATE_metal_pid:-} ]]; then
      kill -- -"$STATE_metal_pid" >/dev/null 2>&1 || kill "$STATE_metal_pid" >/dev/null 2>&1 || true
      for ((w=0; w<100; w++)); do
        if ! kill -0 "$STATE_metal_pid" 2>/dev/null; then break; fi
        sleep 0.05
      done
    fi
    if [[ -n ${STATE_metal_pidfile:-} ]]; then rm -f -- "$STATE_metal_pidfile"; fi
    # Include timings and token counts for diagnosing client deadlines.
    grep -E '^metal-generation |^Error: (Aiah metal|Gemma) guest failed: (SIG[A-Z]+|[0-9]+)$|^aiah-kvm:|^KVM_|^(open|mmap|fstat|read|ioctl) ' "$RUNNER_TEMP/aiah-metal.log" | tail -20 || true
  fi
  if [[ -n ${STATE_metal_fetch_pid:-} ]] && kill -0 "$STATE_metal_fetch_pid" 2>/dev/null; then
    for ((w=0; w<600; w++)); do
      if ! kill -0 "$STATE_metal_fetch_pid" 2>/dev/null; then break; fi
      sleep 0.05
    done
    if kill -0 "$STATE_metal_fetch_pid" 2>/dev/null; then
      kill -- -"$STATE_metal_fetch_pid" >/dev/null 2>&1 || kill "$STATE_metal_fetch_pid" >/dev/null 2>&1 || true
    fi
  fi
  if [[ -n ${STATE_metal_fetch_log:-} ]]; then
    cat "$STATE_metal_fetch_log" 2>/dev/null || true
    rm -f -- "$STATE_metal_fetch_log"
  fi
  if [[ -n ${STATE_metal_stream_progress_file:-} ]]; then
    rm -f -- "$STATE_metal_stream_progress_file"
  fi
  if [[ -n ${STATE_metal_prefix_restore_pid:-} ]] && kill -0 "$STATE_metal_prefix_restore_pid" 2>/dev/null; then
    for ((w=0; w<100; w++)); do
      if ! kill -0 "$STATE_metal_prefix_restore_pid" 2>/dev/null; then break; fi
      sleep 0.05
    done
    if kill -0 "$STATE_metal_prefix_restore_pid" 2>/dev/null; then
      kill "$STATE_metal_prefix_restore_pid" >/dev/null 2>&1 || true
    fi
  fi
  if [[ -n ${STATE_metal_prefix_restore_log:-} ]]; then
    cat "$STATE_metal_prefix_restore_log" 2>/dev/null || true
    rm -f -- "$STATE_metal_prefix_restore_log"
  fi
  if [[ -n ${STATE_metal_prefix_slots_restore_pid:-} ]] && kill -0 "$STATE_metal_prefix_slots_restore_pid" 2>/dev/null; then
    for ((w=0; w<100; w++)); do
      if ! kill -0 "$STATE_metal_prefix_slots_restore_pid" 2>/dev/null; then break; fi
      sleep 0.05
    done
    if kill -0 "$STATE_metal_prefix_slots_restore_pid" 2>/dev/null; then
      kill "$STATE_metal_prefix_slots_restore_pid" >/dev/null 2>&1 || true
    fi
  fi
  if [[ -n ${STATE_metal_prefix_slots_restore_log:-} ]]; then
    cat "$STATE_metal_prefix_slots_restore_log" 2>/dev/null || true
    rm -f -- "$STATE_metal_prefix_slots_restore_log"
  fi
  shm_tmp=''
  trap 'if [[ -n ${shm_tmp:-} ]]; then rm -rf -- "$shm_tmp" 2>/dev/null || true; fi' EXIT
  save_pids=()
  if [[ -n ${STATE_metal_bin_save_dir:-} && -n ${STATE_metal_bin_key:-} && -d ${STATE_metal_bin_save_dir:-} ]]; then
    ("$AIAH_NODE" "$AIAH_ROOT/.vowen/scripts/cache/save.mts" --key "$STATE_metal_bin_key" --path "$STATE_metal_bin_save_dir" || true) &
    save_pids+=($!)
  fi
  if [[ -n ${STATE_metal_kvm_save_dir:-} && -n ${STATE_metal_kvm_key:-} && -d ${STATE_metal_kvm_save_dir:-} ]]; then
    ("$AIAH_NODE" "$AIAH_ROOT/.vowen/scripts/cache/save.mts" --key "$STATE_metal_kvm_key" --path "$STATE_metal_kvm_save_dir" || true) &
    save_pids+=($!)
  fi
  if [[ -n ${STATE_metal_snapshot_save_dir:-} && -n ${STATE_metal_snapshot_key:-} && -s "$STATE_metal_snapshot_save_dir/warm.snap" ]]; then
    ("$AIAH_NODE" "$AIAH_ROOT/.vowen/scripts/cache/save.mts" --key "$STATE_metal_snapshot_key" --path "$STATE_metal_snapshot_save_dir" || true) &
    save_pids+=($!)
  fi
  prefix_save_runner_temp="$RUNNER_TEMP"
  if [[ -d /dev/shm && -w /dev/shm ]]; then
    mem_avail_kb=0
    if [[ -r /proc/meminfo ]]; then
      while read -r _mk _mv _; do
        if [[ $_mk == MemAvailable: ]]; then
          mem_avail_kb=$_mv
          break
        fi
      done < /proc/meminfo
    fi
    shm_avail_kb=''
    { read -r _; read -r _ _ _ shm_avail_kb _; } < <(df -Pk /dev/shm 2>/dev/null) || true
    if [[ -n ${shm_avail_kb:-} ]] && (( shm_avail_kb >= 1048576 && mem_avail_kb * 1024 >= model_size + 3221225472 )); then
      shm_tmp="/dev/shm/aiah-prefix-tmp"
      mkdir -p "$shm_tmp"
      prefix_save_runner_temp="$shm_tmp"
    fi
  fi
  if [[ -n ${STATE_metal_prefix_cache:-} && -n ${STATE_metal_prefix_key:-} && -d ${STATE_metal_prefix_cache:-} ]]; then
    read -r post_sig _ < <(find "$STATE_metal_prefix_cache" -type f -printf '%P %s %T@\n' 2>/dev/null | sort | sha256sum) || post_sig=''
    pre_sig=${STATE_metal_prefix_sig:-}
    if [[ -z $pre_sig && -n ${STATE_metal_prefix_sig_file:-} && -s ${STATE_metal_prefix_sig_file:-} ]]; then
      read -r pre_sig < "$STATE_metal_prefix_sig_file" 2>/dev/null || true
    fi
    if [[ -n $post_sig && $post_sig != "$pre_sig" ]]; then
      (RUNNER_TEMP="$prefix_save_runner_temp" "$AIAH_NODE" "$AIAH_ROOT/.vowen/scripts/cache/save.mts" --key "$STATE_metal_prefix_key" --path "$STATE_metal_prefix_cache" || true) &
      save_pids+=($!)
    fi
  fi
  if [[ -n ${STATE_metal_prefix_slots_cache:-} && -n ${STATE_metal_prefix_slots_key:-} && -f "$STATE_metal_prefix_slots_cache/prefix-cache-slots.json" ]]; then
    read -r post_slots_sig _ < <(find "$STATE_metal_prefix_slots_cache" -type f -printf '%P %s %T@\n' 2>/dev/null | sort | sha256sum) || post_slots_sig=''
    pre_slots_sig=${STATE_metal_prefix_slots_sig:-}
    if [[ -z $pre_slots_sig && -n ${STATE_metal_prefix_slots_sig_file:-} && -s ${STATE_metal_prefix_slots_sig_file:-} ]]; then
      read -r pre_slots_sig < "$STATE_metal_prefix_slots_sig_file" 2>/dev/null || true
    fi
    if [[ -n $post_slots_sig && $post_slots_sig != "$pre_slots_sig" ]]; then
      (RUNNER_TEMP="$prefix_save_runner_temp" "$AIAH_NODE" "$AIAH_ROOT/.vowen/scripts/cache/save.mts" --key "$STATE_metal_prefix_slots_key" --path "$STATE_metal_prefix_slots_cache" || true) &
      save_pids+=($!)
    fi
  fi
  if [[ ${STATE_save:-} == true ]]; then
    (cache save || true) &
    save_pids+=($!)
  fi
  for spid in "${save_pids[@]+"${save_pids[@]}"}"; do
    wait "$spid" || true
  done
  if [[ -n $shm_tmp && -d $shm_tmp ]]; then rm -rf -- "$shm_tmp"; fi
  if [[ -n ${STATE_metal_prefix_shm_tmp:-} && -d ${STATE_metal_prefix_shm_tmp:-} ]]; then rm -rf -- "$STATE_metal_prefix_shm_tmp"; fi
  if [[ -n ${STATE_metal_prefix_slots_shm_tmp:-} && -d ${STATE_metal_prefix_slots_shm_tmp:-} ]]; then rm -rf -- "$STATE_metal_prefix_slots_shm_tmp"; fi
  if [[ -n ${STATE_metal_prefix_sig_file:-} ]]; then rm -f -- "$STATE_metal_prefix_sig_file"; fi
  if [[ -n ${STATE_metal_prefix_slots_sig_file:-} ]]; then rm -f -- "$STATE_metal_prefix_slots_sig_file"; fi
  if [[ -n ${STATE_metal_bin_save_dir:-} && -d ${STATE_metal_bin_save_dir:-} ]]; then rm -rf -- "$STATE_metal_bin_save_dir"; fi
  if [[ -n ${STATE_metal_kvm_save_dir:-} && -d ${STATE_metal_kvm_save_dir:-} ]]; then rm -rf -- "$STATE_metal_kvm_save_dir"; fi
  if [[ -n ${STATE_metal_snapshot_save_dir:-} && -d ${STATE_metal_snapshot_save_dir:-} ]]; then rm -rf -- "$STATE_metal_snapshot_save_dir"; fi
  if [[ -n ${STATE_metal_snapshot_dir:-} && -d ${STATE_metal_snapshot_dir:-} ]]; then rm -rf -- "$STATE_metal_snapshot_dir"; fi
  if [[ -n ${STATE_metal_prefix_cache:-} && -d ${STATE_metal_prefix_cache:-} ]]; then rm -rf -- "$STATE_metal_prefix_cache"; fi
  if [[ -n ${STATE_metal_prefix_slots_cache:-} && -d ${STATE_metal_prefix_slots_cache:-} ]]; then rm -rf -- "$STATE_metal_prefix_slots_cache"; fi
  if [[ -n ${STATE_metal_prefix_ready_file:-} ]]; then rm -f -- "$STATE_metal_prefix_ready_file"; fi
  if [[ -n ${STATE_metal_prefix_slots_ready_file:-} ]]; then rm -f -- "$STATE_metal_prefix_slots_ready_file"; fi
  if [[ -n ${STATE_job_model:-} ]]; then rm -f -- "$STATE_job_model"; fi
  if [[ -n ${STATE_metal_weights:-} ]]; then
    if [[ -L $STATE_metal_weights ]]; then
      weights_target=$(readlink -f "$STATE_metal_weights" 2>/dev/null || true)
      rm -f -- "$STATE_metal_weights"
      if [[ -n $weights_target && -d $weights_target ]]; then rm -rf -- "$weights_target"; fi
    elif [[ -d $STATE_metal_weights ]]; then
      if mountpoint -q "$STATE_metal_weights"; then sudo umount -l "$STATE_metal_weights" || true; fi
      rm -rf -- "$STATE_metal_weights"
    fi
  fi
  if [[ -n ${STATE_metal_bin:-} ]]; then rm -f -- "$STATE_metal_bin"; fi
  if [[ -n ${STATE_metal_kvm:-} ]]; then rm -f -- "$STATE_metal_kvm"; fi
  if [[ -n ${STATE_metal_docker_config:-} ]]; then rm -rf -- "$STATE_metal_docker_config"; fi
  if [[ -n ${STATE_container:-} ]]; then docker rm -f "$STATE_container" >/dev/null; fi
  if [[ -n ${STATE_job_model:-} && -z ${STATE_metal_weights:-} ]]; then
    rmdir -- "$(dirname "$STATE_job_model")"
  fi
  exit 0
fi

runtime=${INPUT_RUNTIME:-llama-server}
if [[ $runtime != llama-server && $runtime != metal ]]; then
  echo 'runtime must be llama-server or metal.' >&2
  exit 1
fi
if [[ -z ${AIAH_METAL_BATCH_CONCURRENCY:-} && -n ${INPUT_BATCH_CONCURRENCY:-} ]]; then
  if [[ ! ${INPUT_BATCH_CONCURRENCY} =~ ^[1-4]$ ]]; then
    echo "batch-concurrency must be an integer between 1 and 4, got '${INPUT_BATCH_CONCURRENCY}'." >&2
    exit 1
  fi
  export AIAH_METAL_BATCH_CONCURRENCY="$INPUT_BATCH_CONCURRENCY"
fi
if [[ -z ${AIAH_METAL_MODEL_FAMILY:-} && -n ${INPUT_MODEL_FAMILY:-} ]]; then
  _norm_family=$(printf '%s' "${INPUT_MODEL_FAMILY}" | tr '[:upper:]' '[:lower:]')
  if [[ $_norm_family != qwen35 && $_norm_family != gemma4 && $_norm_family != moe ]]; then
    echo "model-family must be qwen35, gemma4, or moe, got '${INPUT_MODEL_FAMILY}'." >&2
    exit 1
  fi
  export AIAH_METAL_MODEL_FAMILY="$_norm_family"
fi
snapshot_cow_enabled=${INPUT_SNAPSHOT_COW:-false}
if [[ $snapshot_cow_enabled != true && $snapshot_cow_enabled != false ]]; then
  echo "snapshot-cow must be true or false, got '${snapshot_cow_enabled}'." >&2
  exit 1
fi
if [[ $runtime != metal ]]; then
  if [[ -z ${INPUT_IMAGE:-} ]]; then
    while read -r pin_key pin_val _; do
      if [[ $pin_key == runtime ]]; then
        INPUT_IMAGE=$pin_val
        break
      fi
    done < "$AIAH_ROOT/scripts/smolmaxxing/images.pin"
  fi
  [[ ${INPUT_IMAGE:-} =~ ^ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$ ]]
fi
if [[ ${INPUT_CACHE:-false} == true ]]; then
  hosted_tier=''
  if [[ ${RUNNER_ENVIRONMENT:-} == github-hosted ]]; then
    hosted_tier='github-hosted (10 GB default Actions cache quota)'
  elif [[ -n ${DEPOT_RUNNER:-} || -n ${DEPOT_PROJECT_ID:-} || ${RUNNER_NAME:-} == depot-* || ${ACTIONS_CACHE_URL:-} == *depot.dev* || ${ACTIONS_RESULTS_URL:-} == *depot.dev* ]]; then
    hosted_tier='depot.dev (bounded hosted cache tier)'
  fi
  if [[ -n $hosted_tier && ${AIAH_ALLOW_HOSTED_GGUF_CACHE:-false} != true ]]; then
    echo "Refusing cache: true (aiah-gguf-v1, ~2.84 GB) on ${hosted_tier}: caching the full GGUF risks exhausting hosted cache quotas and is slower than direct ranged downloads. Use cache: false (default) or a self-hosted runner with AIAH_MODEL_CACHE_DIR (override with AIAH_ALLOW_HOSTED_GGUF_CACHE=true)." >&2
    exit 1
  fi
  if [[ -z ${ACTIONS_RUNTIME_TOKEN:-} || -z ${ACTIONS_RESULTS_URL:-} ]]; then
    echo 'Refusing cache: true (aiah-gguf-v1): GitHub Actions cache runtime credentials are unavailable on this runner or event.' >&2
    exit 1
  fi
  cache_parent=$(dirname "$cached")
  mkdir -p "$cache_parent"
  avail_kb=$(df -Pk "$cache_parent" | awk 'NR == 2 { print $4 }')
  if [[ -n ${avail_kb:-} ]] && (( avail_kb < 6291456 )); then
    echo "Refusing cache: true (aiah-gguf-v1): fewer than 6 GiB free on $cache_parent." >&2
    exit 1
  fi
fi
registry_auth_error='unauthorized|authentication required|denied|401 Unauthorized|403 Forbidden'
pull_image() (
  # A digest uniquely identifies the image, including its runtime layers.
  if docker image inspect --format '{{range .RepoDigests}}{{println .}}{{end}}' "$INPUT_IMAGE" 2>/dev/null | grep -Fx "$INPUT_IMAGE" >/dev/null; then
    exit 0
  fi
  if [[ -z ${INPUT_TOKEN:-} ]]; then
    timeout 180 docker pull "$INPUT_IMAGE"
    exit
  fi
  # Public images pull anonymously. Once the package is public, consumers can
  # remove the token input and packages: read permission from their workflows.
  config=$(mktemp -d)
  trap 'rm -rf -- "$config"' EXIT
  export DOCKER_CONFIG="$config"
  if timeout 180 docker pull "$INPUT_IMAGE" 2>"$config/pull.err"; then
    exit 0
  else
    status=$?
  fi
  if ! grep -Eiq "$registry_auth_error" "$config/pull.err"; then
    cat "$config/pull.err" >&2
    exit "$status"
  fi
  if ! printf '%s\n' "$INPUT_TOKEN" | docker login ghcr.io -u "$GITHUB_ACTOR" --password-stdin; then
    echo 'Registry authentication required. Docker login failed.' >&2
    exit 1
  fi
  timeout 180 docker pull "$INPUT_IMAGE"
)
if [[ ${INPUT_SERVE:-false} == true ]]; then
  # Keep-alive ranged downloads share a 16-worker pool across primary and draft models.
  export AIAH_DOWNLOAD_WORKERS=${AIAH_DOWNLOAD_WORKERS:-16}
  if [[ -z ${INPUT_CONTEXT:-} ]]; then
    context=4096
  else
    context=$("$AIAH_NODE" "$AIAH_ROOT/scripts/smolmaxxing/context.mts" "$INPUT_CONTEXT")
  fi
fi
tmp=''
shm_tmp=''
slots_shm_tmp=''
prefix_sig_file=''
prefix_slots_sig_file=''
prefix_restore_pid=''
prefix_slots_restore_pid=''
prefix_restore_log=''
prefix_slots_restore_log=''
streaming_fetch_pid=''
fetch_log=''
guest_ready_file=''
stream_progress_file=''
cleanup_prepare() {
  if [[ -n $tmp ]]; then rm -f -- "$tmp"; fi
  if [[ -n $streaming_fetch_pid ]] && kill -0 "$streaming_fetch_pid" 2>/dev/null; then
    kill -- -"$streaming_fetch_pid" >/dev/null 2>&1 || kill "$streaming_fetch_pid" >/dev/null 2>&1 || true
  fi
  if [[ -n $guest_ready_file ]]; then rm -f -- "$guest_ready_file"; fi
  if [[ -n $fetch_log ]]; then rm -f -- "$fetch_log"; fi
  if [[ -n $stream_progress_file ]]; then rm -f -- "$stream_progress_file"; fi
  if [[ -n $prefix_restore_pid ]] && kill -0 "$prefix_restore_pid" 2>/dev/null; then
    kill "$prefix_restore_pid" >/dev/null 2>&1 || true
  fi
  if [[ -n $prefix_slots_restore_pid ]] && kill -0 "$prefix_slots_restore_pid" 2>/dev/null; then
    kill "$prefix_slots_restore_pid" >/dev/null 2>&1 || true
  fi
  if [[ -n $shm_tmp ]]; then rm -rf -- "$shm_tmp" 2>/dev/null || true; fi
  if [[ -n $slots_shm_tmp ]]; then rm -rf -- "$slots_shm_tmp" 2>/dev/null || true; fi
  if [[ -n $prefix_sig_file ]]; then rm -f -- "$prefix_sig_file"; fi
  if [[ -n $prefix_slots_sig_file ]]; then rm -f -- "$prefix_slots_sig_file"; fi
  if [[ -n $prefix_restore_log ]]; then rm -f -- "$prefix_restore_log"; fi
  if [[ -n $prefix_slots_restore_log ]]; then rm -f -- "$prefix_slots_restore_log"; fi
}
trap cleanup_prepare EXIT
prepare_start_ms=$(date +%s%3N)
prepare_index_to_sh_ms=''
if [[ ${AIAH_PREPARE_INDEX_START_MS:-} =~ ^[0-9]+$ && $prepare_start_ms =~ ^[0-9]+$ ]]; then
  prepare_index_to_sh_ms=$(( prepare_start_ms - AIAH_PREPARE_INDEX_START_MS ))
fi
pull_pid=''
if [[ $runtime != metal ]]; then
  pull_image &
  pull_pid=$!
fi
valid() { [[ -f $cached ]] && echo "$digest  $cached" | sha256sum --check --status; }
metal_dir=''
metal_kvm=''
metal_kvm_dir=''
metal_mtp_pack=''
metal_bin_dir=''
metal_prefix_cache=''
metal_prefix_slots_cache=''
ext4_caches_restore_pid=''
kvm_build_pid=''
udev_pid=''
rt_restore_pid=''
fetch_pid=''
kvm_key=''
bin_key=''
bin_hit_file=''
kvm_hit_file=''
kvm_restore_hit_file=''
kvm_restore_ready=''
rt_hit_file=''
rt_restore_ready=''
guest_cache_ready=''
tok_ready_file=''
kvm_ready_file=''
udev_ready=''
weights_ready=''
weights_mount_pid=''
range0_ready=''
stage_ready_file=''
prefix_ready_file=''
prefix_slots_ready_file=''
prefix_slots_restore_key=''
prefix_slots_key=''
prefix_shm_tmp_ok=false
metal_pidfile=''
early_serve_flag=''
fetch_done_file=''
early_watch_pid=''
if [[ ${INPUT_SERVE:-false} == true && $runtime == metal ]]; then
  if [[ -f $AIAH_ROOT/scripts/boot/tune-runner.sh ]]; then
    bash "$AIAH_ROOT/scripts/boot/tune-runner.sh" || true
  fi
  metal_bin_dir="$RUNNER_TEMP/aiah-metal-bin"
  metal_kvm_dir="$RUNNER_TEMP/aiah-kvm-bin"
  metal_kvm="$metal_kvm_dir/aiah-kvm"
  metal_mtp_pack="$metal_kvm_dir/aiah-mtp-pack"
  export AIAH_METAL_MTP_PACK_BIN="$metal_mtp_pack"
  prefix_ready_file="$RUNNER_TEMP/aiah-metal-prefix.ready"
  prefix_slots_ready_file="$RUNNER_TEMP/aiah-metal-prefix-slots.ready"
  prefix_sig_file="$RUNNER_TEMP/aiah-prefix-sig"
  prefix_slots_sig_file="$RUNNER_TEMP/aiah-prefix-slots-sig"
  prefix_restore_log="$RUNNER_TEMP/aiah-metal-prefix-restore.log"
  prefix_slots_restore_log="$RUNNER_TEMP/aiah-metal-prefix-slots-restore.log"
  bin_hit_file="$RUNNER_TEMP/aiah-metal-bin.hit"
  kvm_hit_file="$RUNNER_TEMP/aiah-kvm.hit"
  kvm_restore_hit_file="$RUNNER_TEMP/aiah-kvm-restore.hit"
  kvm_restore_ready="$RUNNER_TEMP/aiah-kvm-restore.ready"
  guest_cache_ready="$RUNNER_TEMP/aiah-metal-bin.ready"
  tok_ready_file="$RUNNER_TEMP/aiah-metal-tok.ready"
  kvm_ready_file="$RUNNER_TEMP/aiah-kvm.ready"
  udev_ready="$RUNNER_TEMP/aiah-udev.ready"
  weights_ready="$RUNNER_TEMP/aiah-weights.ready"
  range0_ready="$RUNNER_TEMP/aiah-range0.ready"
  stage_ready_file="$RUNNER_TEMP/aiah-stage.ready"
  metal_pidfile="$RUNNER_TEMP/aiah-metal.pid"
  early_serve_flag="$RUNNER_TEMP/aiah-early-serve.pid"
  fetch_done_file="$RUNNER_TEMP/aiah-fetch.done"
  rm -f "$prefix_ready_file" "$prefix_slots_ready_file" "$prefix_sig_file" "$prefix_slots_sig_file" "$prefix_restore_log" "$prefix_slots_restore_log" "$bin_hit_file" "$kvm_hit_file" "$kvm_restore_hit_file" "$kvm_restore_ready" "$guest_cache_ready" "$tok_ready_file" "$kvm_ready_file" "$udev_ready" "$weights_ready" "$range0_ready" "$stage_ready_file" "$metal_pidfile" "$early_serve_flag" "$fetch_done_file"
  # Read /dev/shm and MemAvailable once (reused for weights mount and prefix cache RAM gating).
  shm_avail_kb=''
  if [[ -d /dev/shm && -w /dev/shm ]]; then
    { read -r _; read -r _ _ _ shm_avail_kb _; } < <(df -Pk /dev/shm 2>/dev/null) || true
  fi
  mem_avail_kb=0
  if [[ -r /proc/meminfo ]]; then
    while read -r _mk _mv _; do
      if [[ $_mk == MemAvailable: ]]; then
        mem_avail_kb=$_mv
        break
      fi
    done < /proc/meminfo
  fi
  _quant_profile="${AIAH_METAL_QUANT_PROFILE:-q6_k}"
  _quant_profile=$(printf '%s' "$_quant_profile" | tr '[:upper:]-' '[:lower:]_')
  if [[ $_quant_profile != q6_k && $_quant_profile != q5_k_m && $_quant_profile != q4_k_m ]]; then
    echo "AIAH_METAL_QUANT_PROFILE must be q6_k, q5_k_m, or q4_k_m, got '${AIAH_METAL_QUANT_PROFILE}'." >&2
    exit 1
  fi
  export AIAH_METAL_QUANT_PROFILE="$_quant_profile"
  _mtp_quant="${AIAH_METAL_MTP_QUANT:-q6k}"
  _mtp_quant=$(printf '%s' "$_mtp_quant" | tr '[:upper:]-' '[:lower:]_')
  case "$_mtp_quant" in
    q6k | q6_k) _mtp_quant=q6k ;;
    q4k_ffn | q4_k_ffn) _mtp_quant=q4k_ffn ;;
    q4km | q4_k_m) _mtp_quant=q4km ;;
    q4k | q4_k) _mtp_quant=q4k ;;
    *)
      echo "AIAH_METAL_MTP_QUANT must be q6k, q4k_ffn, q4km, or q4k, got '${AIAH_METAL_MTP_QUANT}'." >&2
      exit 1
      ;;
  esac
  export AIAH_METAL_MTP_QUANT="$_mtp_quant"
  if [[ $_quant_has_pin != true || ( ${INPUT_CACHE:-false} != true && ! -f $cached && -z ${AIAH_MODEL_CACHE_DIR:-} ) ]]; then
    draft_reserve_mib=0
    if [[ ${AIAH_METAL_DISABLE_DRAFT:-false} != true && -f $AIAH_ROOT/scripts/smolmaxxing/mtp.pin ]]; then
      guest_pin_fields=0
      if [[ -f $AIAH_ROOT/scripts/boot/metal/guest.pin ]]; then
        read -ra _guest_pin_cols < "$AIAH_ROOT/scripts/boot/metal/guest.pin" || true
        guest_pin_fields=${#_guest_pin_cols[@]}
      fi
      if [[ ${AIAH_METAL_STAGE_MTP_SHARDS:-false} == true || ${AIAH_METAL_BUILD_RELEASE:-false} == true || $guest_pin_fields -lt 6 || $_mtp_quant != q6k ]]; then
        draft_reserve_mib=384
      else
        draft_reserve_mib=128
      fi
    fi
    weights_base="$RUNNER_TEMP"
    if [[ -d /dev/shm && -w /dev/shm ]]; then
      if [[ ${RUNNER_ENVIRONMENT:-} == github-hosted || -r /etc/sudoers.d/runner || $EUID -eq 0 ]]; then
        # Private tmpfs mounted in weights-dir.sh draws directly from MemAvailable
        # and consumes 0 bytes of /dev/shm's 50% quota (skip synchronous sudo -n true).
        if (( mem_avail_kb * 1024 >= model_size + (draft_reserve_mib + 2048) * 1048576 )); then
          weights_base=/dev/shm
        fi
      elif [[ -n ${shm_avail_kb:-} ]] &&
           (( shm_avail_kb * 1024 >= model_size + draft_reserve_mib * 1048576 &&
              mem_avail_kb * 1024 >= model_size + (draft_reserve_mib + 2048) * 1048576 )); then
        weights_base=/dev/shm
      fi
    fi
    metal_weights=$(mktemp -d "$weights_base/aiah-weights.XXXXXXXX")
    metal_dir="$metal_weights/guest"
    metal_docker_config="$RUNNER_TEMP/aiah-docker-config.$$"
    mkdir -p "$metal_docker_config"
    {
      echo "metal_weights=$metal_weights"
      echo "metal_docker_config=$metal_docker_config"
    } >> "$GITHUB_STATE"
    # Overlap hugepage tmpfs mount (~50-65 ms) with guest.mts Node boot (~125 ms) + HEAD.
    if [[ $weights_base == /dev/shm ]]; then
      (
        cd "$AIAH_ROOT"
        AIAH_WEIGHTS_MODEL_BYTES="$model_size" bash scripts/boot/weights-dir.sh "$RUNNER_TEMP" 2048 metal "$metal_weights" >/dev/null
        : > "$weights_ready"
      ) &
      weights_mount_pid=$!
    else
      : > "$weights_ready"
    fi
    # Start model download immediately while mount, key hashing & cache restores run in parallel.
    stream_progress_file=''
    guest_ready_file=''
    fetch_log=''
    if [[ ${AIAH_METAL_STREAM_WEIGHTS:-0} == 1 ]]; then
      stream_progress_file="$RUNNER_TEMP/aiah-stream-progress.bin"
      guest_ready_file="$RUNNER_TEMP/aiah-guest.ready"
      fetch_log="$RUNNER_TEMP/aiah-metal-fetch.log"
      rm -f "$stream_progress_file" "$guest_ready_file" "$fetch_log"
      if [[ $_quant_profile == q6_k ]]; then
        setsid env AIAH_METAL_SKIP_TAIL=true AIAH_METAL_WEIGHTS_READY_FILE="$weights_ready" AIAH_METAL_RANGE0_READY_FILE="$range0_ready" AIAH_METAL_GUEST_READY_FILE="$guest_ready_file" AIAH_METAL_STREAM_PROGRESS_FILE="$stream_progress_file" AIAH_METAL_GUEST_CACHE_DIR="$metal_bin_dir" AIAH_METAL_GUEST_CACHE_READY_FILE="$guest_cache_ready" AIAH_METAL_TOK_READY_FILE="$tok_ready_file" AIAH_METAL_MTP_PACK_BIN="$metal_mtp_pack" AIAH_METAL_MTP_PACK_READY_FILE="$kvm_ready_file" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-}" AIAH_METAL_CACHE_TOKENIZER_ONLY=true AIAH_GHCR_TOKEN="${INPUT_TOKEN:-}" DOCKER_CONFIG="$metal_docker_config" "$AIAH_NODE" "$AIAH_ROOT/scripts/boot/metal/guest.mts" fetch "$metal_dir" </dev/null >"$fetch_log" 2>&1 &
      else
        setsid env AIAH_METAL_SKIP_TAIL=true AIAH_METAL_WEIGHTS_READY_FILE="$weights_ready" AIAH_METAL_RANGE0_READY_FILE="$range0_ready" AIAH_METAL_GUEST_READY_FILE="$guest_ready_file" AIAH_METAL_STREAM_PROGRESS_FILE="$stream_progress_file" AIAH_METAL_GUEST_CACHE_DIR="$metal_bin_dir" AIAH_METAL_GUEST_CACHE_READY_FILE="$guest_cache_ready" AIAH_METAL_TOK_READY_FILE="$tok_ready_file" AIAH_METAL_MTP_PACK_BIN="$metal_mtp_pack" AIAH_METAL_MTP_PACK_READY_FILE="$kvm_ready_file" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-}" AIAH_METAL_QUANT_PROFILE="$_quant_profile" AIAH_METAL_CACHE_TOKENIZER_ONLY=true AIAH_GHCR_TOKEN="${INPUT_TOKEN:-}" DOCKER_CONFIG="$metal_docker_config" "$AIAH_NODE" "$AIAH_ROOT/scripts/boot/metal/guest.mts" fetch-quant "$metal_dir" --quant "$_quant_profile" </dev/null >"$fetch_log" 2>&1 &
      fi
      fetch_pid=$!
      streaming_fetch_pid=$fetch_pid
    else
      if [[ $_quant_profile == q6_k ]]; then
        AIAH_METAL_SKIP_TAIL=true AIAH_METAL_WEIGHTS_READY_FILE="$weights_ready" AIAH_METAL_RANGE0_READY_FILE="$range0_ready" AIAH_METAL_STREAM_PROGRESS_FILE="$stream_progress_file" AIAH_METAL_GUEST_CACHE_DIR="$metal_bin_dir" AIAH_METAL_GUEST_CACHE_READY_FILE="$guest_cache_ready" AIAH_METAL_TOK_READY_FILE="$tok_ready_file" AIAH_METAL_MTP_PACK_BIN="$metal_mtp_pack" AIAH_METAL_MTP_PACK_READY_FILE="$kvm_ready_file" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-}" AIAH_METAL_CACHE_TOKENIZER_ONLY=true AIAH_GHCR_TOKEN="${INPUT_TOKEN:-}" DOCKER_CONFIG="$metal_docker_config" "$AIAH_NODE" "$AIAH_ROOT/scripts/boot/metal/guest.mts" fetch "$metal_dir" &
      else
        AIAH_METAL_SKIP_TAIL=true AIAH_METAL_WEIGHTS_READY_FILE="$weights_ready" AIAH_METAL_RANGE0_READY_FILE="$range0_ready" AIAH_METAL_STREAM_PROGRESS_FILE="$stream_progress_file" AIAH_METAL_GUEST_CACHE_DIR="$metal_bin_dir" AIAH_METAL_GUEST_CACHE_READY_FILE="$guest_cache_ready" AIAH_METAL_TOK_READY_FILE="$tok_ready_file" AIAH_METAL_MTP_PACK_BIN="$metal_mtp_pack" AIAH_METAL_MTP_PACK_READY_FILE="$kvm_ready_file" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-}" AIAH_METAL_QUANT_PROFILE="$_quant_profile" AIAH_METAL_CACHE_TOKENIZER_ONLY=true AIAH_GHCR_TOKEN="${INPUT_TOKEN:-}" DOCKER_CONFIG="$metal_docker_config" "$AIAH_NODE" "$AIAH_ROOT/scripts/boot/metal/guest.mts" fetch-quant "$metal_dir" --quant "$_quant_profile" &
      fi
      fetch_pid=$!
    fi
  else
    metal_weights=$(cd "$AIAH_ROOT" && AIAH_WEIGHTS_MODEL_BYTES="$model_size" bash scripts/boot/weights-dir.sh "$RUNNER_TEMP" 2048 metal)
    metal_dir="$metal_weights/guest"
    metal_docker_config="$RUNNER_TEMP/aiah-docker-config.$$"
    mkdir -p "$metal_docker_config"
    {
      echo "metal_weights=$metal_weights"
      echo "metal_docker_config=$metal_docker_config"
    } >> "$GITHUB_STATE"
  fi
  # Keep uncompressed prefix cache blobs and cache restore scratch in /dev/shm
  # only when writable with >= 512 MiB shm free AND MemAvailable - model_size >= 3 GiB
  # (falls back to $RUNNER_TEMP on tight-RAM 6-10 GiB MoE runners to avoid OOM-killing aiah-kvm).
  prefix_shm_ok=false
  if [[ -n ${shm_avail_kb:-} ]] && (( shm_avail_kb >= 524288 && mem_avail_kb * 1024 >= model_size + 3221225472 )); then
    prefix_shm_ok=true
  fi
  if [[ -n ${AIAH_METAL_PREFIX_CACHE_DIR:-} ]]; then
    metal_prefix_cache="$AIAH_METAL_PREFIX_CACHE_DIR"
  elif [[ $prefix_shm_ok == true ]]; then
    metal_prefix_cache="/dev/shm/aiah-metal-prefix-cache"
  else
    metal_prefix_cache="$RUNNER_TEMP/aiah-metal-prefix-cache"
  fi
  if [[ -n ${AIAH_METAL_PREFIX_SLOTS_CACHE_DIR:-} ]]; then
    metal_prefix_slots_cache="$AIAH_METAL_PREFIX_SLOTS_CACHE_DIR"
  elif [[ $prefix_shm_ok == true ]]; then
    metal_prefix_slots_cache="/dev/shm/aiah-metal-prefix-slots-cache"
  else
    metal_prefix_slots_cache="$RUNNER_TEMP/aiah-metal-prefix-slots-cache"
  fi
  if [[ $prefix_shm_ok == true && -n ${shm_avail_kb:-} ]] && (( shm_avail_kb >= 1048576 )); then
    prefix_shm_tmp_ok=true
  fi
  prefix_cache_runner_temp="$RUNNER_TEMP"
  if [[ $metal_prefix_cache == /dev/shm/* && $prefix_shm_tmp_ok == true ]]; then
    shm_tmp="/dev/shm/aiah-prefix-tmp"
    mkdir -p "$shm_tmp"
    prefix_cache_runner_temp="$shm_tmp"
  fi
  # Resolve prefixCacheAbi dynamically from model-profile.mts for the active
  # AIAH_METAL_MODEL_FAMILY (default qwen35), adding ~0 ms startup overhead.
  prefix_abi=''
  _target_family="${AIAH_METAL_MODEL_FAMILY:-}"
  if [[ -z $_target_family ]]; then
    _target_family='qwen35'
  else
    _target_family=$(printf '%s' "$_target_family" | tr '[:upper:]' '[:lower:]')
  fi
  _profile_match=false
  _id_re="^[[:space:]]*id:[[:space:]]*['\"]([^'\"]+)['\"]"
  _abi_re="^[[:space:]]*prefixCacheAbi:[[:space:]]*['\"]([^'\"]+)['\"]"
  if [[ -r "$AIAH_ROOT/scripts/boot/metal/serve/model-profile.mts" ]]; then
    while IFS= read -r _pline; do
      if [[ $_pline =~ $_id_re ]]; then
        if [[ ${BASH_REMATCH[1]} == "$_target_family" ]]; then
          _profile_match=true
        else
          _profile_match=false
        fi
      elif [[ $_profile_match == false && $_pline == *architectures:* && ( $_pline == *"'$_target_family'"* || $_pline == *"\"$_target_family\""* ) ]]; then
        _profile_match=true
      elif [[ $_profile_match == true && $_pline =~ $_abi_re ]]; then
        prefix_abi=${BASH_REMATCH[1]}
        break
      fi
    done < "$AIAH_ROOT/scripts/boot/metal/serve/model-profile.mts"
  fi
  if [[ $_target_family == qwen35 && $_quant_profile != q6_k ]]; then
    prefix_abi="qwen35-4b-${_quant_profile}-prefix-v5"
  fi
  if [[ -z $prefix_abi ]]; then
    prefix_abi_re="^(export[[:space:]]+const[[:space:]]+)?PREFIX_CACHE_ABI[[:space:]]*=[[:space:]]*['\"]([^'\"]+)['\"]"
    while IFS= read -r const_line; do
      if [[ $const_line =~ $prefix_abi_re ]]; then
        prefix_abi=${BASH_REMATCH[2]}
        break
      fi
    done < "$AIAH_ROOT/scripts/boot/metal/serve/constants.mts"
  fi
  read -r abi_sha _ < <(printf '%s' "${prefix_abi:-unknown}" | sha256sum)
  prefix_digest="$digest"
  if [[ $_target_family == qwen35 && $_quant_profile != q6_k ]]; then
    prefix_digest="${digest}-${_quant_profile}"
  fi
  if [[ $_target_family == qwen35 && $_mtp_quant != q6k ]]; then
    prefix_digest="${prefix_digest}-mtp-${_mtp_quant}"
  fi
  prefix_restore_key="metal-prefix-slot0-v6-${abi_sha}-${prefix_digest}-${context}-"
  prefix_key="${prefix_restore_key}${GITHUB_RUN_ID:-local}"
  prefix_slots_restore_key="metal-prefix-slots-v6-${abi_sha}-${prefix_digest}-${context}-"
  prefix_slots_key="${prefix_slots_restore_key}${GITHUB_RUN_ID:-local}"
  read -r _ elf_sha _ tok_sha _ < "$AIAH_ROOT/scripts/boot/metal/guest.pin"
  bin_key="aiah-metal-tok-v1-${tok_sha}"
  read -r kvm_sha _ < <(cat "$AIAH_ROOT/scripts/boot/metal/aiah-kvm.c" "$AIAH_ROOT/scripts/boot/metal/elf32-loader.h" "$AIAH_ROOT/scripts/boot/metal/kernel/q6k_tile4.h" "$AIAH_ROOT/scripts/boot/metal/kernel/q4_0_repack.h" "$AIAH_ROOT/scripts/boot/metal/build/mtp-pack.c" | sha256sum)
  kvm_key="aiah-kvm-v1-${kvm_sha}"
  metal_snapshot_dir=''
  metal_snapshot_file=''
  snap_key=''
  snap_hit_file=''
  snap_restore_ready=''
  if [[ $snapshot_cow_enabled == true && -z ${AIAH_METAL_SNAPSHOT_COW:-} && -z ${AIAH_METAL_SNAPSHOT_SAVE:-} ]]; then
    _snap_isa='scalar'
    if [[ -r /proc/cpuinfo ]]; then
      if grep -q -m1 -E '\bavx512_vnni\b' /proc/cpuinfo; then
        _snap_isa='avx512vnni'
      elif grep -q -m1 -E '\bavx2\b' /proc/cpuinfo; then
        _snap_isa='avx2'
      fi
    fi
    _snap_vcpus=$(nproc 2>/dev/null || echo 1)
    _snap_repack="t${AIAH_METAL_REPACK_TILE4:-0}q${AIAH_METAL_REPACK_Q4_0:-auto}"
    metal_snapshot_dir="$RUNNER_TEMP/aiah-metal-snapshot"
    metal_snapshot_file="$metal_snapshot_dir/warm.snap"
    snap_key="metal-snap-v2-${_target_family}-${_snap_isa}-v${_snap_vcpus}-${_snap_repack}-${elf_sha}-${prefix_digest}-${context}"
    snap_hit_file="$RUNNER_TEMP/aiah-metal-snap.hit"
    snap_restore_ready="$RUNNER_TEMP/aiah-metal-snap.ready"
    rm -f "$snap_hit_file" "$snap_restore_ready"
    echo "metal_snapshot_dir=$metal_snapshot_dir" >> "$GITHUB_STATE"
  fi
  {
    echo "metal_prefix_cache=$metal_prefix_cache"
    echo "metal_prefix_key=$prefix_key"
    echo "metal_prefix_ready_file=$prefix_ready_file"
    echo "metal_prefix_slots_cache=$metal_prefix_slots_cache"
    echo "metal_prefix_slots_key=$prefix_slots_key"
    echo "metal_prefix_slots_ready_file=$prefix_slots_ready_file"
    echo "metal_pidfile=$metal_pidfile"
  } >> "$GITHUB_STATE"
  # Process 1: restore Slot 0 prefix cache in its own Node process using matching tmpfs
  # RUNNER_TEMP so large prefix blobs stay 100% on /dev/shm (zero EXDEV, isolated event loop).
  # RAM slots (metal-prefix-slots-v6) are launched AFTER model.gguf fetch finishes to avoid NIC contention.
  # Redirect stdio so prepare.sh can exit without blocking on prefix restore completion.
  (
    cd "$AIAH_ROOT"
    RUNNER_TEMP="$prefix_cache_runner_temp" "$AIAH_NODE" "$AIAH_ROOT/scripts/boot/metal/restore-caches.mts" \
      --job --key "$prefix_key" --restore-key "$prefix_restore_key" --path "$metal_prefix_cache" --sig-file "$prefix_sig_file" --ready-file "$prefix_ready_file" --parallel-download || true
  ) </dev/null >"$prefix_restore_log" 2>&1 &
  prefix_restore_pid=$!
  ext4_restore_args=(
    --job --key "$bin_key" --path "$metal_bin_dir" --ensure-dir --hit-file "$bin_hit_file" --ready-file "$guest_cache_ready"
    --job --key "$kvm_key" --path "$metal_kvm_dir" --ensure-dir --hit-file "$kvm_restore_hit_file" --ready-file "$kvm_restore_ready"
  )
  if [[ -n $snap_key && -n $metal_snapshot_dir ]]; then
    ext4_restore_args+=(
      --job --key "$snap_key" --path "$metal_snapshot_dir" --ensure-dir --hit-file "$snap_hit_file" --ready-file "$snap_restore_ready"
    )
  fi
  serve_bundle_hit_file=''
  serve_bundle_ready=''
  if [[ ! -s $AIAH_ROOT/dist/metal-serve.mjs ]]; then
    serve_bundle_sha=$( (cd "$AIAH_ROOT" && LC_ALL=C ls -1 scripts/boot/metal/serve.mts scripts/boot/metal/serve/*.mts scripts/boot/metal/guest.mts scripts/boot/metal/stage.mts scripts/smolmaxxing/download-model.mts src/is-main-module.mts | xargs sha256sum) | sha256sum | awk '{print $1}' )
    serve_bundle_key="aiah-metal-serve-v1-${serve_bundle_sha}"
    serve_bundle_hit_file="$RUNNER_TEMP/aiah-metal-serve.hit"
    serve_bundle_ready="$RUNNER_TEMP/aiah-metal-serve.ready"
    rm -f "$serve_bundle_hit_file" "$serve_bundle_ready"
    ext4_restore_args+=(
      --job --key "$serve_bundle_key" --path dist --ensure-dir --hit-file "$serve_bundle_hit_file" --ready-file "$serve_bundle_ready"
    )
  fi
  rt_key=''
  if [[ ${AIAH_RESTORE_RUNTIME_DEPS:-false} == true && ! -d $AIAH_ROOT/node_modules/@socketsecurity/lib ]]; then
    read -r rt_sha _ < <(sha256sum "$AIAH_ROOT/pnpm-lock.yaml")
    rt_key="aiah-rt-v2-${rt_sha}"
    rt_hit_file="$RUNNER_TEMP/aiah-rt.hit"
    rt_restore_ready="$RUNNER_TEMP/aiah-rt.ready"
    rm -f "$rt_hit_file" "$rt_restore_ready"
    ext4_restore_args+=(
      --job --key "$rt_key" --path node_modules --hit-file "$rt_hit_file" --ready-file "$rt_restore_ready"
    )
  fi
  # Process 2: restore all ext4-targeted caches concurrently in one Node process
  # using real ext4 RUNNER_TEMP (zero EXDEV copies across node_modules / tokenizer / kvm).
  (
    cd "$AIAH_ROOT"
    "$AIAH_NODE" "$AIAH_ROOT/scripts/boot/metal/restore-caches.mts" "${ext4_restore_args[@]}" || true
  ) &
  ext4_caches_restore_pid=$!
  (
    while [[ ! -f $kvm_restore_ready ]] && kill -0 "$ext4_caches_restore_pid" 2>/dev/null; do
      sleep 0.01
    done
    kvm_hit=false
    read -r kvm_hit < "$kvm_restore_hit_file" 2>/dev/null || kvm_hit=false
    mkdir -p "$metal_kvm_dir"
    if [[ "${kvm_hit:-false}" == "true" && -x "$metal_kvm" && -x "$metal_mtp_pack" ]]; then
      echo true > "$kvm_hit_file"
    else
      echo false > "$kvm_hit_file"
      if command -v gcc >/dev/null && [[ -f $AIAH_ROOT/scripts/boot/metal/aiah-kvm.c ]]; then
        nice -n 19 bash "$AIAH_ROOT/scripts/boot/metal/setup-kvm.sh" --compile-only "$metal_kvm"
      elif ! command -v qemu-system-x86_64 >/dev/null; then
        sudo apt-get update -qq && sudo apt-get install -y --no-install-recommends qemu-system-x86
      fi
    fi
    : > "$kvm_ready_file"
  ) &
  kvm_build_pid=$!
  if [[ -n $rt_key ]]; then
    (
      cd "$AIAH_ROOT"
      while [[ ! -f $rt_restore_ready ]] && kill -0 "$ext4_caches_restore_pid" 2>/dev/null; do
        sleep 0.01
      done
      rt_hit=false
      read -r rt_hit < "$rt_hit_file" 2>/dev/null || rt_hit=false
      if [[ "${rt_hit:-false}" != "true" || ! -d node_modules/@socketsecurity/lib ]]; then
        tb_ver=$(awk -F: '/@sinclair\/typebox:/ { gsub(/[^0-9.]/, "", $2); print $2; exit }' pnpm-workspace.yaml)
        sl_ver=$(awk -F: '/@socketsecurity\/lib:/ { gsub(/[^0-9.]/, "", $2); print $2; exit }' pnpm-workspace.yaml)
        rt_tmp=$(mktemp -d)
        npm install --prefix "$rt_tmp" --no-save --ignore-scripts --no-audit --no-fund \
          "@sinclair/typebox@${tb_ver:-0.34.52}" \
          "@socketsecurity/lib@${sl_ver:-7.1.0}"
        rm -rf node_modules
        mv "$rt_tmp/node_modules" node_modules
        rm -rf "$rt_tmp"
        "$AIAH_NODE" .vowen/scripts/cache/save.mts --key "$rt_key" --path node_modules || true
      fi
    ) &
    rt_restore_pid=$!
  fi
  (
    bash "$AIAH_ROOT/scripts/boot/metal/setup-kvm.sh" --udev-only
    : > "$udev_ready"
  ) &
  udev_pid=$!
elif [[ ${AIAH_RESTORE_RUNTIME_DEPS:-false} == true && ! -d $AIAH_ROOT/node_modules/@socketsecurity/lib ]]; then
  (
    cd "$AIAH_ROOT"
    read -r rt_sha _ < <(sha256sum pnpm-lock.yaml)
    rt_key="aiah-rt-v2-${rt_sha}"
    rt_out=$(mktemp)
    GITHUB_OUTPUT="$rt_out" "$AIAH_NODE" .vowen/scripts/cache/restore.mts --key "$rt_key" --path node_modules || true
    rt_hit=$(awk -F= '$1 == "cache-hit" { print $2 }' "$rt_out" | tail -n 1)
    rm -f "$rt_out"
    if [[ "${rt_hit:-false}" != "true" || ! -d node_modules/@socketsecurity/lib ]]; then
      tb_ver=$(awk -F: '/@sinclair\/typebox:/ { gsub(/[^0-9.]/, "", $2); print $2; exit }' pnpm-workspace.yaml)
      sl_ver=$(awk -F: '/@socketsecurity\/lib:/ { gsub(/[^0-9.]/, "", $2); print $2; exit }' pnpm-workspace.yaml)
      rt_tmp=$(mktemp -d)
      npm install --prefix "$rt_tmp" --no-save --ignore-scripts --no-audit --no-fund \
        "@sinclair/typebox@${tb_ver:-0.34.52}" \
        "@socketsecurity/lib@${sl_ver:-7.1.0}"
      rm -rf node_modules
      mv "$rt_tmp/node_modules" node_modules
      rm -rf "$rt_tmp"
      "$AIAH_NODE" .vowen/scripts/cache/save.mts --key "$rt_key" --path node_modules || true
    fi
  ) &
  rt_restore_pid=$!
fi
if [[ -n $fetch_pid ]]; then
  # Pre-boot serve.mts as soon as Range 0 + tokenizer (cached OR Layer 1 landed) + udev are ready so
  # TokenizerProcess initializes while the remaining GGUF ranges finish downloading.
  (
    while [[ ! -f $fetch_done_file ]]; do
      if [[ -f $range0_ready && -f $udev_ready && -f $metal_dir/model.gguf ]]; then
        tok_ready=false
        if [[ -f $tok_ready_file && -f $metal_bin_dir/aiah-metal-tokenizer ]]; then
          tok_ready=true
        elif [[ -f $guest_cache_ready && -f $metal_bin_dir/aiah-metal-tokenizer ]]; then
          read -r _bin_hit < "$bin_hit_file" 2>/dev/null || _bin_hit=false
          if [[ $_bin_hit == true || -x $metal_bin_dir/aiah-metal-tokenizer ]]; then
            tok_ready=true
          fi
        fi
        if [[ $tok_ready == true ]]; then
          if [[ -n $snap_restore_ready && -n $metal_snapshot_file ]]; then
            while [[ ! -f $snap_restore_ready ]] && kill -0 "$ext4_caches_restore_pid" 2>/dev/null; do
              sleep 0.01
            done
            _snap_hit=false
            read -r _snap_hit < "$snap_hit_file" 2>/dev/null || _snap_hit=false
            if [[ $_snap_hit == true && -s $metal_snapshot_file ]]; then
              AIAH_METAL_SNAPSHOT_COW="$metal_snapshot_file"
            else
              AIAH_METAL_SNAPSHOT_SAVE="$metal_snapshot_file"
            fi
          fi
          if [[ -n $serve_bundle_ready ]]; then
            for ((_sbw=0; _sbw<50; _sbw++)); do
              if [[ -f $serve_bundle_ready ]] || ! kill -0 "$ext4_caches_restore_pid" 2>/dev/null; then break; fi
              sleep 0.01
            done
          fi
          chmod 0755 "$metal_bin_dir/aiah-metal-tokenizer" 2>/dev/null || true
          serve_entry="$AIAH_ROOT/scripts/boot/metal/serve.mts"
          if [[ -s $AIAH_ROOT/dist/metal-serve.mjs ]]; then
            serve_entry="$AIAH_ROOT/dist/metal-serve.mjs"
          fi
          repack_in_place_env="${AIAH_METAL_REPACK_IN_PLACE:-}"
          stream_args=()
          if [[ -n ${stream_progress_file:-} ]]; then
            stream_args+=(--stream-progress-file "$stream_progress_file")
          fi
          setsid sudo runuser -u "$USER" -g kvm -- env AIAH_REQUIRE_KVM=true AIAH_NODE="$AIAH_NODE" AIAH_METAL_KVM_BIN="$metal_kvm" AIAH_METAL_PREFIX_CACHE_DIR="$metal_prefix_cache" AIAH_METAL_PREFIX_READY_FILE="$prefix_ready_file" AIAH_METAL_PREFIX_SLOTS_CACHE_DIR="$metal_prefix_slots_cache" AIAH_METAL_PREFIX_SLOTS_READY_FILE="$prefix_slots_ready_file" AIAH_METAL_DISABLE_DRAFT="${AIAH_METAL_DISABLE_DRAFT:-}" AIAH_METAL_MODEL_FAMILY="${AIAH_METAL_MODEL_FAMILY:-}" AIAH_METAL_QUANT_PROFILE="${AIAH_METAL_QUANT_PROFILE:-}" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-}" AIAH_METAL_SNAPSHOT_COW="${AIAH_METAL_SNAPSHOT_COW:-}" AIAH_METAL_SNAPSHOT_SAVE="${AIAH_METAL_SNAPSHOT_SAVE:-}" AIAH_METAL_BATCH_CONCURRENCY="${AIAH_METAL_BATCH_CONCURRENCY:-}" AIAH_METAL_REPACK_TILE4="${AIAH_METAL_REPACK_TILE4:-}" AIAH_METAL_REPACK_Q4_0="${AIAH_METAL_REPACK_Q4_0:-}" AIAH_METAL_REPACK_IN_PLACE="$repack_in_place_env" AIAH_METAL_REPACK_CACHE="${AIAH_METAL_REPACK_CACHE:-}" "$AIAH_NODE" "$serve_entry" --guest-dir "$metal_dir" --port 0 --model "$metal_dir/model.gguf" --tokenizer-bin "$metal_bin_dir/aiah-metal-tokenizer" --vocab-cache "$metal_bin_dir/vocab.cache" --context "$context" --wait-for-stage-file "$stage_ready_file" --pidfile "$metal_pidfile" ${stream_args[@]+"${stream_args[@]}"} </dev/null >"$RUNNER_TEMP/aiah-metal.log" 2>&1 &
          echo "$!" > "$early_serve_flag"
          exit 0
        fi
      fi
      sleep 0.01
    done
  ) &
  early_watch_pid=$!
  fetch_rc=0
  if [[ -n $streaming_fetch_pid ]]; then
    # Streaming weights mode: wait only for Range 0 (GGUF header), ELF+MTP guest
    # staging, and the 4 KiB progress header so KVM + Call 1 overlap the remaining
    # GGUF range downloads.
    while kill -0 "$streaming_fetch_pid" 2>/dev/null; do
      if [[ -f $range0_ready && -f $guest_ready_file && -f $stream_progress_file ]]; then
        prog_bytes=$(stat -c %s "$stream_progress_file" 2>/dev/null || stat -f %z "$stream_progress_file" 2>/dev/null || echo 0)
        if (( prog_bytes >= 4096 )); then
          break
        fi
      fi
      sleep 0.01
    done
    if ! kill -0 "$streaming_fetch_pid" 2>/dev/null; then
      wait "$streaming_fetch_pid" || fetch_rc=$?
      streaming_fetch_pid=''
      if [[ -n $fetch_log && -f $fetch_log ]]; then
        cat "$fetch_log" 2>/dev/null || true
      fi
    fi
  else
    wait "$fetch_pid" || fetch_rc=$?
  fi
  if [[ -n $weights_mount_pid ]]; then wait "$weights_mount_pid" || true; fi
  : > "$fetch_done_file"
  wait "$early_watch_pid" || true
  if (( fetch_rc != 0 )); then exit "$fetch_rc"; fi
  cached="$metal_dir/model.gguf"
else
  if [[ $_quant_has_pin != true ]]; then
    echo "AIAH_METAL_QUANT_PROFILE=${_pin_quant} requires scripts/smolmaxxing/model.${_pin_quant}.pin when not using metal fetch-quant." >&2
    exit 1
  fi
  mkdir -p "${cached%/*}"
  if ! valid; then
    restored=false
    if [[ ${INPUT_CACHE:-false} == true ]]; then
      cache restore
      if valid; then restored=true; fi
    fi
    if [[ $restored == false ]]; then
      if [[ ${RUNNER_ENVIRONMENT:-} == github-hosted && ${RUNNER_OS:-} == Linux &&
            ${INPUT_CACHE:-false} != true &&
            -z ${AIAH_MODEL_CACHE_DIR:-} ]]; then
        weights=$(cd "$AIAH_ROOT" && AIAH_WEIGHTS_MODEL_BYTES="$model_size" bash scripts/boot/weights-dir.sh "$RUNNER_TEMP" 4096)
        cached="$weights/$digest.gguf"
        echo "job_model=$cached" >> "$GITHUB_STATE"
      fi
      tmp=$(mktemp "${cached%/*}/.download.XXXXXXXX")
      "$AIAH_NODE" "$AIAH_ROOT/scripts/smolmaxxing/download-model.mts" "$tmp" --pin "$pin" --group-ranges 4
      chmod 444 "$tmp"
      mv -f "$tmp" "$cached"
      tmp=''
      if [[ ${INPUT_CACHE:-false} == true ]]; then echo 'save=true' >> "$GITHUB_STATE"; fi
    fi
  fi
fi
if [[ -n $pull_pid ]]; then wait "$pull_pid"; fi
prepare_elapsed_ms=$(( $(date +%s%3N) - prepare_start_ms ))
if [[ -n $prepare_index_to_sh_ms ]]; then
  echo "Gemma image and verified model prepared: ${prepare_elapsed_ms} ms (index_to_sh=${prepare_index_to_sh_ms} ms)"
else
  echo "Gemma image and verified model prepared: ${prepare_elapsed_ms} ms"
fi
echo "model=$cached" >> "$GITHUB_OUTPUT"
if [[ -n $metal_dir ]]; then
  if [[ -n $ext4_caches_restore_pid ]]; then
    while [[ ! -f $guest_cache_ready ]] && kill -0 "$ext4_caches_restore_pid" 2>/dev/null; do
      sleep 0.01
    done
  fi
  if [[ -n $kvm_build_pid ]]; then wait "$kvm_build_pid"; fi
  if [[ -n $udev_pid ]]; then wait "$udev_pid"; fi
  bin_hit=false
  read -r bin_hit < "$bin_hit_file" 2>/dev/null || bin_hit=false
  kvm_hit=false
  read -r kvm_hit < "$kvm_hit_file" 2>/dev/null || kvm_hit=false
  rm -f "$bin_hit_file" "$kvm_hit_file" "$kvm_restore_hit_file" "$kvm_restore_ready" "$guest_cache_ready" "$tok_ready_file" "$kvm_ready_file" "$udev_ready" "$weights_ready" "$range0_ready" "$fetch_done_file" ${serve_bundle_hit_file:+"$serve_bundle_hit_file"} ${serve_bundle_ready:+"$serve_bundle_ready"}
  if [[ ! -f $metal_dir/aiah-metal.elf ]]; then
    if [[ ${_quant_profile:-q6_k} == q6_k ]]; then
      AIAH_METAL_SKIP_TAIL=true AIAH_METAL_GUEST_CACHE_DIR="$metal_bin_dir" AIAH_METAL_MTP_PACK_BIN="$metal_mtp_pack" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-}" AIAH_METAL_CACHE_TOKENIZER_ONLY=true AIAH_GHCR_TOKEN="${INPUT_TOKEN:-}" DOCKER_CONFIG="$metal_docker_config" "$AIAH_NODE" "$AIAH_ROOT/scripts/boot/metal/guest.mts" prepare "$metal_dir" "$cached"
    else
      AIAH_METAL_SKIP_TAIL=true AIAH_METAL_GUEST_CACHE_DIR="$metal_bin_dir" AIAH_METAL_MTP_PACK_BIN="$metal_mtp_pack" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-}" AIAH_METAL_QUANT_PROFILE="$_quant_profile" AIAH_METAL_CACHE_TOKENIZER_ONLY=true AIAH_GHCR_TOKEN="${INPUT_TOKEN:-}" DOCKER_CONFIG="$metal_docker_config" "$AIAH_NODE" "$AIAH_ROOT/scripts/boot/metal/guest.mts" fetch-quant "$metal_dir" --quant "$_quant_profile" --model "$cached"
    fi
  fi
  if [[ "${bin_hit:-false}" != "true" ]]; then
    {
      echo "metal_bin_save_dir=$metal_bin_dir"
      echo "metal_bin_key=$bin_key"
    } >> "$GITHUB_STATE"
  fi
  if [[ "${kvm_hit:-false}" != "true" && -x $metal_kvm ]]; then
    {
      echo "metal_kvm_save_dir=$metal_kvm_dir"
      echo "metal_kvm_key=$kvm_key"
    } >> "$GITHUB_STATE"
  fi
  if [[ -n $snap_key && -n $metal_snapshot_file ]]; then
    if [[ -n $snap_restore_ready && -n $ext4_caches_restore_pid ]]; then
      while [[ ! -f $snap_restore_ready ]] && kill -0 "$ext4_caches_restore_pid" 2>/dev/null; do
        sleep 0.01
      done
    fi
    snap_hit=false
    read -r snap_hit < "$snap_hit_file" 2>/dev/null || snap_hit=false
    rm -f "$snap_hit_file" "$snap_restore_ready"
    if [[ "${snap_hit:-false}" == "true" && -s $metal_snapshot_file ]]; then
      AIAH_METAL_SNAPSHOT_COW="$metal_snapshot_file"
    else
      AIAH_METAL_SNAPSHOT_SAVE="$metal_snapshot_file"
      {
        echo "metal_snapshot_save_dir=$metal_snapshot_dir"
        echo "metal_snapshot_key=$snap_key"
      } >> "$GITHUB_STATE"
    fi
  fi
  # Release any early-started serve.mts (waiting on stage_ready_file) as soon as
  # staging, KVM build, and udev complete; prefix_restore_pid continues in
  # parallel and signals prefix_ready_file upon completion.
  : > "$stage_ready_file"
  if [[ -s $early_serve_flag ]]; then
    read -r metal_pid < "$early_serve_flag"
    rm -f "$early_serve_flag"
  else
    rm -f "$early_serve_flag"
    # The private weights filesystem is mounted noexec; execute tokenizer directly from RUNNER_TEMP cache dir.
    if [[ -f $metal_bin_dir/aiah-metal-tokenizer ]]; then
      chmod 0755 "$metal_bin_dir/aiah-metal-tokenizer"
      metal_bin="$metal_bin_dir/aiah-metal-tokenizer"
    else
      metal_bin=$(mktemp "$RUNNER_TEMP/aiah-metal-tokenizer.XXXXXXXX")
      echo "metal_bin=$metal_bin" >> "$GITHUB_STATE"
      install -m 0755 "$metal_dir/aiah-metal-tokenizer" "$metal_bin"
    fi
    serve_entry="$AIAH_ROOT/scripts/boot/metal/serve.mts"
    if [[ -s $AIAH_ROOT/dist/metal-serve.mjs ]]; then
      serve_entry="$AIAH_ROOT/dist/metal-serve.mjs"
    fi
    repack_in_place_env="${AIAH_METAL_REPACK_IN_PLACE:-}"
    stream_args=()
    if [[ -n ${stream_progress_file:-} ]]; then
      stream_args+=(--stream-progress-file "$stream_progress_file")
    fi
    setsid sudo runuser -u "$USER" -g kvm -- env AIAH_REQUIRE_KVM=true AIAH_NODE="$AIAH_NODE" AIAH_METAL_KVM_BIN="$metal_kvm" AIAH_METAL_PREFIX_CACHE_DIR="$metal_prefix_cache" AIAH_METAL_PREFIX_READY_FILE="$prefix_ready_file" AIAH_METAL_PREFIX_SLOTS_CACHE_DIR="$metal_prefix_slots_cache" AIAH_METAL_PREFIX_SLOTS_READY_FILE="$prefix_slots_ready_file" AIAH_METAL_DISABLE_DRAFT="${AIAH_METAL_DISABLE_DRAFT:-}" AIAH_METAL_MODEL_FAMILY="${AIAH_METAL_MODEL_FAMILY:-}" AIAH_METAL_QUANT_PROFILE="${AIAH_METAL_QUANT_PROFILE:-}" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-}" AIAH_METAL_SNAPSHOT_COW="${AIAH_METAL_SNAPSHOT_COW:-}" AIAH_METAL_SNAPSHOT_SAVE="${AIAH_METAL_SNAPSHOT_SAVE:-}" AIAH_METAL_BATCH_CONCURRENCY="${AIAH_METAL_BATCH_CONCURRENCY:-}" AIAH_METAL_REPACK_TILE4="${AIAH_METAL_REPACK_TILE4:-}" AIAH_METAL_REPACK_Q4_0="${AIAH_METAL_REPACK_Q4_0:-}" AIAH_METAL_REPACK_IN_PLACE="$repack_in_place_env" AIAH_METAL_REPACK_CACHE="${AIAH_METAL_REPACK_CACHE:-}" "$AIAH_NODE" "$serve_entry" --guest-dir "$metal_dir" --port 0 --model "$cached" --tokenizer-bin "$metal_bin" --vocab-cache "$metal_bin_dir/vocab.cache" --context "$context" --pidfile "$metal_pidfile" ${stream_args[@]+"${stream_args[@]}"} </dev/null >"$RUNNER_TEMP/aiah-metal.log" 2>&1 &
    metal_pid=$!
  fi
  echo "metal_pid=$metal_pid" >> "$GITHUB_STATE"
  metal_endpoint=''
  for ((j=0; j<9000; j++)); do
    if [[ -s $RUNNER_TEMP/aiah-metal.log ]]; then
      while IFS= read -r log_line; do
        if [[ $log_line == 'metal-ready '* ]]; then
          metal_endpoint=${log_line#'metal-ready '}
          metal_endpoint=${metal_endpoint%%[[:space:]]*}
          if [[ -z $metal_endpoint ]]; then
            echo 'Metal server announced readiness without an endpoint URL.' >&2
            rm -f "$stage_ready_file"
            exit 1
          fi
          break
        fi
      done < "$RUNNER_TEMP/aiah-metal.log"
    fi
    if [[ -n $metal_endpoint ]]; then
      rm -f "$stage_ready_file"
      if [[ -n $ext4_caches_restore_pid ]]; then
        wait "$ext4_caches_restore_pid" || true
      fi
      if [[ -n $rt_restore_pid ]]; then wait "$rt_restore_pid"; fi
      if [[ -n $rt_hit_file ]]; then rm -f -- "$rt_hit_file"; fi
      if [[ -n $rt_restore_ready ]]; then rm -f -- "$rt_restore_ready"; fi
      if [[ -n $prefix_restore_pid ]] && kill -0 "$prefix_restore_pid" 2>/dev/null; then
        # Let prefix_restore_pid finish asynchronously in the background; save reads
        # STATE_metal_prefix_sig_file and owns cleanup of the temp files.
        {
          echo "metal_prefix_sig_file=$prefix_sig_file"
          echo "metal_prefix_restore_pid=$prefix_restore_pid"
          echo "metal_prefix_restore_log=$prefix_restore_log"
          if [[ -n $shm_tmp ]]; then
            echo "metal_prefix_shm_tmp=$shm_tmp"
          fi
        } >> "$GITHUB_STATE"
        disown "$prefix_restore_pid" 2>/dev/null || true
        prefix_restore_pid=''
        prefix_sig_file=''
        prefix_restore_log=''
        shm_tmp=''
      else
        if [[ -n $prefix_restore_pid ]]; then
          wait "$prefix_restore_pid" || true
          prefix_restore_pid=''
        fi
        if [[ -n $prefix_restore_log && -f $prefix_restore_log ]]; then
          cat "$prefix_restore_log" 2>/dev/null || true
          rm -f -- "$prefix_restore_log"
          prefix_restore_log=''
        fi
        if [[ -n $prefix_sig_file && -s $prefix_sig_file ]]; then
          read -r pre_sig < "$prefix_sig_file" 2>/dev/null || pre_sig=''
          if [[ -n $pre_sig ]]; then
            echo "metal_prefix_sig=$pre_sig" >> "$GITHUB_STATE"
          fi
        elif [[ -d $metal_prefix_cache ]]; then
          read -r pre_sig _ < <(find "$metal_prefix_cache" -type f -printf '%P %s %T@\n' 2>/dev/null | sort | sha256sum) || pre_sig=''
          if [[ -n $pre_sig ]]; then
            echo "metal_prefix_sig=$pre_sig" >> "$GITHUB_STATE"
          fi
        fi
        if [[ -n $prefix_sig_file ]]; then rm -f -- "$prefix_sig_file"; prefix_sig_file=''; fi
      fi
      # Launch RAM-slots prefix cache restore AFTER model.gguf download finishes
      # (detached in background right before prepare.sh exits) for ZERO NIC contention
      # during prepare-gemma; downloads silently during Calls 1-2 before Call 3 runs.
      if [[ -n $prefix_slots_key && -n $metal_prefix_slots_cache ]]; then
        slots_runner_temp="$RUNNER_TEMP"
        if [[ $metal_prefix_slots_cache == /dev/shm/* && $prefix_shm_tmp_ok == true ]]; then
          slots_shm_tmp="/dev/shm/aiah-prefix-slots-tmp"
          mkdir -p "$slots_shm_tmp"
          slots_runner_temp="$slots_shm_tmp"
        fi
        (
          cd "$AIAH_ROOT"
          RUNNER_TEMP="$slots_runner_temp" nice -n 10 "$AIAH_NODE" "$AIAH_ROOT/scripts/boot/metal/restore-caches.mts" \
            --job --key "$prefix_slots_key" --restore-key "$prefix_slots_restore_key" --path "$metal_prefix_slots_cache" --sig-file "$prefix_slots_sig_file" --ready-file "$prefix_slots_ready_file" --parallel-download || true
        ) </dev/null >"$prefix_slots_restore_log" 2>&1 &
        prefix_slots_restore_pid=$!
        {
          echo "metal_prefix_slots_sig_file=$prefix_slots_sig_file"
          echo "metal_prefix_slots_restore_pid=$prefix_slots_restore_pid"
          echo "metal_prefix_slots_restore_log=$prefix_slots_restore_log"
          if [[ -n $slots_shm_tmp ]]; then
            echo "metal_prefix_slots_shm_tmp=$slots_shm_tmp"
          fi
        } >> "$GITHUB_STATE"
        disown "$prefix_slots_restore_pid" 2>/dev/null || true
        prefix_slots_restore_pid=''
        prefix_slots_sig_file=''
        prefix_slots_restore_log=''
        slots_shm_tmp=''
      fi
      if [[ -n $streaming_fetch_pid ]] && kill -0 "$streaming_fetch_pid" 2>/dev/null; then
        {
          echo "metal_fetch_pid=$streaming_fetch_pid"
          echo "metal_fetch_log=$fetch_log"
          echo "metal_stream_progress_file=$stream_progress_file"
        } >> "$GITHUB_STATE"
        disown "$streaming_fetch_pid" 2>/dev/null || true
        streaming_fetch_pid=''
        fetch_log=''
        stream_progress_file=''
      elif [[ -n $stream_progress_file ]]; then
        fetch_late_rc=0
        if [[ -n $streaming_fetch_pid ]]; then
          wait "$streaming_fetch_pid" || fetch_late_rc=$?
          streaming_fetch_pid=''
        fi
        if [[ -n $fetch_log && -f $fetch_log ]]; then
          cat "$fetch_log" 2>/dev/null || true
          rm -f -- "$fetch_log"
          fetch_log=''
        fi
        if (( fetch_late_rc != 0 )); then
          exit "$fetch_late_rc"
        fi
        echo "metal_stream_progress_file=$stream_progress_file" >> "$GITHUB_STATE"
        stream_progress_file=''
      fi
      echo "endpoint=$metal_endpoint/v1" >> "$GITHUB_OUTPUT"
      exit 0
    fi
    serve_pid=''
    if [[ -s $metal_pidfile ]]; then
      read -r serve_pid < "$metal_pidfile" || true
    fi
    if [[ -n $serve_pid ]]; then
      if ! kill -0 "$serve_pid" 2>/dev/null; then break; fi
    elif [[ ! -d /proc/$metal_pid ]] && ! kill -0 "$metal_pid" 2>/dev/null; then
      break
    fi
    sleep 0.005
  done
  rm -f "$stage_ready_file"
  cat "$RUNNER_TEMP/aiah-metal.log" >&2
  exit 1
fi
if [[ ${INPUT_SERVE:-false} == true ]]; then
  warmup_args=()
  if [[ ${INPUT_WARMUP:-true} == false ]]; then warmup_args+=(--no-warmup); fi
  start_ms=$(date +%s%3N)
  id=$(docker run -d -p 127.0.0.1::8080 -v "$cached:/model.gguf:ro" "$INPUT_IMAGE" \
    --jinja --host 0.0.0.0 --port 8080 -m /model.gguf -t "$(nproc)" -c "$context" -np 1 --reasoning-budget 256 ${warmup_args[@]+"${warmup_args[@]}"})
  echo "container=$id" >> "$GITHUB_STATE"
  port=$(docker port "$id" 8080/tcp)
  endpoint="http://$port"
  for ((i=0; i<90; i++)); do
    if curl -fsS --max-time 1 "$endpoint/health" >/dev/null 2>&1; then
      echo "Gemma container start to healthy: $(( $(date +%s%3N) - start_ms )) ms"
      echo "Gemma total setup to healthy: $(( $(date +%s%3N) - prepare_start_ms )) ms"
      docker logs "$id" 2>&1 | grep -F 'model loaded' || true
      if [[ -n $rt_restore_pid ]]; then wait "$rt_restore_pid"; fi
      echo "endpoint=$endpoint/v1" >> "$GITHUB_OUTPUT"
      exit 0
    fi
    [[ $(docker inspect -f '{{.State.Running}}' "$id") == true ]] || break
    sleep 1
  done
  docker logs --tail 20 "$id" >&2
  exit 1
fi
if [[ -n $rt_restore_pid ]]; then wait "$rt_restore_pid"; fi
