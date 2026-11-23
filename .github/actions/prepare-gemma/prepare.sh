#!/usr/bin/env bash
set -euo pipefail
pin="$AIAH_ROOT/scripts/repo/smolmaxxing/gemma.pin"
{ read -r repo; read -r revision; read -r filename; read -r digest; } < "$pin"
cached="${AIAH_MODEL_CACHE_DIR:-$HOME/.cache/aiah/models}/$digest.gguf"
key="aiah-gguf-v1-$digest"
cache() {
  "$AIAH_NODE" "$AIAH_ROOT/.vowen/scripts/cache/$1.mts" --key "$key" --path "$cached"
}
if [[ ${1:-} == save ]]; then
  if [[ -n ${STATE_container:-} ]]; then docker rm -f "$STATE_container" >/dev/null; fi
  if [[ ${STATE_save:-} == true ]]; then cache save; fi
  exit 0
fi

baked_ranges=${INPUT_BAKED_RANGES:-true}
default_preload=false
pinned_image() {
  awk -v mode="$1" '$1 == mode { print $2 }' "$AIAH_ROOT/scripts/repo/smolmaxxing/images.pin"
}
if [[ -z ${INPUT_IMAGE:-} ]]; then
  mode=runtime
  if [[ $baked_ranges == true ]]; then
    mode=gemma-preload
    default_preload=true
  fi
  INPUT_IMAGE=$(pinned_image "$mode")
fi
export INPUT_IMAGE
[[ $INPUT_IMAGE =~ ^ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$ ]]
registry_auth_error='unauthorized|authentication required|denied|401 Unauthorized|403 Forbidden'
registry_transient_error='timeout|timed out|deadline exceeded|connection (reset|refused)|temporary failure|unexpected EOF|too many requests|HTTP (429|50[0234])|status (429|50[0234])|50[0234] (Bad Gateway|Service Unavailable|Gateway Timeout|Internal Server Error)'
pull_image() (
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
pull_with_runtime_fallback() {
  if [[ -z ${AIAH_PRELOAD_FALLBACK_MARKER:-} ]]; then
    pull_image
    return
  fi
  local errors="$AIAH_PRELOAD_FALLBACK_MARKER.stderr" status
  if pull_image 2>"$errors"; then
    cat "$errors" >&2
    return
  else
    status=$?
  fi
  cat "$errors" >&2
  if grep -Eiq "$registry_auth_error" "$errors" ||
    { [[ $status != 124 ]] && ! grep -Eiq "$registry_transient_error" "$errors"; }; then
    return "$status"
  fi
  INPUT_IMAGE=$(pinned_image runtime)
  [[ $INPUT_IMAGE =~ ^ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$ ]] || return 1
  echo 'Gemma preload pull failed temporarily. Switching to the pinned runtime image and verifying missing ranges over HTTP.' >&2
  pull_image || return
  touch "$AIAH_PRELOAD_FALLBACK_MARKER"
}
extract_baked_ranges() {
  local directory=$1 image_pin expected_pin container status=0
  expected_pin=$(sha256sum < "$pin")
  image_pin=$(docker image inspect --format '{{ index .Config.Labels "io.aiah.model-range-pin" }}' "$INPUT_IMAGE")
  if [[ $image_pin != "${expected_pin%% *}" ]]; then
    echo 'The runtime image lacks the baked ranges for this Gemma pin. Publish the matching image and update AIAH_RUNTIME_IMAGE.' >&2
    return 1
  fi
  mkdir "$directory"
  container=$(docker create "$INPUT_IMAGE")
  docker cp "$container:/usr/share/aiah/model-ranges/." "$directory" || status=$?
  docker rm "$container" >/dev/null || true
  return "$status"
}
if [[ ${1:-} == extract ]]; then
  pull_with_runtime_fallback
  if [[ ! -f ${AIAH_PRELOAD_FALLBACK_MARKER:-} ]]; then
    extract_baked_ranges "$2"
  fi
  exit
fi
if [[ ${INPUT_SERVE:-false} == true ]]; then
  context=$("$AIAH_NODE" "$AIAH_ROOT/scripts/repo/smolmaxxing/context.mts" "${INPUT_CONTEXT:-}")
fi
scratch=$(mktemp -d)
unset AIAH_PRELOAD_FALLBACK_MARKER
if [[ $default_preload == true ]]; then
  export AIAH_PRELOAD_FALLBACK_MARKER="$scratch/runtime-fallback"
fi
tmp=''
trap 'if [[ -n $tmp ]]; then rm -f -- "$tmp"; fi; rm -rf -- "$scratch"' EXIT
prepare_start_ms=$(date +%s%3N)
pull_pid=''
if [[ $baked_ranges != true ]]; then
  pull_image &
  pull_pid=$!
fi
image_prepared=false
mkdir -p "$(dirname "$cached")"
valid() { [[ -f $cached ]] && echo "$digest  $cached" | sha256sum --check --status; }
if ! valid; then
  restored=false
  if [[ ${INPUT_CACHE:-false} == true ]]; then
    cache restore
    if valid; then restored=true; fi
  fi
  if [[ $restored == false ]]; then
    seed_args=()
    if [[ $baked_ranges == true ]]; then
      seed_args=(--seed-dir "$scratch/model-ranges" --prepare-seed "${BASH_SOURCE[0]}")
    fi
    tmp=$(mktemp "$(dirname "$cached")/.download.XXXXXXXX")
    python3 "$AIAH_ROOT/scripts/repo/smolmaxxing/download-model.py" "$tmp" ${seed_args[@]+"${seed_args[@]}"}
    image_prepared=true
    chmod 444 "$tmp"
    mv -f "$tmp" "$cached"
    tmp=''
    if [[ ${INPUT_CACHE:-false} == true ]]; then echo 'save=true' >> "$GITHUB_STATE"; fi
  fi
fi
if [[ -n $pull_pid ]]; then
  wait "$pull_pid"
elif [[ $image_prepared == false ]]; then
  pull_with_runtime_fallback
fi
if [[ -f ${AIAH_PRELOAD_FALLBACK_MARKER:-} ]]; then
  INPUT_IMAGE=$(pinned_image runtime)
fi
echo "Gemma image and verified model prepared: $(( $(date +%s%3N) - prepare_start_ms )) ms"
echo "model=$cached" >> "$GITHUB_OUTPUT"
if [[ ${INPUT_SERVE:-false} == true ]]; then
  warmup_args=()
  if [[ ${INPUT_WARMUP:-true} == false ]]; then warmup_args+=(--no-warmup); fi
  start_ms=$(date +%s%3N)
  id=$(docker run -d -p 127.0.0.1::8080 -v "$cached:/model.gguf:ro" "$INPUT_IMAGE" \
    --jinja --host 0.0.0.0 --port 8080 -m /model.gguf -t 2 -c "$context" -np 1 --reasoning-budget 0 ${warmup_args[@]+"${warmup_args[@]}"} \
    --chat-template-kwargs '{"enable_thinking":false}')
  echo "container=$id" >> "$GITHUB_STATE"
  port=$(docker port "$id" 8080/tcp)
  endpoint="http://$port"
  for ((i=0; i<90; i++)); do
    if curl -fsS --max-time 1 "$endpoint/health" >/dev/null 2>&1; then
      echo "Gemma container start to healthy: $(( $(date +%s%3N) - start_ms )) ms"
      echo "Gemma total setup to healthy: $(( $(date +%s%3N) - prepare_start_ms )) ms"
      docker logs "$id" 2>&1 | grep -F 'model loaded' || true
      echo "endpoint=$endpoint/v1" >> "$GITHUB_OUTPUT"
      exit 0
    fi
    [[ $(docker inspect -f '{{.State.Running}}' "$id") == true ]] || break
    sleep 1
  done
  docker logs --tail 20 "$id" >&2
  exit 1
fi
