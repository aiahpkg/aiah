#!/usr/bin/env bash
set -euo pipefail
{ read -r repo; read -r revision; read -r filename; read -r digest; } < "$AIAH_ROOT/scripts/repo/smolmaxxing/gemma.pin"
cached="$HOME/.cache/aiah/models/$digest.gguf"
key="aiah-gguf-v1-$digest"
cache() {
  "$AIAH_NODE" "$AIAH_ROOT/.vowen/scripts/cache/$1.mts" --key "$key" --path "$cached"
}
if [[ ${1:-} == save ]]; then
  if [[ -n ${STATE_container:-} ]]; then docker rm -f "$STATE_container" >/dev/null; fi
  if [[ ${STATE_save:-} == true ]]; then cache save; fi
  exit 0
fi

[[ $INPUT_IMAGE =~ ^ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$ ]]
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
  if ! grep -Eiq 'unauthorized|authentication required|denied|401 Unauthorized|403 Forbidden' "$config/pull.err"; then
    cat "$config/pull.err" >&2
    exit "$status"
  fi
  printf '%s\n' "$INPUT_TOKEN" | docker login ghcr.io -u "$GITHUB_ACTOR" --password-stdin
  timeout 180 docker pull "$INPUT_IMAGE"
)
pull_image &
pull_pid=$!
mkdir -p "$(dirname "$cached")"
valid() { [[ -f $cached ]] && echo "$digest  $cached" | sha256sum --check --status; }
if ! valid; then
  restored=false
  if [[ ${INPUT_CACHE:-false} == true ]]; then
    cache restore
    if valid; then restored=true; fi
  fi
  if [[ $restored == false ]]; then
    tmp=$(mktemp "$(dirname "$cached")/.download.XXXXXXXX")
    trap 'rm -f "$tmp"' EXIT
    python3 "$AIAH_ROOT/scripts/repo/smolmaxxing/download-model.py" "$tmp"
    chmod 444 "$tmp"
    mv -f "$tmp" "$cached"
    if [[ ${INPUT_CACHE:-false} == true ]]; then echo 'save=true' >> "$GITHUB_STATE"; fi
  fi
fi
wait "$pull_pid"
echo "model=$cached" >> "$GITHUB_OUTPUT"
if [[ ${INPUT_SERVE:-false} == true ]]; then
  context=${INPUT_CONTEXT:-4096}
  [[ $context =~ ^[1-9][0-9]{0,5}$ ]] && (( context <= 131072 )) || exit 2
  warmup_args=()
  if [[ ${INPUT_WARMUP:-true} == false ]]; then warmup_args+=(--no-warmup); fi
  start_ms=$(date +%s%3N)
  id=$(docker run -d -p 127.0.0.1::8080 -v "$cached:/model.gguf:ro" "$INPUT_IMAGE" \
    --host 0.0.0.0 --port 8080 -m /model.gguf -t 2 -c "$context" -np 1 --reasoning-budget 0 "${warmup_args[@]}" \
    --chat-template-kwargs '{"enable_thinking":false}')
  echo "container=$id" >> "$GITHUB_STATE"
  port=$(docker port "$id" 8080/tcp)
  endpoint="http://$port"
  for ((i=0; i<90; i++)); do
    if curl -fsS --max-time 1 "$endpoint/health" >/dev/null 2>&1; then
      echo "Gemma container start to healthy: $(( $(date +%s%3N) - start_ms )) ms"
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
