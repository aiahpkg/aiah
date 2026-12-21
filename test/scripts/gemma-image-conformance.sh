#!/usr/bin/env bash
# The prepare action already verified the mounted model and pulled the image.
set -euo pipefail
set -o errtrace
image=${1:?Supply the image digest}
model=${2:?Supply the verified GGUF path}
both_modes=${3:-false}
root=$(cd "$(dirname "$0")" && pwd)
container=''
logs_printed=false

dump_logs() {
  if [[ -n $container && $logs_printed != true ]]; then
    logs_printed=true
    docker logs --tail 30 "$container" >&2 || true
  fi
}

stop_container() {
  if [[ -n $container ]]; then
    docker rm -f "$container" >/dev/null || true
    container=''
  fi
}

on_err() {
  dump_logs
}

cleanup() {
  local rc=$?
  if (( rc != 0 )); then
    dump_logs
  fi
  stop_container
}

trap on_err ERR
trap cleanup EXIT

check_mode() {
  local keep_cache=$1 endpoint
  logs_printed=false
  container=$(docker run -d -p 127.0.0.1::8080 \
    -e "AIAH_KEEP_MODEL_FILE_CACHE=$keep_cache" -v "$model:/model.gguf:ro" "$image" \
    --jinja --host 0.0.0.0 --port 8080 -m /model.gguf -t 2 -c 4096 -np 1 \
    --reasoning-budget 256)
  endpoint="http://$(docker port "$container" 8080/tcp)"
  for ((attempt=0; attempt<90; attempt++)); do
    if curl -fsS --max-time 1 "$endpoint/health" >/dev/null 2>&1; then
      echo "Checking Qwen3.5 response with AIAH_KEEP_MODEL_FILE_CACHE=$keep_cache"
      node "$root/gemma-response.mts" "$endpoint/v1"
      node "$root/gemma-response.mts" "$endpoint/v1"
      stop_container
      return
    fi
    [[ $(docker inspect -f '{{.State.Running}}' "$container") == true ]] || break
    sleep 1
  done
  dump_logs
  return 1
}
check_mode 0
if [[ $both_modes == true ]]; then
  check_mode 1
fi
