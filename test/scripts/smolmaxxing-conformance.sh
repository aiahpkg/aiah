#!/usr/bin/env bash
# Exercise the actual prebake on the pinned Qwen3.5-4B Q6_K model. A GGUF may be supplied
# by the caller when testing offline.
set -euo pipefail
server=${1:?Supply the path to llama-server}
tmp=$(mktemp -d)
pid=''
cleanup() {
  if [[ -n $pid ]]; then kill "$pid" 2>/dev/null || true; wait "$pid" || true; fi
  rm -rf "$tmp"
}
trap cleanup EXIT
model=${2:-"$tmp/model.gguf"}
root=$(cd "$(dirname "$0")/../.." && pwd)
{ read -r repo; read -r revision; read -r filename; read -r digest; } < "$root/scripts/smolmaxxing/model.pin"
if [[ $# == 1 ]]; then
  node "$root/scripts/smolmaxxing/download-model.mts" "$model"
else
  echo "$digest  $model" | sha256sum --check --status || { echo "GGUF checksum mismatch for $filename" >&2; exit 1; }
fi
check_response() {
port=${AIAH_TEST_PORT:-18080}
"$server" --jinja --host 127.0.0.1 --port "$port" -m "$model" -t 2 -c 4096 -np 1 \
  --reasoning-budget 256 >"$tmp/server.log" 2>&1 &
pid=$!
for ((i=0; i<90; i++)); do
  kill -0 "$pid" || { cat "$tmp/server.log" >&2; exit 1; }
  if curl --max-time 1 -fs "http://127.0.0.1:$port/health" >/dev/null; then break; fi
  sleep 1
done
  if ! node "$root/test/scripts/gemma-response.mts" "http://127.0.0.1:$port/v1"; then
    tail -n 50 "$tmp/server.log" >&2 || true
    exit 1
  fi
  kill "$pid"
  wait "$pid" || true
  pid=''
}
check_response
if [[ ${AIAH_TEST_BOTH_CACHE_MODES:-0} == 1 ]]; then
  AIAH_KEEP_MODEL_FILE_CACHE=1 check_response
fi
