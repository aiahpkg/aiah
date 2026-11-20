#!/usr/bin/env bash
# Exercise the actual prebake on the pinned Gemma model. A GGUF may be supplied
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
{ read -r repo; read -r revision; read -r filename; read -r digest; } < "$root/scripts/repo/smolmaxxing/gemma.pin"
if [[ $# == 1 ]]; then
  python3 "$root/scripts/repo/smolmaxxing/download-model.py" "$model"
else
  echo "$digest  $model" | sha256sum --check --status || { echo "GGUF checksum mismatch for $filename" >&2; exit 1; }
fi
check_response() {
port=${AIAH_TEST_PORT:-18080}
"$server" --host 127.0.0.1 --port "$port" -m "$model" -t 2 -c 4096 -np 1 \
  --reasoning-budget 0 --chat-template-kwargs '{"enable_thinking":false}' >"$tmp/server.log" 2>&1 &
pid=$!
for ((i=0; i<90; i++)); do
  kill -0 "$pid" || { cat "$tmp/server.log" >&2; exit 1; }
  if curl --max-time 1 -fs "http://127.0.0.1:$port/health" >/dev/null; then break; fi
  sleep 1
done
python3 "$root/test/scripts/gemma-response.py" "http://127.0.0.1:$port/v1"
  kill "$pid"
  wait "$pid" || true
  pid=''
}
check_response
if [[ ${AIAH_TEST_BOTH_CACHE_MODES:-0} == 1 ]]; then
  AIAH_KEEP_MODEL_FILE_CACHE=1 check_response
fi
