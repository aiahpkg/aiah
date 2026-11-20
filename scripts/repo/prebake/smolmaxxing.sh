#!/usr/bin/env bash
# Build, strip, verify and package a runtime on any compatible Linux CI worker.
set -euo pipefail
[[ $# == 1 && $(uname -sm) == 'Linux x86_64' ]] || {
  echo 'Usage: smolmaxxing.sh NEW_OUTPUT_DIRECTORY (Ubuntu 24.04 x64)' >&2; exit 2;
}
root=$(cd "$(dirname "$0")/../../.." && pwd)
out=$1
[[ ! -e $out && ! -L $out ]] || { echo 'Output already exists.' >&2; exit 2; }
work=$(mktemp -d "${TMPDIR:-/tmp}/aiah-runtime.XXXXXXXX")
# Stage beside the destination, so a failed recipe leaves no partial artifact.
stage=''
cleanup() { rm -rf -- "$work"; if [[ -n $stage ]]; then rm -rf -- "$stage"; fi; }
trap cleanup EXIT
stage=$(mktemp -d "$(dirname "$out")/.aiah-package.XXXXXXXX")
"$root/scripts/repo/smolmaxxing/runtime.sh" build "$work/src"
install -m 755 "$work/src/build/bin/llama-server" "$stage/llama-server"
strip --strip-unneeded "$stage/llama-server"
cp "$work/src/LICENSE" "$stage/LICENSE-llama.cpp"
cp "$root/LICENSE" "$stage/LICENSE-aiah"
cp "$root/patches/smolmaxxing/LICENSE-smolmaxxing" "$stage/LICENSE-smolmaxxing"
{
  echo "llama_cpp=$(git -C "$work/src" rev-parse HEAD)"
  echo "smolmaxxing=$(git -C "$root" rev-parse :upstream/smolmaxxing)"
  echo "aiah=$(git -C "$root" rev-parse HEAD)"
} > "$stage/SOURCES"
# Release build scratch before fetching the model used by the smoke test.
rm -rf -- "$work/src"
"$stage/llama-server" --version
"$root/test/scripts/smolmaxxing-conformance.sh" "$stage/llama-server" ${AIAH_TEST_GGUF:+"$AIAH_TEST_GGUF"}
(cd "$stage" && sha256sum llama-server LICENSE-aiah LICENSE-llama.cpp LICENSE-smolmaxxing SOURCES > SHA256SUMS)
mv -Tn -- "$stage" "$out"
[[ ! -d $stage ]] || { echo 'Another build claimed the output directory.' >&2; exit 1; }
stage=''
