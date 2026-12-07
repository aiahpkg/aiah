#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
sub=upstream/smolmaxxing
{ read -r base; read -r patch; } < "$root/scripts/smolmaxxing/runtime.pin"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

case "${1:-}" in
  status)
    pin=$(git -C "$root" rev-parse ":$sub")
    url=$(git -C "$root" config -f .gitmodules --get "submodule.$sub.url")
    head=$(git ls-remote --exit-code "$url" refs/heads/main | cut -f1)
    printf 'Pinned %s\nUpstream main %s\n' "$pin" "$head"
    exit 0 ;;
  init|review|generate|check|prepare|build) ;;
  *) echo "Usage: $0 status | init | review | generate | check | prepare NEW_DIRECTORY | build NEW_DIRECTORY" >&2; exit 2 ;;
esac

if [[ $1 == prepare || $1 == build ]]; then
  [[ $# == 2 && ! -e $2 && ! -L $2 ]] || { echo 'Supply a new output directory.' >&2; exit 2; }
fi

combined="$root/patches/smolmaxxing/aiah.patch"
if [[ $1 != prepare && $1 != build ]]; then
  pin=$(git -C "$root" rev-parse ":$sub")
  # Seed sparse patterns before the first checkout, including for older Git clients.
  mkdir -p "$tmp/template/info"
  printf '/*\n!/*/\n/patches/\n' > "$tmp/template/info/sparse-checkout"
  git -C "$root" -c init.templateDir="$tmp/template" -c core.sparseCheckout=true \
    submodule update --init --depth 1 --filter=blob:none -- "$sub"
  git -C "$root/$sub" sparse-checkout set --cone patches
  [[ $(git -C "$root/$sub" rev-parse HEAD) == "$pin" ]]
  [[ $1 != init ]] || exit 0
  if [[ $1 == review ]]; then
    git -C "$root/$sub" fetch --filter=blob:none --depth 1 origin refs/heads/main
    candidate=$(git -C "$root/$sub" rev-parse FETCH_HEAD)
    printf 'Review %s -> %s\n' "$pin" "$candidate"
    git -C "$root/$sub" diff "$pin" "$candidate" -- patches
    exit 0
  fi

fi

tree="$tmp/source"
if [[ $1 == prepare || $1 == build ]]; then tree=$2; fi
mkdir "$tree"
tree=$(cd "$tree" && pwd)
git -C "$tree" init -q
git -C "$tree" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git "$base"
git -C "$tree" checkout -q --detach FETCH_HEAD

if [[ $1 == generate || $1 == check ]]; then
  git -C "$root/$sub" show "$pin:$patch" > "$tmp/upstream.patch"
  (cd "$tmp" && patch -s -F 0 -p1 < "$root/patches/smolmaxxing/llama-v1-port.diff")
  git -C "$tree" apply --index "$tmp/upstream.patch"
  for overlay in linux-cpu chunk-multiplier retain-file-cache; do
    git -C "$tree" apply --index "$root/patches/smolmaxxing/$overlay.patch"
  done
  python3 "$root/scripts/smolmaxxing/extract-includes.py" "$tree" "$tmp/includes"
  {
    printf 'Aiah runtime patch\nllama.cpp base: %s\nsmolmaxxing source: %s\n\n' "$base" "$pin"
    git -C "$root/$sub" show "$pin:LICENSE"
    printf '\n'
    cat "$tree/LICENSE" "$root/LICENSE"
    printf '\n'
    git -C "$tree" -c diff.algorithm=myers diff --cached --diff-filter=a --binary --full-index --no-ext-diff --no-renames --src-prefix=a/ --dst-prefix=b/ HEAD
  } > "$tmp/aiah.patch"
  if [[ $1 == generate ]]; then
    mkdir -p "$root/patches/smolmaxxing/includes"
    rsync -a --delete "$tmp/includes/" "$root/patches/smolmaxxing/includes/"
    cp "$tmp/aiah.patch" "$combined"
    git -C "$root/$sub" show "$pin:LICENSE" > "$root/patches/smolmaxxing/LICENSE-smolmaxxing"
  else
    diff -r "$tmp/includes" "$root/patches/smolmaxxing/includes"
    cmp "$tmp/aiah.patch" "$combined"
    git -C "$root/$sub" show "$pin:LICENSE" | cmp - "$root/patches/smolmaxxing/LICENSE-smolmaxxing"
  fi
  exit 0
fi

git -C "$tree" apply --index "$combined"
cp -R "$root/patches/smolmaxxing/includes/." "$tree/"
if [[ $1 == build ]]; then
  cmake -S "$tree" -B "$tree/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF
  cmake --build "$tree/build" --target llama-server --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
fi
