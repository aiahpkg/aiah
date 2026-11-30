#!/usr/bin/env bash
# Invoke only during construction of a disposable CI runner.
set -euo pipefail
[[ ${1:-} == --disposable-runner && $(uname -s) == Linux ]] || {
  echo 'Usage: reclaim-linux.sh --disposable-runner (Linux only)' >&2; exit 2;
}
as_root=()
if (( EUID != 0 )); then as_root=(sudo -n); fi
free_bytes() { df -B1 --output=avail / | tail -1 | tr -d ' '; }
minimum=${AIAH_PREBAKE_MIN_FREE_GIB:-0}
[[ $minimum =~ ^[0-9]{1,5}$ ]] || { echo 'Expected an integer GiB target.' >&2; exit 2; }
target=$((10#$minimum * 1024 * 1024 * 1024))
before=$(free_bytes)
start=$SECONDS

# Unlink these known files directly. Globs stay in specific SDK directories.
shopt -s nullglob
sdk=/usr/local/lib/android/sdk
files=("$sdk"/platforms/*/android.jar "$sdk"/platforms/*/optional/*.jar
       "$sdk"/system-images/*/*/*/*.img /usr/share/dotnet/sdk/*/Roslyn/bincore/*.dll
       /usr/share/dotnet/sdk/*/FSharp/*.dll /usr/share/dotnet/sdk/*/*.dll
       /usr/share/dotnet/shared/Microsoft.NETCore.App/*/*.dll)
if (( ${#files[@]} )); then
  "${as_root[@]}" timeout -k 1s 2s rm -f -- "${files[@]}" || true
fi

remove_tree() {
  local path=$1 budget=$2
  [[ -d $path && ! -L $path ]] || return 0
  (( budget > 0 )) || return 0
  if ! "${as_root[@]}" timeout -k 1s "${budget}s" rm -rf --one-file-system -- "$path"; then
    echo "Stopped or skipped cleanup of $path" >&2
  fi
}
for path in "$sdk/ndk" "$sdk/build-tools" "$sdk/cmake" "$sdk/emulator"; do
  remaining=$((8 - SECONDS + start))
  (( remaining > 0 )) || break
  if (( remaining > 4 )); then remaining=4; fi
  remove_tree "$path" "$remaining"
done

# Browser provisioning requires more disk than a CPU-runtime build.
# Spend additional time only if a caller requested a floor and still needs it.
if (( target > 0 )); then
  for path in /usr/share/dotnet "$sdk" /opt/ghc; do
    (( $(free_bytes) < target )) || break
    remaining=$((25 - SECONDS + start))
    (( remaining > 0 )) || break
    if (( remaining > 8 )); then remaining=8; fi
    remove_tree "$path" "$remaining"
  done
fi
after=$(free_bytes)
printf 'Root filesystem free bytes: %s -> %s (net change %+d, %ds)\n' "$before" "$after" "$((after-before))" "$((SECONDS-start))"
