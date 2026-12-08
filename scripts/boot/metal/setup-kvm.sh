#!/usr/bin/env bash
# Compile the native /dev/kvm VMM and/or configure /dev/kvm udev permissions.
# Usage:
#   setup-kvm.sh <out-bin>               # compile aiah-kvm and configure udev
#   setup-kvm.sh --compile-only <out-bin>
#   setup-kvm.sh --udev-only
set -euo pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd)
mode="all"
out=""

case "${1:-}" in
  --compile-only)
    mode="compile"
    out="${2:?missing output path}"
    ;;
  --udev-only)
    mode="udev"
    ;;
  "")
    echo "Usage: $0 [--compile-only <out> | --udev-only | <out>]" >&2
    exit 1
    ;;
  *)
    out="$1"
    ;;
esac

if [[ $mode == all || $mode == compile ]]; then
  kvm_cc_pid=''
  mtp_cc_pid=''
  mtp_out=''
  gcc -O2 -Wall -Wextra -pthread "$root/scripts/boot/metal/aiah-kvm.c" -o "$out" &
  kvm_cc_pid=$!
  if [[ -f "$root/scripts/boot/metal/build/mtp-pack.c" ]]; then
    mtp_out="$(dirname "$out")/aiah-mtp-pack"
    gcc -O3 -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror -pthread "$root/scripts/boot/metal/build/mtp-pack.c" -o "$mtp_out" -lm &
    mtp_cc_pid=$!
  fi
  cc_rc=0
  wait "$kvm_cc_pid" || cc_rc=$?
  if [[ -n $mtp_cc_pid ]]; then
    wait "$mtp_cc_pid" || cc_rc=$?
  fi
  if (( cc_rc != 0 )); then
    exit "$cc_rc"
  fi
  chmod 0755 "$out"
  if [[ -n $mtp_out ]]; then
    chmod 0755 "$mtp_out"
  fi
fi

if [[ $mode == udev ]]; then
  if [[ "$(stat -c '%G:%a' /dev/kvm 2>/dev/null || true)" == "kvm:660" ]]; then
    exit 0
  fi
  if [[ -e /dev/kvm ]]; then
    sudo sh -c 'chgrp kvm /dev/kvm && chmod 0660 /dev/kvm'
  fi
elif [[ $mode == all ]]; then
  if [[ "$(stat -c '%G:%a' /dev/kvm 2>/dev/null || true)" != "kvm:660" ]]; then
    sudo sh -c '
      install -d /run/udev/rules.d
      printf "%s\n" '\''KERNEL=="kvm", GROUP="kvm", MODE="0660"'\'' >/run/udev/rules.d/99-aiah-kvm.rules
      if [ -e /dev/kvm ]; then
        chgrp kvm /dev/kvm && chmod 0660 /dev/kvm
      fi
    '
  fi
fi
