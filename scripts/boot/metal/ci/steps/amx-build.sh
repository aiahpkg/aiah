#!/usr/bin/env bash
set -euo pipefail

sudo apt-get update -qq
sudo apt-get install -y -qq clang lld llvm
AMX_ELF_DIR="$RUNNER_TEMP/amx-elf"
mkdir -p "$AMX_ELF_DIR"
echo "AMX_ELF_DIR=$AMX_ELF_DIR" >> "$GITHUB_ENV"
echo "AMX_GUEST=$WEIGHTS_DIR/amx-guest" >> "$GITHUB_ENV"
echo "AIAH_METAL_KVM_BIN=$RUNNER_TEMP/aiah-kvm" >> "$GITHUB_ENV"
bash scripts/boot/metal/setup-kvm.sh --compile-only "$RUNNER_TEMP/aiah-kvm"
AIAH_METAL_MODEL_FAMILY=qwen35 node -e 'import("./scripts/boot/metal/build/release.mts").then(m => m.buildGuest(process.argv[1], "qwen35"))' "$AMX_ELF_DIR"
llvm-objdump --triple=x86_64-none-elf -d "$AMX_ELF_DIR/aiah64.elf" > "$RUNNER_TEMP/amx-disasm.txt"
grep -q 'tdpbusd' "$RUNNER_TEMP/amx-disasm.txt"
grep -q 'tileloadd' "$RUNNER_TEMP/amx-disasm.txt"
echo "Verified AMX-INT8 instructions (tdpbusd, tileloadd) in aiah64.elf"
