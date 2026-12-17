#!/usr/bin/env bash
set -euo pipefail

if [[ "${HAS_AMX_SILICON:-false}" != true ]]; then
  echo "::error::Runner lacks Intel AMX-INT8 CPUID flags (amx_tile, amx_int8). Dispatch with amx_runner pointing to a Sapphire/Emerald Rapids (c7i/r7i) KVM runner."
  exit 1
fi
if [[ ! -e /dev/kvm ]]; then
  echo "::error::/dev/kvm is required for live AMX-INT8 bare-metal verification."
  exit 1
fi
bash scripts/boot/metal/setup-kvm.sh --udev-only
if [[ "$AIAH_METAL_QUANT_PROFILE" == "q6_k" ]]; then
  node scripts/boot/metal/guest.mts fetch "$AMX_GUEST"
  cp -f "$AMX_ELF_DIR/aiah64.elf" "$AMX_ELF_DIR/aiah-metal.elf" "$AMX_GUEST/"
else
  echo "::notice::Opt-in A/B quant profile '$AIAH_METAL_QUANT_PROFILE' requested; production Q6_K pin files remain untouched."
  AIAH_AMX_MODEL_PATH="${AIAH_AMX_MODEL_PATH:-}"
  mkdir -p "$AMX_GUEST"
  if [[ -n "$AIAH_AMX_MODEL_PATH" ]]; then
    cp -f "$AMX_ELF_DIR/aiah64.elf" "$AMX_ELF_DIR/aiah-metal.elf" "$AMX_GUEST/"
    node -e '
      (async () => {
        const { stageFamilyGuest } = await import("./scripts/boot/metal/stage.mts");
        await stageFamilyGuest(process.env.AMX_GUEST, process.env.AIAH_AMX_MODEL_PATH, "qwen35", undefined, {
          quantProfile: process.env.AIAH_METAL_QUANT_PROFILE,
        });
      })().catch(err => { console.error(err); process.exit(1); });
    '
  else
    node scripts/boot/metal/guest.mts fetch-quant "$AMX_GUEST" --quant "$AIAH_METAL_QUANT_PROFILE"
    cp -f "$AMX_ELF_DIR/aiah64.elf" "$AMX_ELF_DIR/aiah-metal.elf" "$AMX_GUEST/"
  fi
fi
sudo runuser -u "$USER" -g kvm -- env AIAH_REQUIRE_KVM=true AIAH_METAL_VCPUS=4 AIAH_METAL_KVM_BIN="$AIAH_METAL_KVM_BIN" AIAH_METAL_MODEL_FAMILY="${AIAH_METAL_MODEL_FAMILY:-}" AIAH_METAL_REPACK_TILE4=1 AIAH_METAL_QUANT_PROFILE="${AIAH_METAL_QUANT_PROFILE:-q6_k}" AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-q6k}" GITHUB_STEP_SUMMARY="${GITHUB_STEP_SUMMARY:-}" RUNNER_TEMP="${RUNNER_TEMP:-}" "$(command -v node)" \
  scripts/boot/metal/guest.mts run "$AMX_GUEST" 248045,846,198,3710,369,220,17,478,220,17,30,248046,198,248045,74455,198,248068,271,248069,271 3 | tee "$RUNNER_TEMP/amx-metal.log"
if [[ "$AIAH_METAL_QUANT_PROFILE" == "q6_k" ]]; then
  diff -u <(printf '%s\n' 'token 760' 'token 4087' 'token 369') <(grep '^token ' "$RUNNER_TEMP/amx-metal.log")
fi
