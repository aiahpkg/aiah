#!/usr/bin/env bash
set -euo pipefail

set -euo pipefail
bash scripts/boot/tune-runner.sh || true
weights=$(AIAH_METAL_BUILD_RELEASE=true bash scripts/boot/weights-dir.sh "$RUNNER_TEMP" 2048 metal)
guest="$weights/metal"
model="$guest/model.gguf"
kvm_dir="$RUNNER_TEMP/aiah-kvm-bin"
oracle_dir="$RUNNER_TEMP/metal-oracle"
digest=$(sed -n '4p' scripts/smolmaxxing/model.pin)
model_size=$(sed -n '5p' scripts/smolmaxxing/model.pin)
mem_avail_kb=0
if [[ -r /proc/meminfo ]]; then
  while read -r _mk _mv _; do
    if [[ $_mk == MemAvailable: ]]; then
      mem_avail_kb=$_mv
      break
    fi
  done < /proc/meminfo
fi
prefix_dir="$RUNNER_TEMP/aiah-metal-prefix-cache"
prefix_slots_dir="$RUNNER_TEMP/aiah-metal-prefix-slots-cache"
prefix_runner_temp="$RUNNER_TEMP"
if [[ -d /dev/shm && -w /dev/shm ]]; then
  shm_avail_kb=''
  { read -r _; read -r _ _ _ shm_avail_kb _; } < <(df -Pk /dev/shm 2>/dev/null) || true
  if [[ -n ${shm_avail_kb:-} ]] && (( shm_avail_kb >= 524288 && mem_avail_kb * 1024 >= model_size + 3221225472 )); then
    prefix_dir="/dev/shm/aiah-metal-prefix-cache"
    prefix_slots_dir="/dev/shm/aiah-metal-prefix-slots-cache"
    if (( shm_avail_kb >= 1048576 )); then
      prefix_runner_temp="/dev/shm/aiah-prefix-tmp"
    fi
  fi
fi
tok_dir="$RUNNER_TEMP/tokenizer"
llama_libs_dir="$RUNNER_TEMP/llama-libs"
kvm_key="aiah-kvm-v1-$(cat scripts/boot/metal/aiah-kvm.c scripts/boot/metal/elf32-loader.h scripts/boot/metal/build/mtp-pack.c scripts/boot/metal/kernel/q6k_tile4.h scripts/boot/metal/kernel/q4_0_repack.h | sha256sum | awk '{print $1}')"
rt_key="aiah-rt-v2-$(sha256sum pnpm-lock.yaml | awk '{print $1}')"
oracle_key="metal-oracle-v1-$(cat scripts/smolmaxxing/model.pin scripts/smolmaxxing/images.pin scripts/boot/metal/check/index.mts | sha256sum | awk '{print $1}')"
tok_key="aiah-metal-tokenizer-v1-$(sha256sum scripts/smolmaxxing/runtime.sh patches/smolmaxxing/LICENSE-smolmaxxing scripts/boot/metal/build/tokenizer.mts scripts/boot/metal/tokenizer/CMakeLists.txt scripts/boot/metal/tokenizer/main.cpp | sha256sum | awk '{print $1}')"
llama_libs_sha=$( (sha256sum scripts/smolmaxxing/runtime.pin scripts/smolmaxxing/runtime.sh patches/smolmaxxing/aiah.patch patches/smolmaxxing/LICENSE-smolmaxxing scripts/boot/metal/tokenizer/CMakeLists.txt; find patches/smolmaxxing/includes -type f | LC_ALL=C sort | xargs sha256sum) | sha256sum | awk '{print $1}' )
llama_libs_key="aiah-llama-libs-v1-${llama_libs_sha}"
prefix_abi=''
_target_family="${AIAH_METAL_MODEL_FAMILY:-}"
if [[ -z $_target_family ]]; then
  _target_family='qwen35'
else
  _target_family=$(printf '%s' "$_target_family" | tr '[:upper:]' '[:lower:]')
fi
_profile_match=false
_id_re="^[[:space:]]*id:[[:space:]]*['\"]([^'\"]+)['\"]"
_abi_re="^[[:space:]]*prefixCacheAbi:[[:space:]]*['\"]([^'\"]+)['\"]"
if [[ -r scripts/boot/metal/serve/model-profile.mts ]]; then
  while IFS= read -r _pline; do
    if [[ $_pline =~ $_id_re ]]; then
      if [[ ${BASH_REMATCH[1]} == "$_target_family" ]]; then
        _profile_match=true
      else
        _profile_match=false
      fi
    elif [[ $_profile_match == false && $_pline == *architectures:* && ( $_pline == *"'$_target_family'"* || $_pline == *"\"$_target_family\""* ) ]]; then
      _profile_match=true
    elif [[ $_profile_match == true && $_pline =~ $_abi_re ]]; then
      prefix_abi=${BASH_REMATCH[1]}
      break
    fi
  done < scripts/boot/metal/serve/model-profile.mts
fi
if [[ -z $prefix_abi ]]; then
  prefix_abi=$(sed -nE "s/^(export[[:space:]]+const[[:space:]]+)?PREFIX_CACHE_ABI[[:space:]]*=[[:space:]]*['\"]([^'\"]+)['\"].*/\2/p" scripts/boot/metal/serve/constants.mts | head -n 1)
fi
abi_sha=$(printf '%s' "${prefix_abi:-unknown}" | sha256sum | awk '{print $1}')
prefix_digest="$digest"
if [[ "${AIAH_METAL_MTP_QUANT:-q6k}" != "q6k" ]]; then
  prefix_digest="${digest}-mtp-${AIAH_METAL_MTP_QUANT}"
fi
prefix_restore_key="metal-prefix-slot0-v6-${abi_sha}-${prefix_digest}-4096-"
prefix_key="${prefix_restore_key}${GITHUB_RUN_ID:-local}"
prefix_slots_restore_key="metal-prefix-slots-v6-${abi_sha}-${prefix_digest}-4096-"
prefix_slots_key="${prefix_slots_restore_key}${GITHUB_RUN_ID:-local}"
{
  echo "WEIGHTS_DIR=$weights"
  echo "GEMMA_GUEST=$guest"
  echo "AIAH_METAL_KVM_BIN=$kvm_dir/aiah-kvm"
  echo "AIAH_METAL_MTP_PACK_BIN=$kvm_dir/aiah-mtp-pack"
  echo "KVM_DIR=$kvm_dir"
  echo "KVM_KEY=$kvm_key"
  echo "ORACLE_DIR=$oracle_dir"
  echo "ORACLE_KEY=$oracle_key"
  echo "PREFIX_CACHE_DIR=$prefix_dir"
  echo "PREFIX_SLOTS_CACHE_DIR=$prefix_slots_dir"
  echo "PREFIX_RUNNER_TEMP=$prefix_runner_temp"
  echo "PREFIX_RESTORE_KEY=$prefix_restore_key"
  echo "PREFIX_KEY=$prefix_key"
  echo "PREFIX_SLOTS_RESTORE_KEY=$prefix_slots_restore_key"
  echo "PREFIX_SLOTS_KEY=$prefix_slots_key"
  echo "TOK_DIR=$tok_dir"
} >> "$GITHUB_ENV"

toolchain_ready="$RUNNER_TEMP/toolchain.ready"
kvm_ready="$RUNNER_TEMP/kvm.ready"
kvm_hit_file="$RUNNER_TEMP/kvm.hit"
kvm_restore_hit_file="$RUNNER_TEMP/kvm-restore.hit"
kvm_restore_ready="$RUNNER_TEMP/kvm-restore.ready"
rt_hit_file="$RUNNER_TEMP/rt.hit"
rt_restore_ready="$RUNNER_TEMP/rt.ready"
oracle_hit_file="$RUNNER_TEMP/oracle.hit"
oracle_restore_ready="$RUNNER_TEMP/oracle.ready"
tok_hit_file="$RUNNER_TEMP/tok.hit"
tok_restore_ready="$RUNNER_TEMP/tok.ready"
serve_bundle_sha=$( (LC_ALL=C ls -1 scripts/boot/metal/serve.mts scripts/boot/metal/serve/*.mts scripts/boot/metal/guest.mts scripts/boot/metal/stage.mts scripts/smolmaxxing/download-model.mts src/is-main-module.mts | xargs sha256sum) | sha256sum | awk '{print $1}' )
serve_bundle_key="aiah-metal-serve-v1-${serve_bundle_sha}"
serve_bundle_hit_file="$RUNNER_TEMP/serve-bundle.hit"
serve_bundle_ready="$RUNNER_TEMP/serve-bundle.ready"
rm -f "$toolchain_ready" "$kvm_ready" "$kvm_hit_file" "$kvm_restore_hit_file" "$kvm_restore_ready" "$rt_hit_file" "$rt_restore_ready" "$oracle_hit_file" "$oracle_restore_ready" "$tok_hit_file" "$tok_restore_ready" "$serve_bundle_hit_file" "$serve_bundle_ready"

# Restore all ext4-targeted caches concurrently in one Node process using
# real ext4 RUNNER_TEMP; each job touches its ready-file on completion.
(
  node scripts/boot/metal/restore-caches.mts \
    --job --key "$kvm_key" --path "$kvm_dir" --ensure-dir --hit-file "$kvm_restore_hit_file" --ready-file "$kvm_restore_ready" \
    --job --key "$rt_key" --path node_modules --hit-file "$rt_hit_file" --ready-file "$rt_restore_ready" \
    --job --key "$oracle_key" --path "$oracle_dir" --hit-file "$oracle_hit_file" --ready-file "$oracle_restore_ready" \
    --job --key "$tok_key" --path "$tok_dir" --hit-file "$tok_hit_file" --ready-file "$tok_restore_ready" \
    --job --key "$serve_bundle_key" --path dist --ensure-dir --hit-file "$serve_bundle_hit_file" --ready-file "$serve_bundle_ready" || true
) &
caches_restore_pid=$!

# 0. Build and cache dist/metal-serve.mjs in background on cache miss so
#    http-batch-live.mts and prepare-gemma skip ~150-180 ms Node TS stripping.
(
  while [[ ! -f $serve_bundle_ready ]] && kill -0 "$caches_restore_pid" 2>/dev/null; do
    sleep 0.01
  done
  serve_bundle_hit=$(cat "$serve_bundle_hit_file" 2>/dev/null || echo false)
  if [[ "${serve_bundle_hit:-false}" != "true" || ! -s dist/metal-serve.mjs ]]; then
    rd_ver=$(awk -F: '/^[[:space:]]*'\''?rolldown'\''?:/ { gsub(/[^0-9.]/, "", $2); if ($2 != "") { print $2; exit } }' pnpm-workspace.yaml)
    rd_tmp=$(mktemp -d)
    if npm install --prefix "$rd_tmp" --no-save --ignore-scripts --no-audit --no-fund "rolldown@${rd_ver:-latest}" >/dev/null 2>&1; then
      RD_TMP="$rd_tmp" node -e '
        (async () => {
          const { pathToFileURL } = require("node:url");
          const { join } = require("node:path");
          const { build } = await import(pathToFileURL(join(process.env.RD_TMP, "node_modules/rolldown/dist/index.mjs")).href);
          await build({
            input: "scripts/boot/metal/serve.mts",
            platform: "node",
            external: ["@sinclair/typebox"],
            treeshake: true,
            output: {
              dir: "dist",
              entryFileNames: "metal-serve.mjs",
              format: "esm",
              codeSplitting: false,
              minify: false,
              sourcemap: false,
            },
          });
        })().catch(err => { console.error(err); process.exit(1); });
      ' && chmod 0755 dist/metal-serve.mjs && node .vowen/scripts/cache/save.mts --key "$serve_bundle_key" --path dist || true
    fi
    rm -rf -- "$rd_tmp"
  fi
) &
serve_bundle_pid=$!

# 1. Verify preinstalled compiler toolchain (clang + GNU ld/objcopy are preinstalled on ubuntu-24.04).
(
  packages=()
  command -v gcc >/dev/null || packages+=(gcc)
  command -v clang >/dev/null || packages+=(clang)
  if (( ${#packages[@]} )); then
    sudo apt-get update -qq
    sudo apt-get install -y --no-install-recommends "${packages[@]}"
  fi
  : > "$toolchain_ready"
) &
toolchain_pid=$!

# 2. Configure udev (or compile aiah-kvm on cache miss).
(
  while [[ ! -f $kvm_restore_ready ]] && kill -0 "$caches_restore_pid" 2>/dev/null; do
    sleep 0.01
  done
  kvm_hit=$(cat "$kvm_restore_hit_file" 2>/dev/null || echo false)
  mkdir -p "$kvm_dir"
  if [[ "${kvm_hit:-false}" == "true" && -x "$kvm_dir/aiah-kvm" && -x "$kvm_dir/aiah-mtp-pack" ]]; then
    echo true > "$kvm_hit_file"
    : > "$kvm_ready"
    bash scripts/boot/metal/setup-kvm.sh --udev-only
  else
    echo false > "$kvm_hit_file"
    nice -n 19 bash scripts/boot/metal/setup-kvm.sh "$kvm_dir/aiah-kvm"
    : > "$kvm_ready"
  fi
) &
kvm_pid=$!

# 3. Install minimal runtime deps (aiah-rt-v2) on cache miss.
(
  while [[ ! -f $rt_restore_ready ]] && kill -0 "$caches_restore_pid" 2>/dev/null; do
    sleep 0.01
  done
  rt_hit=$(cat "$rt_hit_file" 2>/dev/null || echo false)
  if [[ "${rt_hit:-false}" != "true" || ! -d node_modules/@socketsecurity/lib ]]; then
    tb_ver=$(awk -F: '/@sinclair\/typebox:/ { gsub(/[^0-9.]/, "", $2); print $2; exit }' pnpm-workspace.yaml)
    sl_ver=$(awk -F: '/@socketsecurity\/lib:/ { gsub(/[^0-9.]/, "", $2); print $2; exit }' pnpm-workspace.yaml)
    rt_tmp=$(mktemp -d)
    npm install --prefix "$rt_tmp" --no-save --ignore-scripts --no-audit --no-fund \
      "@sinclair/typebox@${tb_ver:-0.34.52}" \
      "@socketsecurity/lib@${sl_ver:-7.1.0}"
    rm -rf node_modules
    mv "$rt_tmp/node_modules" node_modules
    rm -rf "$rt_tmp"
    node .vowen/scripts/cache/save.mts --key "$rt_key" --path node_modules || true
  fi
) &
rt_pid=$!

# 4. Build pinned native tokenizer helper inline only on cache miss.
#    When main.cpp changes (tok_key miss) but llama.cpp static libs are cached
#    under aiah-llama-libs-v1, compile and link ONLY main.cpp (~1.5s vs 126.4s).
(
  while [[ ! -f $tok_restore_ready ]] && kill -0 "$caches_restore_pid" 2>/dev/null; do
    sleep 0.01
  done
  tok_hit=$(cat "$tok_hit_file" 2>/dev/null || echo false)
  if [[ "${tok_hit:-false}" != "true" || ! -x "$tok_dir/aiah-metal-tokenizer" || ! -f "$tok_dir/LICENSE-llama" || ! -f "$tok_dir/LICENSE-smolmaxxing" ]]; then
    mkdir -p "$tok_dir"
    fast_built=false
    libs_out=$(mktemp)
    GITHUB_OUTPUT="$libs_out" node .vowen/scripts/cache/restore.mts --key "$llama_libs_key" --path "$llama_libs_dir" || true
    libs_hit=$(awk -F= '$1 == "cache-hit" { print $2 }' "$libs_out" | tail -n 1)
    rm -f "$libs_out"
    if [[ "${libs_hit:-false}" == "true" && -f "$llama_libs_dir/build-main.sh" && -f "$llama_libs_dir/LICENSE-llama" ]]; then
      if LLAMA_SRC="$llama_libs_dir/src" LLAMA_BUILD="$llama_libs_dir/build" MAIN_CPP="$PWD/scripts/boot/metal/tokenizer/main.cpp" OUT_BIN="$tok_dir/aiah-metal-tokenizer" bash "$llama_libs_dir/build-main.sh" && [[ -x "$tok_dir/aiah-metal-tokenizer" ]]; then
        cp "$llama_libs_dir/LICENSE-llama" "$tok_dir/LICENSE-llama"
        cp patches/smolmaxxing/LICENSE-smolmaxxing "$tok_dir/"
        fast_built=true
      fi
    fi
    if [[ "$fast_built" != "true" ]]; then
      llama_src="$RUNNER_TEMP/llama"
      llama_build="$RUNNER_TEMP/llama-build"
      rm -rf -- "$llama_src" "$llama_build" "$llama_libs_dir"
      bash scripts/smolmaxxing/runtime.sh prepare "$llama_src"
      llama_src=$(realpath "$llama_src")
      cmake -S "$PWD/scripts/boot/metal/tokenizer" -B "$llama_build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_CPP_SOURCE="$llama_src" \
        -DGGML_METAL=OFF -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF \
        -DCMAKE_EXE_LINKER_FLAGS=-static \
        -DGGML_BLAS=OFF -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF
      cmake --build "$llama_build" --target aiah-metal-tokenizer --parallel "$(nproc)"
      cp "$llama_build/bin/aiah-metal-tokenizer" "$tok_dir/aiah-metal-tokenizer"
      cp "$llama_src/LICENSE" "$tok_dir/LICENSE-llama"
      cp patches/smolmaxxing/LICENSE-smolmaxxing "$tok_dir/"
      # Stage reusable static libraries, headers, and exact compile/link commands.
      mkdir -p "$llama_libs_dir/src" "$llama_libs_dir/build"
      (cd "$llama_src" && find . \( -name '*.h' -o -name '*.hpp' -o -name '*.hh' -o -name '*.inc' \) -print0 | tar --null -T - -cf - | tar -xf - -C "$llama_libs_dir/src")
      (cd "$llama_build" && find . \( -name '*.a' -o -name '*.h' -o -name '*.hpp' \) -print0 | tar --null -T - -cf - | tar -xf - -C "$llama_libs_dir/build")
      cp "$llama_src/LICENSE" "$llama_libs_dir/LICENSE-llama"
      LLAMA_SRC_REAL="$llama_src" LLAMA_BUILD_REAL="$(realpath "$llama_build")" MAIN_CPP_REAL="$PWD/scripts/boot/metal/tokenizer/main.cpp" OUT_SCRIPT="$llama_libs_dir/build-main.sh" node -e '
        const { execFileSync } = require("node:child_process");
        const { writeFileSync } = require("node:fs");
        const src = process.env.LLAMA_SRC_REAL;
        const bld = process.env.LLAMA_BUILD_REAL;
        const mainCpp = process.env.MAIN_CPP_REAL;
        const cmds = execFileSync("ninja", ["-C", bld, "-t", "commands", "aiah-metal-tokenizer"], { encoding: "utf8" }).split(/\r?\n/).filter(Boolean);
        const compileCmd = cmds.find(c => c.includes(mainCpp) && c.includes(" -c "));
        const linkCmd = [...cmds].reverse().find(c => c.includes("bin/aiah-metal-tokenizer") && c.includes(" -o "));
        if (!compileCmd || !linkCmd) process.exit(1);
        const rewrite = s => s.replaceAll(src, "$LLAMA_SRC").replaceAll(bld, "$LLAMA_BUILD").replaceAll(mainCpp, "$MAIN_CPP").replaceAll("bin/aiah-metal-tokenizer", "$OUT_BIN");
        writeFileSync(process.env.OUT_SCRIPT, "#!/usr/bin/env bash\nset -euo pipefail\ncd \"$LLAMA_BUILD\"\nmkdir -p CMakeFiles/aiah-metal-tokenizer.dir \"$(dirname \"$OUT_BIN\")\"\n" + rewrite(compileCmd) + "\n" + rewrite(linkCmd) + "\n", { mode: 0o755 });
      ' || rm -f -- "$llama_libs_dir/build-main.sh"
      if [[ -f "$llama_libs_dir/build-main.sh" ]]; then
        (node .vowen/scripts/cache/save.mts --key "$llama_libs_key" --path "$llama_libs_dir" || true) &
        libs_save_pid=$!
      else
        libs_save_pid=''
      fi
      node .vowen/scripts/cache/save.mts --key "$tok_key" --path "$tok_dir" || true
      if [[ -n "$libs_save_pid" ]]; then wait "$libs_save_pid" || true; fi
      rm -rf -- "$llama_src" "$llama_build"
    else
      node .vowen/scripts/cache/save.mts --key "$tok_key" --path "$tok_dir" || true
    fi
    rm -rf -- "$llama_libs_dir"
  fi
) &
tok_pid=$!

# 5. Reuse verified pre-packed mtp.bin from GHCR Layer 2 when model.pin,
#    mtp.pin, mtp_quant, and mtp-pack.c (via kvm_hit) are all unchanged; otherwise repack.
prepacked_mtp_dir="$weights/prepacked-mtp"
prepacked_mtp_ready="$RUNNER_TEMP/prepacked-mtp.ready"
rm -f "$prepacked_mtp_ready" "$RUNNER_TEMP/mtp-layer2.json"
can_reuse_mtp=false
_publish_mtp_quant="${AIAH_METAL_MTP_QUANT:-q6k}"
if [[ -f scripts/smolmaxxing/mtp.pin && -f scripts/boot/metal/guest.pin && ${AIAH_METAL_FORCE_REPACK_MTP:-false} != true && $_publish_mtp_quant == q6k ]]; then
  read -ra guest_pin_cols < scripts/boot/metal/guest.pin || true
  mtp_pin_sha=$(sha256sum scripts/smolmaxxing/mtp.pin | awk '{print $1}')
  if (( ${#guest_pin_cols[@]} >= 6 )) && [[ "${guest_pin_cols[2]}" == "$digest" && "${guest_pin_cols[5]}" == "$mtp_pin_sha" ]]; then
    can_reuse_mtp=true
  fi
fi
mtp_reuse_pid=''
if [[ "$can_reuse_mtp" == "true" ]]; then
  (
    while [[ ! -f $kvm_restore_ready ]] && kill -0 "$caches_restore_pid" 2>/dev/null; do
      sleep 0.01
    done
    kvm_hit=$(cat "$kvm_restore_hit_file" 2>/dev/null || echo false)
    if [[ "${kvm_hit:-false}" == "true" ]]; then
      if AIAH_GHCR_TOKEN="${TOKEN:-}" node scripts/boot/metal/guest.mts fetch-mtp "$prepacked_mtp_dir"; then
        pin_ref="${guest_pin_cols[0]}"
        pin_repo="${pin_ref#ghcr.io/}"
        pin_repo="${pin_repo%@*}"
        target_repo="$(printf '%s' "${GITHUB_REPOSITORY_OWNER:-aiahpkg}" | tr '[:upper:]' '[:lower:]')/aiah-llama"
        if [[ "$pin_repo" == "$target_repo" ]]; then
          AIAH_GHCR_TOKEN="${TOKEN:-}" PIN_REF="$pin_ref" MTP_SHA="${guest_pin_cols[4]}" MTP_PIN_SHA="${guest_pin_cols[5]}" OUT_JSON="$RUNNER_TEMP/mtp-layer2.json" node -e '
            (async () => {
              const { writeFileSync } = require("node:fs");
              const ref = process.env.PIN_REF;
              const at = ref.indexOf("@");
              const repo = ref.slice("ghcr.io/".length, at);
              const digest = ref.slice(at + 1);
              const tokUrl = `https://ghcr.io/token?service=ghcr.io&scope=${encodeURIComponent(`repository:${repo}:pull`)}`;
              const ghcrToken = process.env.AIAH_GHCR_TOKEN;
              const actor = process.env.GITHUB_ACTOR || "token";
              let bearer = "";
              if (ghcrToken) {
                const r = await fetch(tokUrl, { headers: { Authorization: "Basic " + Buffer.from(`${actor}:${ghcrToken}`).toString("base64") } });
                if (r.ok) { const b = await r.json(); bearer = b.token || b.access_token || ""; }
              }
              if (!bearer) {
                const r = await fetch(tokUrl);
                if (!r.ok) process.exit(1);
                const b = await r.json();
                bearer = b.token || b.access_token || "";
              }
              const accept = "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.index.v1+json";
              const fetchManifest = async d => {
                const r = await fetch(`https://ghcr.io/v2/${repo}/manifests/${d}`, { headers: { Authorization: `Bearer ${bearer}`, Accept: accept } });
                if (!r.ok) process.exit(1);
                const m = await r.json();
                if (Array.isArray(m.manifests) && !Array.isArray(m.layers)) {
                  const match = m.manifests.find(x => x.platform?.os === "linux" && x.platform?.architecture === "amd64");
                  if (!match?.digest) process.exit(1);
                  return fetchManifest(match.digest);
                }
                return m;
              };
              const m = await fetchManifest(digest);
              const l2 = m.layers?.[2];
              if (!l2 || l2.mediaType !== "application/vnd.oci.image.layer.v1.tar" || !/^sha256:[0-9a-f]{64}$/.test(l2.digest) || !(l2.size > 0)) process.exit(1);
              writeFileSync(process.env.OUT_JSON, JSON.stringify({ digest: l2.digest, size: l2.size, mtpSha256: process.env.MTP_SHA, mtpPinSha256: process.env.MTP_PIN_SHA }) + "\n");
            })().catch(() => process.exit(1));
          ' || rm -f -- "$RUNNER_TEMP/mtp-layer2.json"
        fi
      else
        rm -rf -- "$prepacked_mtp_dir"
      fi
    fi
    : > "$prepacked_mtp_ready"
  ) &
  mtp_reuse_pid=$!
fi

# 6. Start model download immediately while compilation waits for toolchain.ready.
build_env=(
  "AIAH_METAL_PROVISION_READY_FILE=$toolchain_ready"
  "AIAH_METAL_MTP_PACK_BIN=$kvm_dir/aiah-mtp-pack"
  "AIAH_METAL_MTP_PACK_READY_FILE=$kvm_ready"
  "AIAH_METAL_MTP_QUANT=${AIAH_METAL_MTP_QUANT:-q6k}"
)
if [[ "$can_reuse_mtp" == "true" ]]; then
  build_env+=(
    "AIAH_METAL_PREPACKED_MTP_BIN=$prepacked_mtp_dir/mtp.bin"
    "AIAH_METAL_PREPACKED_MTP_READY_FILE=$prepacked_mtp_ready"
  )
fi
env "${build_env[@]}" node scripts/boot/metal/build/release.mts "$guest" &
build_pid=$!

while [[ ! -f $oracle_restore_ready ]] && kill -0 "$caches_restore_pid" 2>/dev/null; do
  sleep 0.01
done
oracle_hit=$(cat "$oracle_hit_file" 2>/dev/null || echo false)
if [[ "$oracle_hit" == "true" && -f "$oracle_dir/oracle.json" ]]; then
  echo "ORACLE_HIT=true" >> "$GITHUB_ENV"
  echo "Cached llama-server oracle hit ($oracle_key); skipping llama-server pull & startup."
else
  echo "ORACLE_HIT=false" >> "$GITHUB_ENV"
  runtime=$(awk '$1 == "runtime" {print $2}' scripts/smolmaxxing/images.pin)
  root="$RUNNER_TEMP/runtime"
  mkdir -p "$root"
  source scripts/boot/ghcr.sh
  ghcr_connect "$runtime"
  (
    cd "$root"
    digest_img=${runtime##*@}
    curl --retry 2 -fsS -H "Authorization: Bearer $auth" \
      -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json' \
      "$registry/manifests/$digest_img" -o manifest.json
    echo "${digest_img#sha256:}  manifest.json" | sha256sum -c -
    # The scratch runtime's first layer is the complete rootfs. The second adds license notices.
    layer=$(jq -er '.layers[0].digest | select(test("^sha256:[0-9a-f]{64}$"))' manifest.json)
    ghcr_extract_layer "$layer"
  )
  unset TOKEN auth
fi

wait "$caches_restore_pid" || true
if [[ -n "$mtp_reuse_pid" ]]; then wait "$mtp_reuse_pid" || true; fi
wait "$serve_bundle_pid" || true
wait "$toolchain_pid" "$kvm_pid" "$rt_pid" "$tok_pid" "$build_pid"
rm -rf -- "$prepacked_mtp_dir"
echo "KVM_HIT=$(cat "$kvm_hit_file" 2>/dev/null || echo false)" >> "$GITHUB_ENV"
if [[ "$can_reuse_mtp" == "true" && -s "$RUNNER_TEMP/mtp-layer2.json" ]]; then
  echo "CAN_REUSE_MTP=true" >> "$GITHUB_ENV"
else
  echo "CAN_REUSE_MTP=false" >> "$GITHUB_ENV"
fi

rm -f -- "$RUNNER_TEMP/direct.pid"
if [[ "$oracle_hit" != "true" || ! -f "$oracle_dir/oracle.json" ]]; then
  (
    cd "$RUNNER_TEMP/runtime"
    GLIBC_TUNABLES="${GLIBC_TUNABLES:-glibc.malloc.hugetlb=1}" \
    ./lib64/ld-linux-x86-64.so.2 --library-path ./lib/x86_64-linux-gnu ./usr/local/bin/llama-server \
      -m "$model" --host 127.0.0.1 --port 8402 -c 4096 --ubatch-size 128 -t "$(nproc)" -np 1 --jinja \
      --reasoning-budget 256 --no-warmup \
      >"$RUNNER_TEMP/direct.log" 2>&1 &
    echo "$!" > "$RUNNER_TEMP/direct.pid"
  )
fi
