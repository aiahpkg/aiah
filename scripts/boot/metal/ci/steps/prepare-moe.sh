#!/usr/bin/env bash
set -euo pipefail

set -euo pipefail
bash scripts/boot/tune-runner.sh || true
weights=$(AIAH_METAL_DISABLE_DRAFT=true AIAH_WEIGHTS_MODEL_BYTES=6442450944 bash scripts/boot/weights-dir.sh "$RUNNER_TEMP" 4096 metal)
moe_guest="$weights/moe"
mkdir -p "$moe_guest"
kvm_dir="$RUNNER_TEMP/aiah-kvm-bin"
kvm_key="aiah-kvm-v1-$(cat scripts/boot/metal/aiah-kvm.c scripts/boot/metal/elf32-loader.h scripts/boot/metal/build/mtp-pack.c scripts/boot/metal/kernel/q6k_tile4.h scripts/boot/metal/kernel/q4_0_repack.h | sha256sum | awk '{print $1}')"
kvm_hit_file="$RUNNER_TEMP/moe-kvm.hit"
kvm_ready="$RUNNER_TEMP/moe-kvm.ready"
rm -f "$kvm_hit_file" "$kvm_ready"
{
  echo "WEIGHTS_DIR=$weights"
  echo "MOE_GUEST=$moe_guest"
  echo "AIAH_METAL_KVM_BIN=$kvm_dir/aiah-kvm"
} >> "$GITHUB_ENV"

# 1. Restore or build aiah-kvm and configure /dev/kvm permissions.
(
  node scripts/boot/metal/restore-caches.mts \
    --job --key "$kvm_key" --path "$kvm_dir" --ensure-dir --hit-file "$kvm_hit_file" --ready-file "$kvm_ready" || true
  kvm_hit=$(cat "$kvm_hit_file" 2>/dev/null || echo false)
  mkdir -p "$kvm_dir"
  if [[ "${kvm_hit:-false}" == "true" && -x "$kvm_dir/aiah-kvm" ]]; then
    bash scripts/boot/metal/setup-kvm.sh --udev-only
  else
    nice -n 19 bash scripts/boot/metal/setup-kvm.sh "$kvm_dir/aiah-kvm"
    node .vowen/scripts/cache/save.mts --key "$kvm_key" --path "$kvm_dir" || true
  fi
) &
kvm_pid=$!

# 2. Verify clang toolchain and compile AIAH_MODEL_MOE guest ELF.
(
  packages=()
  command -v gcc >/dev/null || packages+=(gcc)
  command -v clang >/dev/null || packages+=(clang)
  if (( ${#packages[@]} )); then
    sudo apt-get update -qq
    sudo apt-get install -y --no-install-recommends "${packages[@]}"
  fi
  node -e 'import("./scripts/boot/metal/build/release.mts").then(m => m.buildGuest(process.argv[1], "moe"))' "$moe_guest"
) &
elf_pid=$!

# 3. Extract pinned llama-server runtime from GHCR for 0-ULP reference parity.
(
  runtime=$(awk '$1 == "runtime" {print $2}' scripts/smolmaxxing/images.pin)
  root="$RUNNER_TEMP/runtime"
  mkdir -p "$root"
  source scripts/boot/ghcr.sh
  ghcr_connect "$runtime"
  cd "$root"
  digest_img=${runtime##*@}
  curl --retry 2 -fsS -H "Authorization: Bearer $auth" \
    -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json' \
    "$registry/manifests/$digest_img" -o manifest.json
  echo "${digest_img#sha256:}  manifest.json" | sha256sum -c -
  layer=$(jq -er '.layers[0].digest | select(test("^sha256:[0-9a-f]{64}$"))' manifest.json)
  ghcr_extract_layer "$layer"
) &
runtime_pid=$!

# 4. Resolve and parallel-range download a real OLMoE-1B-7B GGUF (Q4_0 / Q4_K_S / Q6_K; zero Q5_K).
MOE_OUT_PATH="$moe_guest/model.gguf" node -e '
  (async () => {
    const { open, rename, rm } = require("node:fs/promises");
    const outPath = process.env.MOE_OUT_PATH;
    const tmpPath = outPath + ".part";
    const repos = [
      "allenai/OLMoE-1B-7B-0125-Instruct-GGUF",
      "bartowski/OLMoE-1B-7B-0924-Instruct-GGUF",
      "QuantFactory/OLMoE-1B-7B-0924-Instruct-GGUF",
    ];
    const prefs = [
      /q4_0\.gguf$/i,
      /q4_k_s\.gguf$/i,
      /q6_k\.gguf$/i,
      /q8_0\.gguf$/i,
    ];
    const maxBytes = 8 * 1024 ** 3;
    let chosen = null;
    for (const repo of repos) {
      try {
        const r = await fetch(`https://huggingface.co/api/models/${repo}/tree/main`, {
          signal: AbortSignal.timeout(20000),
        });
        if (!r.ok) continue;
        const entries = await r.json();
        if (!Array.isArray(entries)) continue;
        const files = entries.filter(e =>
          e && e.type === "file" && typeof e.path === "string" &&
          e.path.toLowerCase().endsWith(".gguf") &&
          !e.path.includes("/") &&
          !/-\d{5}-of-\d{5}\.gguf$/i.test(e.path) &&
          typeof e.size === "number" && e.size > 0 && e.size <= maxBytes
        );
        for (const re of prefs) {
          const hit = files.find(f => re.test(f.path));
          if (hit) {
            chosen = {
              repo,
              path: hit.path,
              size: hit.size,
              url: `https://huggingface.co/${repo}/resolve/main/${encodeURIComponent(hit.path)}`,
            };
            break;
          }
        }
        if (chosen) break;
      } catch {}
    }
    if (!chosen) {
      throw new Error("Could not resolve a compatible OLMoE-1B-7B GGUF (Q4_0/Q4_K_S/Q6_K/Q8_0) from HuggingFace");
    }
    console.log(`Resolved OLMoE GGUF: ${chosen.repo}/${chosen.path} (${(chosen.size / 1024 ** 3).toFixed(2)} GiB)`);
    let directUrl = chosen.url;
    try {
      const head = await fetch(chosen.url, { method: "HEAD", redirect: "follow", signal: AbortSignal.timeout(20000) });
      if (head.ok && head.url && /^https?:\/\//.test(head.url)) directUrl = head.url;
    } catch {}
    const chunkSize = 32 * 1024 * 1024;
    const jobs = [];
    for (let off = 0; off < chosen.size; off += chunkSize) {
      const end = Math.min(chosen.size - 1, off + chunkSize - 1);
      jobs.push({ start: off, end });
    }
    const fh = await open(tmpPath, "w+", 0o600);
    try {
      await fh.truncate(chosen.size);
      let nextIdx = 0;
      const workerCount = Math.min(12, jobs.length);
      const runWorker = async () => {
        for (;;) {
          const idx = nextIdx++;
          if (idx >= jobs.length) return;
          const job = jobs[idx];
          const expectedLen = job.end - job.start + 1;
          let activeUrl = directUrl;
          let buf = null;
          for (let attempt = 0; attempt < 4; attempt++) {
            try {
              const res = await fetch(activeUrl, {
                headers: { Range: `bytes=${job.start}-${job.end}` },
                signal: AbortSignal.timeout(60000),
              });
              if ((res.status === 400 || res.status === 403) && activeUrl !== chosen.url) {
                await res.body?.cancel();
                activeUrl = chosen.url;
                continue;
              }
              if (res.status !== 206) {
                await res.body?.cancel();
                throw new Error(`HTTP ${res.status}`);
              }
              const data = Buffer.from(await res.arrayBuffer());
              if (data.length !== expectedLen) {
                throw new Error(`Short chunk ${data.length} != ${expectedLen}`);
              }
              buf = data;
              break;
            } catch (err) {
              if (attempt === 3) throw err;
              await new Promise(r => setTimeout(r, 500 * 2 ** attempt));
            }
          }
          let written = 0;
          while (written < buf.length) {
            const w = await fh.write(buf, written, buf.length - written, job.start + written);
            if (w.bytesWritten <= 0) throw new Error("Short write staging OLMoE GGUF");
            written += w.bytesWritten;
          }
        }
      };
      await Promise.all(Array.from({ length: workerCount }, runWorker));
    } catch (err) {
      await fh.close().catch(() => {});
      await rm(tmpPath, { force: true }).catch(() => {});
      throw err;
    }
    await fh.close();
    await rename(tmpPath, outPath);
    console.log(`Downloaded OLMoE GGUF to ${outPath}`);
  })().catch(err => {
    console.error(err);
    process.exit(1);
  });
' &
dl_pid=$!

wait "$kvm_pid" "$elf_pid" "$runtime_pid" "$dl_pid"
