import { spawnSync } from 'node:child_process'
import { cpSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { readdir, readFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'

const action = new URL(
  '../../../../.github/actions/prepare-gemma/action.yml',
  import.meta.url,
)
const prepare = new URL(
  '../../../../.github/actions/prepare-gemma/prepare.sh',
  import.meta.url,
)
const pullfrog = new URL(
  '../../../../.github/workflows/pullfrog.yml',
  import.meta.url,
)
const automation = new URL(
  '../../../../.github/workflows/automation-review.yml',
  import.meta.url,
)

describe('metal review runtime wiring', () => {
  it('keeps the action default on llama-server and owns guest cleanup', async () => {
    const [definition, script] = await Promise.all([
      readFile(action, 'utf8'),
      readFile(prepare, 'utf8'),
    ])

    expect(definition).toMatch(/runtime:[\s\S]*?default: 'llama-server'/)
    expect(definition).toMatch(/batch-concurrency:/)
    expect(definition).toMatch(/snapshot-cow:[\s\S]*?default: 'false'/)
    expect(definition).toMatch(/model-family:/)
    expect(script).toContain('INPUT_RUNTIME:-llama-server')
    expect(script).toContain('INPUT_BATCH_CONCURRENCY')
    expect(script).toContain('INPUT_SNAPSHOT_COW')
    expect(script).toContain(
      'metal-snap-v2-${_target_family}-${_snap_isa}-v${_snap_vcpus}',
    )
    expect(script).toContain('kernel/q4_0_repack.h')
    expect(script).toContain('kernel/q6k_tile4.h')
    expect(script).toContain('DOCKER_CONFIG="$metal_docker_config"')
    expect(script).toContain('--tokenizer-bin "$metal_bin"')
    expect(script).not.toContain('--helper-url')
    expect(script).toContain('--port 0')
    expect(script).toContain("log_line == 'metal-ready '*")
    expect(script).not.toContain('"$metal_endpoint/health"')
    expect(script).toContain('metal_prefix_sig_file=$prefix_sig_file')
    expect(script).toContain('STATE_metal_prefix_sig_file')
    expect(script).toContain('kill -- -"$STATE_metal_pid"')
    expect(script).toContain('STATE_metal_docker_config')
    expect(script).toContain('STATE_metal_weights')
    expect(script).toContain('metal_dir="$metal_weights/guest"')
    expect(script).toContain('prepare "$metal_dir" "$cached"')
    expect(script).toContain('fetch "$metal_dir"')
    expect(script).toContain('AIAH_NODE="$AIAH_NODE"')
    expect(script).toContain('AIAH_DOWNLOAD_WORKERS:-16')
    expect(script).toContain('AIAH_METAL_WEIGHTS_READY_FILE="$weights_ready"')
    expect(script).toContain(
      'nice -n 19 bash "$AIAH_ROOT/scripts/boot/metal/setup-kvm.sh" --compile-only "$metal_kvm"',
    )
    expect(script).toContain('--parallel-download')
    expect(script).not.toContain('if sudo -n true 2>/dev/null; then')
    expect(script).toContain('RUNNER_ENVIRONMENT:-} == github-hosted')
    expect(script).toContain('draft_reserve_mib=128')
    expect(script).toContain('metal-prefix-slot0-v6-')
    expect(script).toContain('metal-prefix-slots-v6-')
    expect(script).toContain('AIAH_METAL_PREFIX_SLOTS_CACHE_DIR=')
    expect(script).toContain('AIAH_METAL_PREFIX_SLOTS_READY_FILE=')
    expect(script).toContain('prefix-cache-slots.json')
    expect(script).toContain('AIAH_METAL_TOK_READY_FILE="$tok_ready_file"')
    expect(script).toContain('dist/metal-serve.mjs')
    expect(script).toContain('--vocab-cache')
    expect(script).toContain('scripts/boot/metal/serve/model-profile.mts')
    expect(script).toContain('mem_avail_kb * 1024 >= model_size + 3221225472')
    // Every sudo runuser invocation in prepare.sh must forward AIAH_METAL_MODEL_FAMILY,
    // AIAH_METAL_QUANT_PROFILE, and AIAH_METAL_MTP_QUANT.
    const prepareRunuserLines = script
      .split('\n')
      .filter(line => line.includes('sudo runuser'))
    expect(prepareRunuserLines.length).toBeGreaterThanOrEqual(2)
    for (const line of prepareRunuserLines) {
      expect(line).toContain(
        'AIAH_METAL_MODEL_FAMILY="${AIAH_METAL_MODEL_FAMILY:-}"',
      )
      expect(line).toContain(
        'AIAH_METAL_QUANT_PROFILE="${AIAH_METAL_QUANT_PROFILE:-}"',
      )
      expect(line).toContain('AIAH_METAL_MTP_QUANT="${AIAH_METAL_MTP_QUANT:-}"')
    }
    expect(script).toContain(
      'fetch-quant "$metal_dir" --quant "$_quant_profile"',
    )
    expect(script).toContain(
      'fetch-quant "$metal_dir" --quant "$_quant_profile" --model "$cached"',
    )
    expect(script).toContain('model.${_pin_quant}.pin')
    expect(script).toContain('_quant_has_pin=false')
    expect(script).toContain('if [[ $_quant_has_pin != true ||')
    expect(script).toContain('download-model.mts" "$tmp" --pin "$pin"')
    expect(script).toContain(
      'AIAH_WEIGHTS_MODEL_BYTES="$model_size" bash scripts/boot/weights-dir.sh',
    )
    expect(script).toContain(
      'prefix_abi="qwen35-4b-${_quant_profile}-prefix-v5"',
    )
    expect(script).toContain(
      'prefix_digest="${prefix_digest}-mtp-${_mtp_quant}"',
    )
    expect(script).toContain(
      'snap_key="metal-snap-v2-${_target_family}-${_snap_isa}-v${_snap_vcpus}-${_snap_repack}-${elf_sha}-${prefix_digest}-${context}"',
    )
    // RAM-slots prefix restore must launch AFTER fetch_pid completes (right before exit 0).
    const waitFetchIdx = script.indexOf('wait "$fetch_pid"')
    const slotsRestoreIdx = script.indexOf(
      '--key "$prefix_slots_key" --restore-key "$prefix_slots_restore_key"',
    )
    expect(waitFetchIdx).toBeGreaterThan(-1)
    expect(slotsRestoreIdx).toBeGreaterThan(waitFetchIdx)
  })

  it('gates private tmpfs on MemAvailable in weights-dir.sh and wires publish-metal speedups in gemma-boot.yml', async () => {
    const [weightsDir, gemmaBoot] = await Promise.all([
      readFile(
        new URL('../../../../scripts/boot/weights-dir.sh', import.meta.url),
        'utf8',
      ),
      readFile(
        new URL(
          '../../../../.github/workflows/gemma-boot.yml',
          import.meta.url,
        ),
        'utf8',
      ),
    ])

    const stepFiles = [
      'metal-check.sh',
      'prepare-metal.sh',
      'compare-tokens.sh',
      'verify-serve.sh',
      'publish-guest.sh',
      'prepare-moe.sh',
      'prepare-gemma4.sh',
      'amx-build.sh',
      'amx-verify.sh',
    ]
    const stepContents = await Promise.all(
      stepFiles.map(name =>
        readFile(
          new URL(
            `../../../../scripts/boot/metal/ci/steps/${name}`,
            import.meta.url,
          ),
          'utf8',
        ),
      ),
    )
    const stepByName = Object.fromEntries(
      stepFiles.map((name, i) => [name, stepContents[i]!]),
    )
    const gemmaBootCombined = [gemmaBoot, ...stepContents].join('\n')

    expect(weightsDir).toContain(
      'if [[ $mode == metal ]] && sudo -n true 2>/dev/null; then',
    )
    expect(weightsDir).toContain('has_private_tmpfs=true')
    expect(weightsDir).toContain(
      'if [[ $mode == metal && $dir == /dev/shm/* ]]; then',
    )
    expect(weightsDir).toContain('ln -s "$disk_dir" "$dir"')

    expect(gemmaBootCombined).toContain(
      'prefix_dir="/dev/shm/aiah-metal-prefix-cache"',
    )
    expect(gemmaBootCombined).toContain(
      'prefix_slots_dir="/dev/shm/aiah-metal-prefix-slots-cache"',
    )
    expect(gemmaBootCombined).toContain('metal-prefix-slot0-v6-')
    expect(gemmaBootCombined).toContain('metal-prefix-slots-v6-')
    expect(gemmaBootCombined).toContain(
      'PREFIX_SLOTS_CACHE_DIR=$prefix_slots_dir',
    )
    expect(gemmaBootCombined).toContain(
      'PREFIX_RUNNER_TEMP=$prefix_runner_temp',
    )
    expect(gemmaBootCombined).toContain(
      '--path "$PREFIX_CACHE_DIR" --parallel-download',
    )
    expect(gemmaBootCombined).toContain(
      '--path "$PREFIX_SLOTS_CACHE_DIR" --parallel-download',
    )
    expect(gemmaBootCombined).toContain('prefix-cache-slots.json')
    expect(gemmaBootCombined).toContain('aiah-metal-tok-v1-${tok_bin_sha}')
    expect(gemmaBootCombined).toContain('aiah-llama-libs-v1-${llama_libs_sha}')
    expect(gemmaBootCombined).toContain(
      'scripts/boot/metal/serve/model-profile.mts',
    )
    expect(gemmaBootCombined).toContain(
      'mem_avail_kb * 1024 >= model_size + 3221225472',
    )
    expect(gemmaBootCombined).toContain(
      'guest.mts fetch-mtp "$prepacked_mtp_dir"',
    )
    expect(gemmaBootCombined).toContain(
      'AIAH_METAL_PREPACKED_MTP_BIN=$prepacked_mtp_dir/mtp.bin',
    )
    expect(gemmaBootCombined).toContain('mtp-layer2.json')
    expect(gemmaBootCombined).toContain('stop_direct_oracle')
    expect(gemmaBootCombined).toContain('direct.pid')
    expect(gemmaBootCombined).not.toContain('actions/download-artifact')
    expect(gemmaBootCombined).toContain(
      '/actions/runs/$GITHUB_RUN_ID/artifacts',
    )
    // Every sudo runuser invocation across gemma-boot.yml and extracted step scripts must forward AIAH_METAL_MODEL_FAMILY.
    const workflowRunuserLines = gemmaBootCombined
      .split('\n')
      .filter(line => line.includes('sudo runuser'))
    expect(workflowRunuserLines.length).toBeGreaterThanOrEqual(4)
    for (const line of workflowRunuserLines) {
      expect(line).toContain(
        'AIAH_METAL_MODEL_FAMILY="${AIAH_METAL_MODEL_FAMILY:-}"',
      )
    }
    // llama_libs_sha key must exclude codec/main.cpp so main.cpp edits reuse cached llama.cpp libs.
    const llamaLibsLine = gemmaBootCombined
      .split('\n')
      .find(line => line.includes('llama_libs_sha='))
    expect(llamaLibsLine).toBeDefined()
    expect(llamaLibsLine).not.toContain('main.cpp')
    // fuzz-kvm-elf runs in Compare bare-metal tokens, off Prepare virtualization's critical path.
    const prepareIdx = gemmaBoot.indexOf(
      'Prepare virtualization, caches, release guest, and optional reference server',
    )
    const compareIdx = gemmaBoot.indexOf(
      'Compare bare-metal tokens with the pinned server',
    )
    const verifyIdx = gemmaBoot.indexOf(
      'Verify the standalone review and tool endpoints',
    )
    expect(prepareIdx).toBeGreaterThan(-1)
    expect(compareIdx).toBeGreaterThan(prepareIdx)
    expect(verifyIdx).toBeGreaterThan(compareIdx)
    expect(stepByName['prepare-metal.sh']).not.toContain('fuzz-kvm-elf')
    expect(stepByName['compare-tokens.sh']).toContain('fuzz-kvm-elf')
    // Item #6 + 3A/3B: optional AMX-INT8 target, opt-in quant_profile choice, and opt-in mtp_quant choice.
    expect(gemmaBoot).toContain(
      'options: [metal, review, publish-metal, moe, gemma4, amx]',
    )
    expect(gemmaBoot).toContain('options: [q6_k, q5_k_m, q4_k_m]')
    expect(gemmaBoot).toContain('options: [q6k, q4k_ffn, q4km, q4k]')
    expect(gemmaBoot).toContain('AIAH_METAL_MTP_QUANT:')
    expect(gemmaBootCombined).toContain('$_publish_mtp_quant == q6k')
    expect(gemmaBootCombined).toContain(
      'prefix_digest="${digest}-mtp-${AIAH_METAL_MTP_QUANT}"',
    )
    expect(gemmaBootCombined).toContain('guest.mts fetch-quant')
    expect(gemmaBoot).toContain('amx-check:')
    // Every Qwen3.5 sudo runuser invocation across gemma-boot.yml and step scripts must forward AIAH_METAL_MTP_QUANT.
    const gemmaBootLines = gemmaBootCombined.split('\n')
    const qwenRunuserLines = gemmaBootLines.filter((line, idx) => {
      if (!line.includes('sudo runuser')) {
        return false
      }
      const nextLine = gemmaBootLines[idx + 1] ?? ''
      return (
        !nextLine.includes('check/moe.mts') &&
        !nextLine.includes('check/gemma4.mts')
      )
    })
    expect(qwenRunuserLines.length).toBeGreaterThanOrEqual(7)
    for (const line of qwenRunuserLines) {
      expect(line).toContain('AIAH_METAL_MTP_QUANT=')
    }
    expect(gemmaBootCombined).toContain("grep -q 'tdpbusd'")
    expect(gemmaBootCombined).toContain("grep -q 'tileloadd'")
    expect(gemmaBootCombined).toContain('--repack-tile4')
  })

  it('pre-warms node24 at QD=8 via /proc and fetches public tarballs directly from codeload', async () => {
    const [gemmaBoot, prewarmScript] = await Promise.all([
      readFile(
        new URL(
          '../../../../.github/workflows/gemma-boot.yml',
          import.meta.url,
        ),
        'utf8',
      ),
      readFile(
        new URL(
          '../../../../scripts/boot/metal/ci/steps/prewarm-node.sh',
          import.meta.url,
        ),
        'utf8',
      ),
    ])
    expect(gemmaBoot).toContain(
      'bash scripts/boot/metal/ci/steps/prewarm-node.sh',
    )
    expect(prewarmScript).toContain('readlink -f "/proc/$p/exe"')
    expect(prewarmScript).toContain('Runner.Worker')
    expect(prewarmScript).toContain('dd if="$node24" of=/dev/null bs=4M')
    expect(prewarmScript).toContain(
      'iflag=fullblock </dev/null >/dev/null 2>&1 &',
    )
    expect(gemmaBoot).toContain(
      'https://codeload.github.com/$GITHUB_REPOSITORY/tar.gz/$GITHUB_SHA',
    )
    expect(gemmaBoot).toContain(
      'https://api.github.com/repos/$GITHUB_REPOSITORY/tarball/$GITHUB_SHA',
    )
  })

  it('defaults repair proposals to metal while keeping Pullfrog selectable', async () => {
    const repair = await readFile(
      new URL('../../../../.github/workflows/ship-repair.yml', import.meta.url),
      'utf8',
    )
    expect(repair).toContain('node scripts/pullfrog/context.mts >>')
    expect(repair).toContain("AIAH_LLAMA_NATIVE_TOOLS: 'true'")
    expect(repair).toMatch(/runtime:[\s\S]*?default: 'metal'/)
    expect(repair).toContain("REPAIR_RUNTIME: ${{ inputs.runtime || 'metal' }}")
    expect(repair).toContain('runtime: ${{ env.REPAIR_RUNTIME }}')
    expect(repair).toContain("if: env.REPAIR_RUNTIME == 'metal'")
    expect(repair).toContain("if: env.REPAIR_RUNTIME != 'metal'")
    expect(repair).toContain('node scripts/ship/repair/agent.mts')
    expect(repair).toContain('uses: ./.github/actions/pullfrog')
    expect(repair).toContain('timeout: 3m')
  })

  it('defaults pullfrog and automation workflows to metal when no runtime image is set', async () => {
    const [pullfrogWorkflow, automationWorkflow] = await Promise.all([
      readFile(pullfrog, 'utf8'),
      readFile(automation, 'utf8'),
    ])

    expect(pullfrogWorkflow).toMatch(/runtime:[\s\S]*?default: 'auto'/)
    expect(pullfrogWorkflow).toContain(
      "inputs.runtime != 'auto' && inputs.runtime",
    )
    expect(pullfrogWorkflow).toContain(
      "vars.AIAH_RUNTIME_IMAGE && 'llama-server' || 'metal'",
    )
    expect(pullfrogWorkflow).toContain(
      "batch-concurrency: ${{ inputs.review != '' && '4' || '' }}",
    )
    expect(pullfrogWorkflow).toContain("AIAH_METAL_BATCH_CONCURRENCY: '4'")
    expect(automationWorkflow).toMatch(/runtime:[\s\S]*?default: 'metal'/)
    expect(automationWorkflow).toContain("batch-concurrency: '4'")
    expect(automationWorkflow).toContain(
      "inputs.runtime || (vars.AIAH_RUNTIME_IMAGE && 'llama-server' || 'metal')",
    )
    // PR prose reviews moved to aiah-bot with clickable inline suggestions;
    // automation-review.yml owns only scheduled/manual dependency & maintenance runs.
    expect(automationWorkflow).not.toMatch(/^\s*pull_request:/m)
    expect(automationWorkflow).not.toContain(
      "KIND: ${{ github.event_name == 'pull_request'",
    )
    expect(automationWorkflow).toContain("cron: '17 8 * * 1'")
    expect(automationWorkflow).toContain('KIND: dependencies')
  })

  it('rejects full-GGUF Actions caching on hosted runners, missing cache credentials, and repo workflows', async () => {
    const repoRoot = fileURLToPath(new URL('../../../..', import.meta.url))
    const preparePath = fileURLToPath(prepare)
    const hosted = spawnSync('bash', [preparePath], {
      encoding: 'utf8',
      env: {
        ...process.env,
        AIAH_ROOT: repoRoot,
        AIAH_NODE: process.execPath,
        INPUT_CACHE: 'true',
        INPUT_RUNTIME: 'metal',
        RUNNER_ENVIRONMENT: 'github-hosted',
        ACTIONS_RUNTIME_TOKEN: 'token',
        ACTIONS_RESULTS_URL: 'https://example.invalid/',
      },
    })
    expect(hosted.status).not.toBe(0)
    expect(hosted.stderr).toContain('github-hosted')
    expect(hosted.stderr).toContain('aiah-gguf-v1')

    const depot = spawnSync('bash', [preparePath], {
      encoding: 'utf8',
      env: {
        ...process.env,
        AIAH_ROOT: repoRoot,
        AIAH_NODE: process.execPath,
        INPUT_CACHE: 'true',
        INPUT_RUNTIME: 'metal',
        RUNNER_ENVIRONMENT: 'self-hosted',
        RUNNER_NAME: 'depot-ubuntu-24.04-abc123',
        ACTIONS_RUNTIME_TOKEN: 'token',
        ACTIONS_RESULTS_URL: 'https://cache.depot.dev/',
      },
    })
    expect(depot.status).not.toBe(0)
    expect(depot.stderr).toContain('depot.dev')
    expect(depot.stderr).toContain('aiah-gguf-v1')

    const missingCreds = spawnSync('bash', [preparePath], {
      encoding: 'utf8',
      env: {
        ...process.env,
        AIAH_ROOT: repoRoot,
        AIAH_NODE: process.execPath,
        INPUT_CACHE: 'true',
        INPUT_RUNTIME: 'metal',
        RUNNER_ENVIRONMENT: 'self-hosted',
        ACTIONS_RUNTIME_TOKEN: '',
        ACTIONS_RESULTS_URL: '',
      },
    })
    expect(missingCreds.status).not.toBe(0)
    expect(missingCreds.stderr).toContain('cache runtime credentials')

    const prepareSyntax = spawnSync('bash', ['-n', preparePath], {
      encoding: 'utf8',
    })
    expect(prepareSyntax.status).toBe(0)

    const fakeRoot = mkdtempSync(join(tmpdir(), 'aiah-unpinned-quant-'))
    try {
      mkdirSync(join(fakeRoot, 'scripts', 'smolmaxxing'), { recursive: true })
      cpSync(
        join(repoRoot, 'scripts', 'smolmaxxing', 'model.pin'),
        join(fakeRoot, 'scripts', 'smolmaxxing', 'model.pin'),
      )
      const unpinnedQuantFallback = spawnSync('bash', [preparePath], {
        encoding: 'utf8',
        env: {
          ...process.env,
          AIAH_ROOT: fakeRoot,
          AIAH_NODE: process.execPath,
          INPUT_CACHE: 'false',
          INPUT_RUNTIME: 'metal',
          INPUT_SERVE: 'false',
          AIAH_METAL_QUANT_PROFILE: 'q5_k_m',
        },
      })
      expect(unpinnedQuantFallback.status).not.toBe(0)
      expect(unpinnedQuantFallback.stderr).toContain(
        'requires scripts/smolmaxxing/model.q5_k_m.pin',
      )
    } finally {
      rmSync(fakeRoot, { recursive: true, force: true })
    }

    const workflowsDir = new URL(
      '../../../../.github/workflows/',
      import.meta.url,
    )
    const files = (await readdir(workflowsDir)).filter(f => f.endsWith('.yml'))
    for (const file of files) {
      const content = await readFile(new URL(file, workflowsDir), 'utf8')
      if (content.includes('prepare-gemma')) {
        expect(
          content,
          `${file} must not enable GGUF Actions cache`,
        ).not.toMatch(/^\s*cache:\s*['"]?true['"]?\s*$/m)
      }
    }
  })

  it('wires inline sysctl, nodiscard, and apt runner tuning safely across CI', async () => {
    const tunePath = fileURLToPath(
      new URL('../../../../scripts/boot/tune-runner.sh', import.meta.url),
    )
    const [
      tuneScript,
      prepareScript,
      setupProject,
      setupProjectScript,
      gemmaBoot,
      gemmaBootStepsScript,
    ] = await Promise.all([
      readFile(tunePath, 'utf8'),
      readFile(prepare, 'utf8'),
      readFile(
        new URL(
          '../../../../.github/actions/setup-project/action.yml',
          import.meta.url,
        ),
        'utf8',
      ),
      readFile(
        new URL('../../../../scripts/ci/setup-project.mts', import.meta.url),
        'utf8',
      ),
      readFile(
        new URL(
          '../../../../.github/workflows/gemma-boot.yml',
          import.meta.url,
        ),
        'utf8',
      ),
      readFile(
        new URL('../../../../scripts/ci/gemma-boot-steps.mts', import.meta.url),
        'utf8',
      ),
    ])

    const syntax = spawnSync('bash', ['-n', tunePath], { encoding: 'utf8' })
    expect(syntax.status).toBe(0)

    expect(tuneScript).toContain('GITHUB_ACTIONS')
    expect(tuneScript).toContain('remount,nodiscard /')
    expect(tuneScript).toContain('vm.dirty_background_ratio=50')
    expect(tuneScript).toContain('vm.dirty_ratio=80')
    expect(tuneScript).toContain('vm.dirty_expire_centisecs=60000')
    expect(tuneScript).toContain('vm.dirty_writeback_centisecs=60000')
    expect(tuneScript).toContain('force-unsafe-io')
    expect(tuneScript).toContain('Acquire::Languages "none"')

    const noop = spawnSync('bash', [tunePath], {
      encoding: 'utf8',
      env: { ...process.env, GITHUB_ACTIONS: 'false' },
    })
    expect(noop.status).toBe(0)

    expect(prepareScript).toContain('scripts/boot/tune-runner.sh')
    expect(setupProject).toContain(
      'scripts/ci/setup-project.mts restore-caches',
    )
    expect(setupProjectScript).toContain('scripts/boot/tune-runner.sh')
    expect(gemmaBoot).toContain(
      'scripts/ci/gemma-boot-steps.mts check-amx-silicon',
    )
    expect(gemmaBootStepsScript).toContain('scripts/boot/tune-runner.sh')
  })
})
