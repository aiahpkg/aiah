import { execFileSync, spawnSync } from 'node:child_process'
import { chmodSync, cpSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export function runStaticAndShard1(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): void {
  const runPnpm = (args: readonly string[]) =>
    execFileSync('pnpm', [...args], { cwd: root, env, stdio: 'inherit' })

  runPnpm(['run', 'format:check'])
  runPnpm(['run', 'lint'])
  runPnpm(['run', 'typecheck'])
  runPnpm(['run', 'typecheck:scripts'])

  if (env.GITHUB_EVENT_NAME === 'pull_request' && env.GITHUB_BASE_REF) {
    const baseRef = env.GITHUB_BASE_REF
    execFileSync(
      'git',
      [
        'fetch',
        '--no-tags',
        'origin',
        `+refs/heads/${baseRef}:refs/remotes/origin/${baseRef}`,
      ],
      { cwd: root, env, stdio: 'inherit' },
    )
    runPnpm(['run', 'check:codify', '--', '--diff-base', `origin/${baseRef}`])
  } else {
    runPnpm(['run', 'check:codify'])
  }

  runPnpm(['run', 'scripts', '--', '--check', '--json'])
  runPnpm(['exec', 'vitest', 'run', '--shard=1/4'])
  runPnpm(['run', 'build'])
}

export function installAgentClients(
  bundle: 'v1' | 'v2',
  env: NodeJS.ProcessEnv = process.env,
): void {
  const runnerTemp = env.RUNNER_TEMP
  const workspace = env.GITHUB_WORKSPACE ?? REPO_ROOT
  if (!runnerTemp) {
    throw new Error('RUNNER_TEMP is required.')
  }
  const stage = mkdtempSync(path.join(os.tmpdir(), `aiah-agents-${bundle}-`))
  try {
    if (bundle === 'v1') {
      const opencodePkg = env.OPENCODE_V1_PKG ?? 'opencode-linux-x64@1.19.6'
      const claudePkg =
        env.CLAUDE_CODE_PKG ?? '@anthropic-ai/claude-code-linux-x64@2.1.330'
      const cacheKey =
        env.EXTRA_CACHE_KEY ??
        'aiah-agent-v1-claude-v1-opencode-1.19.6-claude-2.1.330'
      execFileSync(
        'npm',
        [
          'install',
          '--prefix',
          stage,
          '--ignore-scripts',
          '--no-audit',
          '--no-fund',
          opencodePkg,
          claudePkg,
        ],
        { cwd: runnerTemp, env, stdio: 'inherit' },
      )
      const destDir = path.join(runnerTemp, 'agent-clients-v1')
      mkdirSync(destDir, { recursive: true })
      const opencodeDest = path.join(destDir, 'opencode-v1')
      const claudeDest = path.join(destDir, 'claude')
      cpSync(
        path.join(stage, 'node_modules/opencode-linux-x64/bin/opencode'),
        opencodeDest,
        { dereference: true },
      )
      cpSync(
        path.join(
          stage,
          'node_modules/@anthropic-ai/claude-code-linux-x64/claude',
        ),
        claudeDest,
        { dereference: true },
      )
      chmodSync(opencodeDest, 0o755)
      chmodSync(claudeDest, 0o755)
      spawnSync(
        process.execPath,
        [
          path.join(workspace, '.vowen/scripts/cache/save.mts'),
          '--key',
          cacheKey,
          '--path',
          destDir,
        ],
        { cwd: runnerTemp, env, stdio: 'inherit' },
      )
      return
    }

    const opencodeV2Pkg = env.OPENCODE_V2_PKG ?? '@opencode/cli-linux-x64@2.3.2'
    const cacheKey = env.EXTRA_CACHE_KEY ?? 'aiah-agent-opencode-v1-2.3.2'
    execFileSync(
      'npm',
      [
        'install',
        '--prefix',
        stage,
        '--ignore-scripts',
        '--no-audit',
        '--no-fund',
        opencodeV2Pkg,
      ],
      { cwd: runnerTemp, env, stdio: 'inherit' },
    )
    const destDir = path.join(runnerTemp, 'agent-clients-v2')
    mkdirSync(destDir, { recursive: true })
    const destBin = path.join(destDir, 'opencode-v2')
    cpSync(
      path.join(stage, 'node_modules/@opencode/cli-linux-x64/bin/opencode'),
      destBin,
      { dereference: true },
    )
    chmodSync(destBin, 0o755)
    spawnSync(
      process.execPath,
      [
        path.join(workspace, '.vowen/scripts/cache/save.mts'),
        '--key',
        cacheKey,
        '--path',
        destDir,
      ],
      { cwd: runnerTemp, env, stdio: 'inherit' },
    )
  } finally {
    rmSync(stage, { recursive: true, force: true })
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI workflow helper for ci.yml: run static checks + shard 1/4 tests + build, or install cached pinned agent client binaries.',
  help: 'Usage: node scripts/ci/check-step.mts <static-and-shard1|install-agent-v1|install-agent-v2> [--dry-run] [--json]',
  category: 'check',
  tags: ['ci', 'check', 'shard', 'agent-clients'],
  json: 'native',
  mutates: true,
}

function main(): number {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const dryRun = args.includes('--dry-run')
  const json = args.includes('--json')
  const sub = args.find(arg => !arg.startsWith('-')) ?? 'static-and-shard1'
  if (dryRun) {
    const payload = { ok: true, dryRun: true, subcommand: sub }
    process.stdout.write(
      json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would run ci check-step subcommand: ${sub}\n`,
    )
    return 0
  }
  if (sub === 'static-and-shard1') {
    runStaticAndShard1()
    return 0
  }
  if (sub === 'install-agent-v1') {
    installAgentClients('v1')
    return 0
  }
  if (sub === 'install-agent-v2') {
    installAgentClients('v2')
    return 0
  }
  throw new Error(
    `Unknown ci check-step subcommand "${sub}". Expected static-and-shard1, install-agent-v1, or install-agent-v2.`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
