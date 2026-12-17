import { execFileSync } from 'node:child_process'
import { appendFileSync, readFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export interface ResolvedReleaseTarget {
  readonly tag: string
  readonly sha: string
  readonly cutRelease: boolean
}

export interface CreateReleaseSummary {
  readonly ok: boolean
  readonly dryRun: boolean
  readonly tag: string
  readonly repo: string
  readonly isPrerelease: boolean
  readonly plannedCommands: ReadonlyArray<readonly string[]>
}

function buildDryRunTarget(cwd: string): ResolvedReleaseTarget {
  const pkg = JSON.parse(
    readFileSync(path.join(cwd, 'package.json'), 'utf8'),
  ) as { version?: string }
  let headSha = ''
  try {
    headSha = execFileSync('git', ['rev-parse', 'HEAD'], {
      cwd,
      encoding: 'utf8',
    }).trim()
  } catch {
    headSha = ''
  }
  return { tag: `v${pkg.version ?? '0.0.0'}`, sha: headSha, cutRelease: false }
}

export function resolveReleaseTarget(
  env: NodeJS.ProcessEnv = process.env,
  cwd = REPO_ROOT,
  dryRun = false,
): ResolvedReleaseTarget {
  if (env.EVENT_NAME === 'workflow_dispatch') {
    const tag = env.INPUT_TAG?.trim() ?? ''
    if (!tag) {
      throw new Error('tag input is required for workflow_dispatch')
    }
    const sha = execFileSync('git', ['rev-parse', `${tag}^{commit}`], {
      cwd,
      encoding: 'utf8',
    }).trim()
    return { tag, sha, cutRelease: env.INPUT_RELEASE === 'true' }
  }
  const tag = env.REF_NAME?.trim() ?? ''
  const sha = env.GITHUB_SHA?.trim() ?? ''
  if (tag && sha) {
    return { tag, sha, cutRelease: true }
  }
  if (dryRun) {
    return buildDryRunTarget(cwd)
  }
  throw new Error('REF_NAME and GITHUB_SHA are required for tag pushes.')
}

export function createGitHubRelease(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
  options: {
    readonly dryRun?: boolean | undefined
    readonly quiet?: boolean | undefined
  } = {},
): CreateReleaseSummary {
  const pkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const version = (pkg.version ?? '').split('+')[0] ?? ''
  const tag = env.RELEASE_TAG || (options.dryRun ? `v${version}` : '')
  const repo = env.GITHUB_REPOSITORY || (options.dryRun ? 'aiahpkg/aiah' : '')
  if (!tag || !repo) {
    throw new Error('RELEASE_TAG and GITHUB_REPOSITORY are required.')
  }
  const isPrerelease = version.includes('-')
  const createArgs = [
    'release',
    'create',
    tag,
    '--repo',
    repo,
    '--verify-tag',
    '--draft',
    '--generate-notes',
    ...(isPrerelease ? ['--prerelease', '--latest=false'] : ['--latest']),
  ]
  const publishArgs = ['release', 'edit', tag, '--repo', repo, '--draft=false']
  const plannedCommands = [
    ['gh', ...createArgs],
    ['gh', ...publishArgs],
  ] as const
  if (!options.dryRun) {
    const stdio = options.quiet ? 'pipe' : 'inherit'
    execFileSync('gh', createArgs, { cwd: root, stdio })
    execFileSync('gh', publishArgs, { cwd: root, stdio })
  }
  return {
    ok: true,
    dryRun: Boolean(options.dryRun),
    tag,
    repo,
    isPrerelease,
    plannedCommands,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI helper for release-github.yml: resolve release tag/SHA target and publish GitHub releases.',
  help: [
    'Usage: node scripts/ci/release-github.mts <resolve-target|create-release> [--dry-run] [--json]',
    '',
    'Options:',
    '  --dry-run  Print planned release target/commands without mutating GitHub',
    '  --json     Emit machine-readable JSON output',
  ].join('\n'),
  category: 'release',
  tags: ['ci', 'release', 'github', 'tag'],
  examples: [
    'node scripts/ci/release-github.mts resolve-target --dry-run --json',
    'node scripts/ci/release-github.mts create-release --dry-run --json',
  ],
  json: 'native',
}

function main(): void {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { positionals, values } = parseArgs({
    args,
    options: {
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: true,
  })
  const sub = positionals[0]
  if (sub === 'resolve-target') {
    const target = resolveReleaseTarget(
      process.env,
      REPO_ROOT,
      values['dry-run'],
    )
    if (process.env.GITHUB_OUTPUT && !values['dry-run']) {
      appendFileSync(
        process.env.GITHUB_OUTPUT,
        `tag=${target.tag}\nsha=${target.sha}\ncut_release=${target.cutRelease}\n`,
      )
    }
    if (values.json) {
      process.stdout.write(
        `${JSON.stringify({ ok: true, dryRun: values['dry-run'], ...target }, null, 2)}\n`,
      )
      return
    }
    process.stdout.write(
      `Resolved release target ${target.tag} at ${target.sha} (cut_release=${target.cutRelease}).\n`,
    )
    return
  }
  if (sub === 'create-release') {
    const summary = createGitHubRelease(process.env, REPO_ROOT, {
      dryRun: values['dry-run'],
      quiet: values.json,
    })
    if (values.json) {
      process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`)
      return
    }
    if (summary.dryRun) {
      process.stdout.write(
        `Dry-run create-release plan for ${summary.tag} on ${summary.repo}:\n`,
      )
      for (const cmd of summary.plannedCommands) {
        process.stdout.write(`  ${cmd.join(' ')}\n`)
      }
    }
    return
  }
  throw new Error(
    `Unknown subcommand "${sub ?? ''}". Expected "resolve-target" or "create-release".`,
  )
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
