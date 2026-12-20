import { execFileSync } from 'node:child_process'
import { appendFileSync, existsSync, readdirSync, readFileSync } from 'node:fs'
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
  readonly assets: readonly string[]
  readonly plannedCommands: ReadonlyArray<readonly string[]>
}

export function collectReleaseAssets(assetsDir: string | undefined): string[] {
  if (!assetsDir || !existsSync(assetsDir)) {
    return []
  }
  const files: string[] = []
  const walk = (dir: string): void => {
    for (const entry of readdirSync(dir, { withFileTypes: true }).toSorted(
      (a, b) => a.name.localeCompare(b.name),
    )) {
      const full = path.join(dir, entry.name)
      if (entry.isDirectory()) {
        walk(full)
      } else if (entry.isFile()) {
        files.push(full)
      }
    }
  }
  walk(assetsDir)
  return files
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

function resolveReleaseAssets(env: NodeJS.ProcessEnv, root: string): string[] {
  const assetsDir = env.RELEASE_ASSETS_DIR
    ? path.resolve(root, env.RELEASE_ASSETS_DIR)
    : undefined
  return collectReleaseAssets(assetsDir)
}

function resolveReleaseMeta(
  env: NodeJS.ProcessEnv,
  root: string,
  dryRun: boolean,
): {
  readonly tag: string
  readonly repo: string
  readonly isPrerelease: boolean
  readonly assets: string[]
} {
  const pkg = JSON.parse(
    readFileSync(path.join(root, 'package.json'), 'utf8'),
  ) as { version?: string }
  const pkgVersion = (pkg.version ?? '').split('+')[0] ?? ''
  const tag = env.RELEASE_TAG || (dryRun ? `v${pkgVersion}` : '')
  const repo = env.GITHUB_REPOSITORY || (dryRun ? 'aiahpkg/aiah' : '')
  if (!tag || !repo) {
    throw new Error('RELEASE_TAG and GITHUB_REPOSITORY are required.')
  }
  const assets = resolveReleaseAssets(env, root)
  if (env.RELEASE_ASSETS_DIR && !dryRun && assets.length === 0) {
    throw new Error(
      `RELEASE_ASSETS_DIR="${env.RELEASE_ASSETS_DIR}" contained no binary assets; refusing to publish an asset-less immutable release.`,
    )
  }
  const tagVersion = (tag.replace(/^v/, '').split('+')[0] ?? '') || pkgVersion
  return { tag, repo, isPrerelease: tagVersion.includes('-'), assets }
}

export function createGitHubRelease(
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
  options: {
    readonly dryRun?: boolean | undefined
    readonly quiet?: boolean | undefined
  } = {},
): CreateReleaseSummary {
  const dryRun = Boolean(options.dryRun)
  const { tag, repo, isPrerelease, assets } = resolveReleaseMeta(
    env,
    root,
    dryRun,
  )
  const createArgs = [
    'release',
    'create',
    tag,
    ...assets,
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
    assets,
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
  mutates: true,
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
  if (!sub && values['dry-run']) {
    const payload = {
      ok: true,
      dryRun: true,
      subcommands: ['resolve-target', 'create-release'],
    }
    process.stdout.write(
      values.json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : 'Dry-run release-github CI helper (subcommands: resolve-target, create-release).\n',
    )
    return
  }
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
