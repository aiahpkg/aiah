import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

export interface SetupBrewCheck {
  readonly id: string
  readonly ok: boolean
  readonly detail: string
}

export interface SetupBrewOptions {
  readonly repo?: string | undefined
  readonly tap?: string | undefined
  readonly environment?: string | undefined
  readonly apply?: boolean | undefined
  readonly dryRun?: boolean | undefined
  readonly root?: string | undefined
}

export interface SetupBrewReport {
  readonly ok: boolean
  readonly verdict: 'pass' | 'fail' | 'dry-run'
  readonly dryRun: boolean
  readonly apply: boolean
  readonly repo: string
  readonly tap: string
  readonly environment: string
  readonly appInstallUrl: string
  readonly checks: readonly SetupBrewCheck[]
  readonly plannedCommands: readonly string[]
  readonly errors: readonly string[]
}

export interface SetupBrewDeps {
  readonly runCmd?:
    | ((cmd: string, args: readonly string[], cwd: string) => string)
    | undefined
}

const REQUIRED_LOCAL_FILES = [
  '.github/workflows/publish-brew.yml',
  'scripts/build-sea.mts',
  'scripts/ci/publish-brew.mts',
  '.vowen/scripts/publish/brew.mts',
] as const

const APP_SECRET_NAMES = [
  'VOWEN_PR_APP_PRIVATE_KEY',
  'AIAH_PR_BOT_PRIVATE_KEY',
  'VOWEN_RELEASE_APP_PRIVATE_KEY',
  'AIAH_RELEASE_BOT_PRIVATE_KEY',
] as const

const APP_ID_NAMES = [
  'VOWEN_PR_CLIENT_ID',
  'AIAH_PR_BOT_APP_ID',
  'VOWEN_RELEASE_CLIENT_ID',
  'AIAH_RELEASE_BOT_APP_ID',
] as const

function defaultRunCmd(
  cmd: string,
  args: readonly string[],
  cwd: string,
): string {
  return execFileSync(cmd, [...args], {
    cwd,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 60_000,
  }).trim()
}

function checkLocalBrewFiles(root: string): SetupBrewCheck {
  const missing = REQUIRED_LOCAL_FILES.filter(
    rel => !existsSync(path.join(root, rel)),
  )
  return {
    id: 'local-files',
    ok: missing.length === 0,
    detail:
      missing.length === 0
        ? `All ${REQUIRED_LOCAL_FILES.length} Homebrew publish files exist.`
        : `Missing files: ${missing.join(', ')}`,
  }
}

function initTapReadme(
  tap: string,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): void {
  const readmeContent = Buffer.from(
    `# ${tap} Homebrew Tap\n\nOfficial Homebrew tap for [Aiah](https://github.com/aiahpkg/aiah).\n\n\`\`\`sh\nbrew install ${tap.split('/')[0]}/tap/aiah\n\`\`\`\n`,
    'utf8',
  ).toString('base64')
  runCmd(
    'gh',
    [
      'api',
      `repos/${tap}/contents/README.md`,
      '--method',
      'PUT',
      '-f',
      'message=chore: initialize tap repository',
      '-f',
      'branch=main',
      '-f',
      `content=${readmeContent}`,
    ],
    root,
  )
}

function checkTapRepository(
  tap: string,
  apply: boolean,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): SetupBrewCheck {
  try {
    const raw = runCmd(
      'gh',
      ['repo', 'view', tap, '--json', 'nameWithOwner,isEmpty,defaultBranchRef'],
      root,
    )
    const parsed = JSON.parse(raw || '{}') as {
      isEmpty?: unknown
      defaultBranchRef?: { name?: unknown } | null
    }
    const defaultBranch =
      parsed.defaultBranchRef && typeof parsed.defaultBranchRef === 'object'
        ? parsed.defaultBranchRef.name
        : undefined
    if (
      parsed.isEmpty === true ||
      (parsed.defaultBranchRef !== undefined &&
        (typeof defaultBranch !== 'string' || defaultBranch.length === 0))
    ) {
      if (apply) {
        initTapReadme(tap, runCmd, root)
        return {
          id: 'tap-repo',
          ok: true,
          detail: `Initialized empty Homebrew tap repository ${tap} on main.`,
        }
      }
      return {
        id: 'tap-repo',
        ok: false,
        detail: `Tap repository ${tap} is empty (no default branch yet); publish-brew mode=pr requires an initialized "main" branch (initialize ${tap} with a README or run initial publish with --mode push).`,
      }
    }
    return {
      id: 'tap-repo',
      ok: true,
      detail: `Homebrew tap repository ${tap} is accessible.`,
    }
  } catch {
    if (!apply) {
      return {
        id: 'tap-repo',
        ok: false,
        detail: `Tap repository ${tap} was not found or is inaccessible (re-run with --apply to create it).`,
      }
    }
    try {
      runCmd(
        'gh',
        [
          'repo',
          'create',
          tap,
          '--public',
          '--description',
          'Homebrew formulas for Aiah',
        ],
        root,
      )
      initTapReadme(tap, runCmd, root)
      return {
        id: 'tap-repo',
        ok: true,
        detail: `Created and initialized public Homebrew tap repository ${tap}.`,
      }
    } catch (error) {
      return {
        id: 'tap-repo',
        ok: false,
        detail: `Failed to create tap repository ${tap}: ${error instanceof Error ? error.message : String(error)}`,
      }
    }
  }
}

function checkGitHubEnvironment(
  repo: string,
  environment: string,
  apply: boolean,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): SetupBrewCheck {
  try {
    runCmd('gh', ['api', `repos/${repo}/environments/${environment}`], root)
    return {
      id: 'github-environment',
      ok: true,
      detail: `GitHub Actions environment "${environment}" exists in ${repo}.`,
    }
  } catch {
    if (!apply) {
      return {
        id: 'github-environment',
        ok: false,
        detail: `GitHub Actions environment "${environment}" is missing in ${repo} (re-run with --apply to create it).`,
      }
    }
    try {
      runCmd(
        'gh',
        ['api', `repos/${repo}/environments/${environment}`, '--method', 'PUT'],
        root,
      )
      return {
        id: 'github-environment',
        ok: true,
        detail: `Created GitHub Actions environment "${environment}" in ${repo}.`,
      }
    } catch (error) {
      return {
        id: 'github-environment',
        ok: false,
        detail: `Failed to create environment "${environment}": ${error instanceof Error ? error.message : String(error)}`,
      }
    }
  }
}

function parseNameList(raw: string): Set<string> {
  try {
    const items = JSON.parse(raw || '[]') as Array<{ name?: string }>
    return new Set(
      items
        .map(item => item.name)
        .filter((name): name is string => typeof name === 'string'),
    )
  } catch {
    return new Set()
  }
}

function tryListNames(
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  args: readonly string[],
  root: string,
): Set<string> {
  try {
    return parseNameList(runCmd('gh', args, root))
  } catch {
    return new Set()
  }
}

function checkAppCredentials(
  repo: string,
  environment: string,
  runCmd: (cmd: string, args: readonly string[], cwd: string) => string,
  root: string,
): SetupBrewCheck {
  try {
    const repoSecrets = parseNameList(
      runCmd('gh', ['secret', 'list', '--repo', repo, '--json', 'name'], root),
    )
    const repoVars = parseNameList(
      runCmd(
        'gh',
        ['variable', 'list', '--repo', repo, '--json', 'name'],
        root,
      ),
    )
    // Environment-scoped lookups may return 404 before --apply creates the environment.
    const envSecrets = tryListNames(
      runCmd,
      [
        'secret',
        'list',
        '--repo',
        repo,
        '--env',
        environment,
        '--json',
        'name',
      ],
      root,
    )
    const envVars = tryListNames(
      runCmd,
      [
        'variable',
        'list',
        '--repo',
        repo,
        '--env',
        environment,
        '--json',
        'name',
      ],
      root,
    )
    const allSecrets = new Set([...repoSecrets, ...envSecrets])
    const allIds = new Set([...allSecrets, ...repoVars, ...envVars])
    const hasKey = APP_SECRET_NAMES.some(name => allSecrets.has(name))
    const hasId = APP_ID_NAMES.some(name => allIds.has(name))
    if (hasKey && hasId) {
      return {
        id: 'app-credentials',
        ok: true,
        detail:
          'Found GitHub App ID and private key secrets/variables for tap publishing.',
      }
    }
    return {
      id: 'app-credentials',
      ok: false,
      detail: `Missing GitHub App credentials for publish-brew (need one of ${APP_ID_NAMES.join('/')} and one of ${APP_SECRET_NAMES.join('/')}; run \`pnpm run setup:actions\`).`,
    }
  } catch (error) {
    return {
      id: 'app-credentials',
      ok: false,
      detail: `Unable to inspect secrets/variables in ${repo}: ${error instanceof Error ? error.message : String(error)}`,
    }
  }
}

export function runSetupBrew(
  options: SetupBrewOptions = {},
  deps: SetupBrewDeps = {},
): SetupBrewReport {
  const root = options.root ?? REPO_ROOT
  const runCmd = deps.runCmd ?? defaultRunCmd
  const dryRun = Boolean(options.dryRun)
  const apply = Boolean(options.apply)
  const repo = options.repo ?? 'aiahpkg/aiah'
  const owner = repo.split('/')[0] ?? 'aiahpkg'
  const tap = options.tap ?? `${owner}/homebrew-tap`
  const environment = options.environment ?? 'publish-brew'
  const appInstallUrl = `https://github.com/organizations/${owner}/settings/installations`

  const localCheck = checkLocalBrewFiles(root)
  const plannedCommands = [
    `gh repo view ${tap} --json nameWithOwner,isEmpty,defaultBranchRef`,
    `gh api repos/${repo}/environments/${environment}`,
    `gh secret list --repo ${repo} --json name`,
    `gh variable list --repo ${repo} --json name`,
    ...(apply
      ? [
          `gh repo create ${tap} --public`,
          `gh api repos/${repo}/environments/${environment} --method PUT`,
        ]
      : []),
  ]

  if (dryRun) {
    return {
      ok: localCheck.ok,
      verdict: localCheck.ok ? 'dry-run' : 'fail',
      dryRun: true,
      apply,
      repo,
      tap,
      environment,
      appInstallUrl,
      checks: [localCheck],
      plannedCommands,
      errors: localCheck.ok ? [] : [localCheck.detail],
    }
  }

  const checks: SetupBrewCheck[] = [
    localCheck,
    checkTapRepository(tap, apply, runCmd, root),
    checkGitHubEnvironment(repo, environment, apply, runCmd, root),
    checkAppCredentials(repo, environment, runCmd, root),
  ]
  const errors = checks.filter(c => !c.ok).map(c => `[${c.id}] ${c.detail}`)
  return {
    ok: errors.length === 0,
    verdict: errors.length === 0 ? 'pass' : 'fail',
    dryRun: false,
    apply,
    repo,
    tap,
    environment,
    appInstallUrl,
    checks,
    plannedCommands,
    errors,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Verify or bootstrap Homebrew tap publishing prerequisites (local workflow/scripts, tap repo, publish-brew environment, and GitHub App credentials).',
  help: [
    'Usage: pnpm run setup:brew [--repo <owner/name>] [--tap <owner/homebrew-tap>] [--env <name>] [--apply] [--dry-run] [--json]',
    '',
    'Options:',
    '  --repo <owner/name>        Source GitHub repo (default: aiahpkg/aiah)',
    '  --tap <owner/homebrew-tap> Homebrew tap repository (default: <owner>/homebrew-tap)',
    '  --env <name>               GitHub Actions environment (default: publish-brew)',
    '  --apply                    Create missing tap repository or GitHub environment',
    '  --dry-run                  Validate local files and print planned GitHub checks without network calls',
    '  --json                     Emit machine-readable JSON report',
  ].join('\n'),
  category: 'setup',
  tags: ['setup', 'brew', 'homebrew', 'tap', 'release', 'environment'],
  examples: [
    'pnpm run setup:brew --dry-run --json',
    'pnpm run setup:brew --json',
    'pnpm run setup:brew --apply',
  ],
  npmScript: 'setup:brew',
  json: 'native',
  mutates: true,
}

function main(): number {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      repo: { type: 'string' },
      tap: { type: 'string' },
      env: { type: 'string' },
      apply: { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  const report = runSetupBrew({
    repo: values.repo,
    tap: values.tap,
    environment: values.env,
    apply: values.apply,
    dryRun: values['dry-run'],
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }

  process.stdout.write(
    `setup:brew ${report.verdict} (repo=${report.repo}, tap=${report.tap}, env=${report.environment})\n`,
  )
  process.stdout.write(`  appInstallUrl: ${report.appInstallUrl}\n`)
  for (const check of report.checks) {
    process.stdout.write(
      `  ${check.ok ? '✓' : '✗'} [${check.id}] ${check.detail}\n`,
    )
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
