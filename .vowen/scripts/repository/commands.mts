import {
  scopedFiles,
  toolCommands,
  parseScope,
  type FileTool,
} from './scope.mts'
import { releaseChecks } from './checks.mts'
import { runDeoptCheck } from './deopt.mts'
import { scriptAliasProblems } from './aliases.mts'
import { runDocsCheck } from './docs.mts'
import { runLockstepCheck } from './lockstep.mts'
import { runLockstepReport } from './lockstep-report.mts'
import { runUpdateStages, type UpdateStage } from './update.mts'
import { spawnSync } from 'node:child_process'
import { globSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { basename, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export const SCRIPT_META = {
  describe:
    'Run Vowen-managed repository commands (check, fix, format, format:check, lint, lint:fix, typecheck, typecheck:scripts, test, fuzz, coverage, update, check:publish, check:release).',
  help: [
    'Usage: node .vowen/scripts/repository/commands.mts <task> [options]',
    '',
    'Tasks: check, fix, format, format:check, lint, lint:fix, typecheck, typecheck:scripts, test, fuzz, coverage, update, check:publish, check:release',
    'Options:',
    '  --dry-run   Preview mutating tasks (fix, format, lint:fix, update) without modifying files',
    '  --json      Emit structured JSON { ok, task, verdict, errors, ... } output',
    '  --describe  Print script description',
    '  -h, --help  Show usage',
  ].join('\n'),
  category: 'vowen',
  tags: [
    'vowen',
    'commands',
    'check',
    'lint',
    'format',
    'typecheck',
    'test',
    'update',
  ],
  json: 'native',
  mutates: false,
} as const

function readLocalVersion(root: string): string {
  try {
    const pkg = JSON.parse(
      readFileSync(resolve(root, 'package.json'), 'utf8'),
    ) as {
      version?: unknown
    }
    return typeof pkg.version === 'string' && pkg.version
      ? pkg.version
      : '0.0.0'
  } catch {
    return '0.0.0'
  }
}

function handleCommandMetaArgs(args: readonly string[], root: string): boolean {
  const normalized = args[0] === '--' ? args.slice(1) : args
  const doubleDash = normalized.indexOf('--')
  const control = doubleDash >= 0 ? normalized.slice(0, doubleDash) : normalized
  const wantsDescribe = control.includes('--describe')
  const wantsHelp = control.includes('-h') || control.includes('--help')
  if (!wantsDescribe && !wantsHelp) {
    return false
  }
  const json = control.includes('--json')
  const payload = {
    name: basename(fileURLToPath(import.meta.url)),
    version: readLocalVersion(root),
    description: SCRIPT_META.describe,
    category: SCRIPT_META.category,
    tags: [...SCRIPT_META.tags],
    help: SCRIPT_META.help,
    json: SCRIPT_META.json,
  }
  if (wantsDescribe) {
    process.stdout.write(
      `${json ? JSON.stringify(payload) : SCRIPT_META.describe}\n`,
    )
    return true
  }
  process.stdout.write(
    `${json ? JSON.stringify(payload) : `${SCRIPT_META.describe}\n\n${SCRIPT_META.help}`}\n`,
  )
  return true
}

export type Recipe = string[][]
export interface CommandConfig {
  updateStages?: UpdateStage[]
  fileTools?: { lint: FileTool[]; format: FileTool[] }
  tasks: Record<string, Recipe>
  testPatterns: string[]
  fuzzPatterns: string[]
}

export function packageManagerCommand(
  args: string[],
  env = process.env,
): string[] {
  const entry = env.npm_execpath
  if (entry && /\.[cm]?js$/i.test(entry)) {
    return [process.execPath, entry, ...args]
  }
  return [entry || 'pnpm', ...args]
}

export function discoverTests(
  root: string,
  patterns: string[],
  label: string,
): string[] {
  const files = [
    ...globSync(patterns, {
      cwd: root,
      exclude: ['node_modules/**', 'dist/**', '.git/**'],
    }),
  ].toSorted()
  if (!files.length) {
    throw new Error(
      `No ${label} tests found. Add tests matching ${patterns.join(', ')} or configure .config/repository-commands.json.`,
    )
  }
  return files
}

interface CapturedExecution {
  readonly code: number
  readonly stdout: string
  readonly stderr: string
}

function extractWrapperFlags(args: readonly string[]): {
  json: boolean
  dryRun: boolean
  rest: string[]
} {
  const normalized = args[0] === '--' ? args.slice(1) : [...args]
  let json = false
  let dryRun = false
  const rest: string[] = []
  let passthrough = false
  for (const arg of normalized) {
    if (passthrough) {
      rest.push(arg)
      continue
    }
    if (arg === '--') {
      passthrough = true
      rest.push(arg)
      continue
    }
    if (arg === '--json') {
      json = true
      continue
    }
    if (arg === '--dry-run') {
      dryRun = true
      continue
    }
    rest.push(arg)
  }
  return { json, dryRun, rest }
}

function executeCaptured(command: string[], root: string): CapturedExecution {
  const result = spawnSync(command[0]!, command.slice(1), {
    cwd: root,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
  })
  if (result.error) {
    throw new Error(
      `Cannot run ${command[0]}. Install the pinned repository tools with pnpm install.`,
      { cause: result.error },
    )
  }
  return {
    code: result.status ?? 1,
    stdout: result.stdout ?? '',
    stderr: result.stderr ?? '',
  }
}

function extractErrorsFromCaptured(
  captured: CapturedExecution,
  fallbackLabel: string,
): string[] {
  if (captured.code === 0) {
    return []
  }
  const combined = `${captured.stderr}\n${captured.stdout}`
    .split('\n')
    .map(line => line.trim())
    .filter(Boolean)
  if (combined.length === 0) {
    return [`${fallbackLabel} exited with status ${captured.code}.`]
  }
  return combined.slice(0, 20)
}

function writeJsonEnvelope(payload: Record<string, unknown>): void {
  process.stdout.write(`${JSON.stringify(payload, null, 2)}\n`)
}

export function execute(command: string[], root: string): number {
  const result = spawnSync(command[0]!, command.slice(1), {
    cwd: root,
    stdio: 'inherit',
  })
  if (result.error) {
    throw new Error(
      `Cannot run ${command[0]}. Install the pinned repository tools with pnpm install.`,
      { cause: result.error },
    )
  }
  return result.status ?? 1
}

export function coveragePlan(
  root: string,
  run: string,
  platform = process.platform,
  arch = process.arch,
) {
  return {
    receipts: [
      resolve(
        root,
        '.cache/coverage',
        `${platform}-${arch}`,
        run,
        'all/1/receipt.json',
      ),
    ],
    expected: [`${run}/all/1`],
  }
}

export function runCoverage(root: string, runCommand = execute): number {
  const run = `local-${Date.now()}-${process.pid}`
  const manager = [
    process.execPath,
    fileURLToPath(import.meta.url),
    'coverage:run',
  ]
  const collected = runCommand(
    [
      process.execPath,
      '.config/coverage/collect.mts',
      `--run=${run}`,
      '--suite=all',
      '--',
      ...manager,
    ],
    root,
  )
  mkdirSync(resolve(root, '.cache/coverage'), { recursive: true })
  const plan = resolve(root, '.cache/coverage', `${run}-plan.json`)
  writeFileSync(plan, JSON.stringify(coveragePlan(root, run)) + '\n')
  const gated = runCommand(
    [process.execPath, '.config/coverage/gate.mts', plan],
    root,
  )
  return collected || gated
}

function runBuiltinCheck(name: string, args: string[], root: string): number {
  if (name === 'check:lockstep') {
    if (args.some(arg => arg !== '--strict')) {
      throw new Error(`${name} accepts only --strict`)
    }
    return runLockstepCheck(root, { strictBucketA: args.includes('--strict') })
  }
  if (name === 'check:docs') {
    if (args.some(arg => arg !== '--all')) {
      throw new Error(`${name} accepts only --all`)
    }
    return runDocsCheck(root, { includeArchives: args.includes('--all') })
  }
  if (name === 'report:lockstep') {
    return runLockstepReport(root, args)
  }
  if (name === 'check:deopt') {
    return runDeoptCheck(root, args)
  }
  if (name === 'check:deopt:js') {
    return runDeoptCheck(root, args, { lang: 'js' })
  }
  if (name === 'check:deopt:rs') {
    return runDeoptCheck(root, args, { lang: 'rs' })
  }
  if (name === 'check:deopt:go') {
    return runDeoptCheck(root, args, { lang: 'go' })
  }
  if (name === 'check:deopt:cpp') {
    return runDeoptCheck(root, args, { lang: 'cpp' })
  }
  const { json, rest } = extractWrapperFlags(args)
  if (rest.length) {
    throw new Error(`${name} does not accept mutation flags`)
  }
  const startedAt = performance.now()
  const errors = releaseChecks(
    root,
    name === 'check:publish' ? 'publish' : 'release',
  )
  const ok = errors.length === 0
  if (json) {
    writeJsonEnvelope({
      ok,
      task: name,
      verdict: ok ? 'pass' : 'fail',
      exitCode: ok ? 0 : 1,
      durationMs: Math.round(performance.now() - startedAt),
      errors,
    })
    return ok ? 0 : 1
  }
  for (const error of errors) {
    console.error(error)
  }
  return ok ? 0 : 1
}

const BUILTIN_CHECK_TASKS = new Set([
  'check:publish',
  'check:release',
  'check:lockstep',
  'check:docs',
  'check:deopt',
  'check:deopt:js',
  'check:deopt:rs',
  'check:deopt:go',
  'check:deopt:cpp',
  'report:lockstep',
])

export function runTask(
  name: string,
  args: string[],
  root: string,
  config: CommandConfig,
  runCommand = execute,
): number {
  if (
    config.fileTools &&
    ['lint', 'lint:fix', 'format', 'format:check'].includes(name)
  ) {
    return runScopedTask(name, args, root, config, runCommand)
  }
  if (name === 'check' || name === 'fix') {
    return runUmbrella(name, args, root, config, runCommand)
  }
  if (BUILTIN_CHECK_TASKS.has(name) && !config.tasks[name]) {
    return runBuiltinCheck(name, args, root)
  }
  return runCoreTask(name, args, root, config, runCommand)
}

function runUpdateTask(
  args: string[],
  root: string,
  config: CommandConfig,
  runCommand: typeof execute,
): number {
  const { json, dryRun, rest } = extractWrapperFlags(args)
  if (rest.length > 0) {
    throw new Error(
      'update accepts only --dry-run and --json; gate bypasses must be configured through the existing policy tooling.',
    )
  }
  const startedAt = performance.now()
  const stages = config.updateStages ?? []
  const stageNames = stages.map(s => s.name)
  if (json && dryRun) {
    writeJsonEnvelope({
      ok: true,
      task: 'update',
      verdict: 'dry-run',
      dryRun: true,
      exitCode: 0,
      durationMs: Math.round(performance.now() - startedAt),
      stages: stageNames,
      errors: [],
    })
    return 0
  }
  const capturedErrors: string[] = []
  const effectiveRunner =
    json && runCommand === execute
      ? (cmd: string[], cwd: string) => {
          const cap = executeCaptured(cmd, cwd)
          if (cap.code !== 0) {
            capturedErrors.push(
              ...extractErrorsFromCaptured(cap, cmd.join(' ')),
            )
          }
          return cap.code
        }
      : runCommand
  const code = runUpdateStages(
    stages,
    (commands, label) => {
      if (!json) {
        console.log(label)
      }
      return runRecipe(
        label,
        [],
        root,
        { ...config, tasks: { [label]: commands } },
        effectiveRunner,
      )
    },
    dryRun,
  )
  if (json) {
    writeJsonEnvelope({
      ok: code === 0,
      task: 'update',
      verdict: code === 0 ? 'pass' : 'fail',
      dryRun,
      exitCode: code,
      durationMs: Math.round(performance.now() - startedAt),
      stages: stageNames,
      errors: capturedErrors,
    })
  }
  return code
}

export function runCoreTask(
  name: string,
  args: string[],
  root: string,
  config: CommandConfig,
  runCommand = execute,
): number {
  if (name === 'update') {
    return runUpdateTask(args, root, config, runCommand)
  }
  if (name === 'coverage:run') {
    return runCoverageSuites(root, runCommand)
  }
  if (name === 'coverage') {
    const { json, rest } = extractWrapperFlags(args)
    if (rest.length) {
      throw new Error(
        'coverage runs the complete check suite; configure suites in the repository coverage setup.',
      )
    }
    const startedAt = performance.now()
    const capturedErrors: string[] = []
    const runner =
      json && runCommand === execute
        ? (cmd: string[], cwd: string) => {
            const cap = executeCaptured(cmd, cwd)
            if (cap.code !== 0) {
              capturedErrors.push(
                ...extractErrorsFromCaptured(cap, cmd.join(' ')),
              )
            }
            return cap.code
          }
        : runCommand
    const code = runCoverage(root, runner)
    if (json) {
      writeJsonEnvelope({
        ok: code === 0,
        task: 'coverage',
        verdict: code === 0 ? 'pass' : 'fail',
        exitCode: code,
        durationMs: Math.round(performance.now() - startedAt),
        errors: capturedErrors,
      })
    }
    return code
  }
  const { json, rest } = extractWrapperFlags(args)
  if (name === 'test' || name === 'fuzz') {
    const patterns = name === 'test' ? config.testPatterns : config.fuzzPatterns
    if (!config.tasks[name]) {
      const cmd = [
        process.execPath,
        '--test',
        ...rest,
        ...discoverTests(root, patterns, name),
      ]
      if (json && runCommand === execute) {
        const startedAt = performance.now()
        const cap = executeCaptured(cmd, root)
        writeJsonEnvelope({
          ok: cap.code === 0,
          task: name,
          verdict: cap.code === 0 ? 'pass' : 'fail',
          exitCode: cap.code,
          durationMs: Math.round(performance.now() - startedAt),
          errors: extractErrorsFromCaptured(cap, name),
        })
        return cap.code
      }
      return runCommand(cmd, root)
    }
  }
  if (json) {
    const startedAt = performance.now()
    const capturedErrors: string[] = []
    const runner =
      runCommand === execute
        ? (cmd: string[], cwd: string) => {
            const cap = executeCaptured(cmd, cwd)
            if (cap.code !== 0) {
              capturedErrors.push(
                ...extractErrorsFromCaptured(cap, cmd.join(' ')),
              )
            }
            return cap.code
          }
        : runCommand
    const code = runRecipe(name, rest, root, config, runner)
    writeJsonEnvelope({
      ok: code === 0,
      task: name,
      verdict: code === 0 ? 'pass' : 'fail',
      exitCode: code,
      durationMs: Math.round(performance.now() - startedAt),
      errors: capturedErrors,
    })
    return code
  }
  return runRecipe(name, rest, root, config, runCommand)
}

export function main(
  args = process.argv.slice(2),
  root = process.cwd(),
): number {
  const normalized = args[0] === '--' ? args.slice(1) : args
  if (handleCommandMetaArgs(normalized, root)) {
    return 0
  }
  const config: CommandConfig = JSON.parse(
    readFileSync(resolve(root, '.config/repository-commands.json'), 'utf8'),
  )
  const [name = 'check', ...rest] = normalized
  return runTask(name, rest, root, config)
}

if (
  process.argv[1] &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  try {
    process.exitCode = main()
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (process.argv.slice(2).includes('--json')) {
      writeJsonEnvelope({
        ok: false,
        verdict: 'error',
        exitCode: 1,
        errors: [message],
      })
    } else {
      console.error(message)
    }
    process.exitCode = 1
  }
}

export function runCoverageSuites(root: string, runCommand = execute): number {
  const { scripts = {} } = JSON.parse(
    readFileSync(resolve(root, 'package.json'), 'utf8'),
  )
  for (const script of ['check', 'test:integration', 'test:e2e']) {
    if (script !== 'check' && !scripts[script]) {
      continue
    }
    const code = runCommand(packageManagerCommand(['run', script]), root)
    if (code) {
      return code
    }
  }
  return 0
}

export function runRecipe(
  name: string,
  args: string[],
  root: string,
  config: CommandConfig,
  runCommand = execute,
): number {
  const recipe = config.tasks[name]
  if (!recipe?.length) {
    throw new Error(`Unknown or unconfigured repository task: ${name}`)
  }
  if (args.length && recipe.length !== 1) {
    throw new Error(
      `${name} runs multiple commands and does not accept forwarded arguments`,
    )
  }
  for (const command of recipe) {
    if (
      !Array.isArray(command) ||
      command.length === 0 ||
      command.some(value => typeof value !== 'string')
    ) {
      throw new Error(`Invalid command recipe: ${name}`)
    }
    const expanded =
      command[0] === 'pnpm'
        ? packageManagerCommand(command.slice(1))
        : command[0] === 'node'
          ? [process.execPath, ...command.slice(1)]
          : command
    const code = runCommand([...expanded, ...args], root)
    if (code) {
      return code
    }
  }
  return 0
}

export function runScopedTask(
  name: string,
  args: string[],
  root: string,
  config: CommandConfig,
  runCommand = execute,
): number {
  const { json, dryRun, rest } = extractWrapperFlags(args)
  const isMutating = name === 'lint:fix' || name === 'format'
  if (dryRun && !isMutating) {
    throw new Error(`${name} is read-only and does not accept --dry-run`)
  }
  const startedAt = performance.now()
  const kind = name.startsWith('lint') ? 'lint' : 'format'
  const files = scopedFiles(root, rest)
  const commands = toolCommands(files, config.fileTools![kind], isMutating)
  if (dryRun) {
    if (json) {
      writeJsonEnvelope({
        ok: true,
        task: name,
        verdict: 'dry-run',
        dryRun: true,
        filesMatched: files.length,
        plannedCommands: commands,
        durationMs: Math.round(performance.now() - startedAt),
        errors: [],
      })
    } else {
      console.log(
        `[dry-run] ${name} matched ${files.length} file(s) (${commands.length} command(s)).`,
      )
    }
    return 0
  }
  if (!commands.length) {
    if (json) {
      writeJsonEnvelope({
        ok: true,
        task: name,
        verdict: 'pass',
        exitCode: 0,
        filesMatched: 0,
        durationMs: Math.round(performance.now() - startedAt),
        errors: [],
      })
    } else {
      console.log('No matching files in this scope.')
    }
    return 0
  }
  if (json) {
    const capturedErrors: string[] = []
    const runner =
      runCommand === execute
        ? (cmd: string[], cwd: string) => {
            const cap = executeCaptured(cmd, cwd)
            if (cap.code !== 0) {
              capturedErrors.push(
                ...extractErrorsFromCaptured(cap, cmd.join(' ')),
              )
            }
            return cap.code
          }
        : runCommand
    const code = runRecipe(
      name,
      [],
      root,
      { ...config, tasks: { [name]: commands } },
      runner,
    )
    writeJsonEnvelope({
      ok: code === 0,
      task: name,
      verdict: code === 0 ? 'pass' : 'fail',
      exitCode: code,
      filesMatched: files.length,
      durationMs: Math.round(performance.now() - startedAt),
      errors: capturedErrors,
    })
    return code
  }
  return runRecipe(
    name,
    [],
    root,
    { ...config, tasks: { [name]: commands } },
    runCommand,
  )
}

export function assertNoScriptAliases(root: string): void {
  const manifest = JSON.parse(
    readFileSync(resolve(root, 'package.json'), 'utf8'),
  ) as { scripts?: Record<string, unknown> }
  const problems = scriptAliasProblems(manifest.scripts ?? {})
  if (problems.length) {
    throw new Error(
      `Package scripts contain forwarding aliases: ${problems.join('; ')}`,
    )
  }
}

export function runUmbrella(
  name: string,
  args: string[],
  root: string,
  config: CommandConfig,
  runCommand = execute,
): number {
  const { json, dryRun, rest } = extractWrapperFlags(args)
  if (dryRun && name !== 'fix') {
    throw new Error(`${name} is read-only and does not accept --dry-run`)
  }
  parseScope(rest)
  if (name === 'check') {
    assertNoScriptAliases(root)
  }
  const scope = rest.length ? rest : process.env.CI ? ['--all'] : []
  const recipe = config.tasks[name]
  if (!recipe?.length) {
    throw new Error(`Unknown or unconfigured repository task: ${name}`)
  }
  const startedAt = performance.now()
  if (dryRun) {
    const plannedSteps = recipe.map(command => {
      const scoped =
        command[0] === 'pnpm' &&
        command[1] === 'run' &&
        ['lint', 'lint:fix', 'format', 'format:check'].includes(command[2]!)
      return [...command, ...(scoped ? scope : [])]
    })
    if (json) {
      writeJsonEnvelope({
        ok: true,
        task: name,
        verdict: 'dry-run',
        dryRun: true,
        steps: plannedSteps.map(s => s.join(' ')),
        durationMs: Math.round(performance.now() - startedAt),
        errors: [],
      })
    } else {
      console.log(
        `[dry-run] ${name} would run ${plannedSteps.length} step(s): ${plannedSteps.map(s => s.join(' ')).join(' -> ')}`,
      )
    }
    return 0
  }
  const stepResults: Array<{
    command: string
    ok: boolean
    exitCode: number
    durationMs: number
  }> = []
  const errors: string[] = []
  let finalCode = 0
  for (const command of recipe) {
    const scoped =
      command[0] === 'pnpm' &&
      command[1] === 'run' &&
      ['lint', 'lint:fix', 'format', 'format:check'].includes(command[2]!)
    const fullCmd = [...command, ...(scoped ? scope : [])]
    const stepStart = performance.now()
    const runner =
      json && runCommand === execute
        ? (cmd: string[], cwd: string) => {
            const cap = executeCaptured(cmd, cwd)
            if (cap.code !== 0) {
              errors.push(
                ...extractErrorsFromCaptured(cap, fullCmd.join(' ')),
              )
            }
            return cap.code
          }
        : runCommand
    const code = runRecipe(
      name,
      [],
      root,
      {
        ...config,
        tasks: { [name]: [fullCmd] },
      },
      runner,
    )
    stepResults.push({
      command: fullCmd.join(' '),
      ok: code === 0,
      exitCode: code,
      durationMs: Math.round(performance.now() - stepStart),
    })
    if (code) {
      finalCode = code
      break
    }
  }
  if (json) {
    writeJsonEnvelope({
      ok: finalCode === 0,
      task: name,
      verdict: finalCode === 0 ? 'pass' : 'fail',
      exitCode: finalCode,
      durationMs: Math.round(performance.now() - startedAt),
      steps: stepResults,
      errors,
    })
  }
  return finalCode
}
