import { spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

export type DeoptLang = 'js' | 'rs' | 'go' | 'cpp'
export type DeoptSeverity = 'low' | 'medium' | 'high'
export type DeoptMode =
  | 'deopt-js'
  | 'deopt-rs'
  | 'deopt-go'
  | 'deopt-cpp'
  | 'command'

export interface DeoptFinding {
  lang: DeoptLang
  issue: string
  severity: DeoptSeverity
  file: string
  line: number
  column: number
  detail: string
}

export interface DeoptTarget {
  name: string
  lang: DeoptLang
  mode: DeoptMode
  command: string[]
  cwd?: string
  include?: string[]
  ignore?: string[]
  failOnSeverities?: DeoptSeverity[]
  maxFindings?: number
}

export interface DeoptConfig {
  include?: string[]
  ignore?: string[]
  failOnSeverities?: DeoptSeverity[]
  targets: DeoptTarget[]
}

export interface DeoptProcessResult {
  status: number
  stdout: string
  stderr: string
}

export interface DeoptRunOptions {
  lang?: DeoptLang
  runProcess?: (
    bin: string,
    binArgs: string[],
    cwd: string,
    env?: NodeJS.ProcessEnv,
  ) => DeoptProcessResult
}

const HEADING_RE = /^##\s+(.+?)\s+\((low|medium|high)\)\s*$/
const BULLET_RE = /^-\s+(.+?):(\d+):(\d+)(?:\s{2,}(.+))?$/
const GO_ESCAPE_RE = /^(.+?):(\d+):(\d+):\s+(.+)$/
const CPP_OPT_RE = /^(.+?):(\d+):(\d+):\s+(error|warning|remark):\s+(.+)$/

export function parseDeoptMarkdown(markdown: string): DeoptFinding[] {
  const findings: DeoptFinding[] = []
  let currentIssue = ''
  let currentSeverity: DeoptSeverity = 'low'

  for (const rawLine of markdown.split(/\r?\n/)) {
    const line = rawLine.trimEnd()
    const headingMatch = HEADING_RE.exec(line)
    if (headingMatch) {
      currentIssue = headingMatch[1]!
      currentSeverity = headingMatch[2] as DeoptSeverity
      continue
    }
    if (!currentIssue) {
      continue
    }
    const bulletMatch = BULLET_RE.exec(line)
    if (!bulletMatch) {
      continue
    }
    findings.push({
      lang: 'js',
      issue: currentIssue,
      severity: currentSeverity,
      file: bulletMatch[1]!.replaceAll('\\', '/'),
      line: Number(bulletMatch[2]!),
      column: Number(bulletMatch[3]!),
      detail: bulletMatch[4] ?? '',
    })
  }

  return findings
}

export function parseGoEscapeOutput(output: string): DeoptFinding[] {
  const findings: DeoptFinding[] = []
  for (const rawLine of output.split(/\r?\n/)) {
    const match = GO_ESCAPE_RE.exec(rawLine.trimEnd())
    if (!match) {
      continue
    }
    const message = match[4]!
    let issue = ''
    let severity: DeoptSeverity = 'low'
    if (
      message.includes('escapes to heap') ||
      message.includes('moved to heap')
    ) {
      issue = 'go: heap escape'
      severity = 'high'
    } else if (message.includes('cannot inline')) {
      issue = 'go: inline missed'
      severity = 'medium'
    } else {
      continue
    }
    findings.push({
      lang: 'go',
      issue,
      severity,
      file: match[1]!.replaceAll('\\', '/'),
      line: Number(match[2]!),
      column: Number(match[3]!),
      detail: message,
    })
  }
  return findings
}

export function parseCppOptOutput(output: string): DeoptFinding[] {
  const findings: DeoptFinding[] = []
  for (const rawLine of output.split(/\r?\n/)) {
    const match = CPP_OPT_RE.exec(rawLine.trimEnd())
    if (!match) {
      continue
    }
    const level = match[4]!
    const severity: DeoptSeverity = level === 'remark' ? 'medium' : 'high'
    findings.push({
      lang: 'cpp',
      issue: `cpp: ${level}`,
      severity,
      file: match[1]!.replaceAll('\\', '/'),
      line: Number(match[2]!),
      column: Number(match[3]!),
      detail: match[5]!,
    })
  }
  return findings
}

export function filterProjectFindings(
  findings: DeoptFinding[],
  opts: {
    include: string[]
    ignore: string[]
    severities: ReadonlySet<DeoptSeverity>
  },
): DeoptFinding[] {
  const matched: DeoptFinding[] = []
  for (const finding of findings) {
    if (!opts.severities.has(finding.severity)) {
      continue
    }
    if (
      finding.file.startsWith('node:') ||
      finding.file.includes('node_modules/') ||
      finding.file.startsWith('/usr/') ||
      finding.file.startsWith('/opt/')
    ) {
      continue
    }
    if (opts.ignore.some(prefix => finding.file.startsWith(prefix))) {
      continue
    }
    if (
      opts.include.length > 0 &&
      !opts.include.some(prefix => finding.file.startsWith(prefix))
    ) {
      continue
    }
    matched.push(finding)
  }
  return matched
}

function defaultRunProcess(
  bin: string,
  binArgs: string[],
  cwd: string,
  env?: NodeJS.ProcessEnv,
): DeoptProcessResult {
  const result = spawnSync(bin, binArgs, {
    cwd,
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
    ...(env ? { env } : {}),
  })
  if (result.error) {
    throw result.error
  }
  return {
    status: result.status ?? 1,
    stdout: result.stdout ?? '',
    stderr: result.stderr ?? '',
  }
}

function readDeoptConfig(root: string): DeoptConfig | null {
  const file = resolve(root, '.config/deopt.json')
  if (!existsSync(file)) {
    return null
  }
  return JSON.parse(readFileSync(file, 'utf8')) as DeoptConfig
}

function parseDeoptArgs(args: string[]): {
  strict: boolean
  targetName: string
  adhocCommand: string[]
} {
  let strict = false
  let targetName = ''
  const dashDashIndex = args.indexOf('--')
  const flagArgs = dashDashIndex === -1 ? args : args.slice(0, dashDashIndex)
  const adhocCommand =
    dashDashIndex === -1 ? [] : args.slice(dashDashIndex + 1)

  for (const arg of flagArgs) {
    if (arg === '--strict') {
      strict = true
      continue
    }
    if (arg.startsWith('--target=')) {
      targetName = arg.slice('--target='.length)
      continue
    }
    throw new Error(`Unknown check:deopt option: ${arg}`)
  }

  return { strict, targetName, adhocCommand }
}

export function runDeoptCheck(
  root: string,
  args: string[],
  options: DeoptRunOptions = {},
): number {
  const { strict, targetName, adhocCommand } = parseDeoptArgs(args)
  const runProcess = options.runProcess ?? defaultRunProcess
  const config = readDeoptConfig(root)
  const defaultInclude = config?.include ?? []
  const defaultIgnore = config?.ignore ?? ['node_modules/']
  const defaultSeverities: DeoptSeverity[] = config?.failOnSeverities ?? [
    'high',
  ]

  let targets: DeoptTarget[]
  if (adhocCommand.length > 0) {
    targets = [
      {
        name: 'adhoc',
        lang: options.lang ?? 'js',
        mode: 'deopt-js',
        command: adhocCommand,
      },
    ]
  } else if (!config) {
    console.log('deopt check: no .config/deopt.json configured; skipping.')
    return 0
  } else {
    let selected = config.targets
    if (options.lang) {
      selected = selected.filter(t => t.lang === options.lang)
    }
    if (targetName) {
      selected = selected.filter(t => t.name === targetName)
      if (selected.length === 0) {
        throw new Error(`Unknown deopt target: ${targetName}`)
      }
    } else if (selected.length === 0) {
      const label = options.lang ? ` [${options.lang}]` : ''
      console.log(`deopt check${label}: no targets configured; skipping.`)
      return 0
    }
    targets = selected
  }

  let exitCode = 0
  for (const target of targets) {
    const cwd = target.cwd ? resolve(root, target.cwd) : root
    let result: DeoptProcessResult
    if (target.mode === 'deopt-js') {
      const deoptBin = resolve(root, 'node_modules/.bin/deopt')
      if (!existsSync(deoptBin)) {
        throw new Error(
          'Cannot find @e18e/deopt. Install pinned dependencies with pnpm install.',
        )
      }
      result = runProcess(deoptBin, ['--md', '--', ...target.command], cwd)
    } else if (target.mode === 'deopt-go') {
      const goBuildCache =
        process.env.GOCACHE || resolve(root, '.cache/go/build')
      const goModCache =
        process.env.GOMODCACHE || resolve(root, '.cache/go/mod')
      mkdirSync(goBuildCache, { recursive: true })
      mkdirSync(goModCache, { recursive: true })
      result = runProcess(target.command[0]!, target.command.slice(1), cwd, {
        ...process.env,
        GOCACHE: goBuildCache,
        GOMODCACHE: goModCache,
      })
    } else {
      result = runProcess(target.command[0]!, target.command.slice(1), cwd)
    }

    if (target.mode === 'command' || target.mode === 'deopt-rs') {
      if (result.stdout) {
        process.stdout.write(result.stdout)
      }
      if (result.stderr) {
        process.stderr.write(result.stderr)
      }
      if (result.status !== 0) {
        exitCode = 1
      }
      console.log(
        `deopt check [${target.lang}:${target.name}]: ${result.status === 0 ? 'passed' : 'failed'}.`,
      )
      continue
    }

    if (target.mode === 'deopt-js' && result.stdout) {
      process.stdout.write(result.stdout)
      if (!result.stdout.endsWith('\n')) {
        process.stdout.write('\n')
      }
    }
    if (result.status !== 0) {
      if (result.stderr) {
        process.stderr.write(result.stderr)
      }
      exitCode = 1
      continue
    }

    const combined = `${result.stdout}\n${result.stderr}`
    const findings =
      target.mode === 'deopt-js'
        ? parseDeoptMarkdown(result.stdout)
        : target.mode === 'deopt-go'
          ? parseGoEscapeOutput(combined)
          : parseCppOptOutput(combined)

    const severities = new Set<DeoptSeverity>(
      target.failOnSeverities ?? defaultSeverities,
    )
    const gated = filterProjectFindings(findings, {
      include: target.include ?? defaultInclude,
      ignore: target.ignore ?? defaultIgnore,
      severities,
    })
    if (target.mode !== 'deopt-js' && gated.length > 0) {
      const grouped = new Map<string, DeoptFinding[]>()
      for (const f of gated) {
        const key = `${f.issue} (${f.severity})`
        let list = grouped.get(key)
        if (!list) {
          list = []
          grouped.set(key, list)
        }
        list.push(f)
      }
      for (const [heading, list] of grouped) {
        console.log(`## ${heading}`)
        const shown = list.slice(0, 20)
        for (const f of shown) {
          console.log(`- ${f.file}:${f.line}:${f.column}  ${f.detail}`)
        }
        if (list.length > shown.length) {
          console.log(`- ... and ${list.length - shown.length} more`)
        }
      }
    }
    const maxFindings = target.maxFindings ?? 0
    console.log(
      `deopt check [${target.lang}:${target.name}]: ${findings.length} finding(s), ${gated.length} matching strict filter (${[...severities].join(', ')}).`,
    )
    if (strict && gated.length > maxFindings) {
      exitCode = 1
    }
  }

  return exitCode
}
