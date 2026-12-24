// Search only committed objects. Limit candidate reads and quoted source size.
import { spawnSync } from 'node:child_process'
import { posix } from 'node:path'
import {
  child,
  children,
  identifier,
  isNode,
  literal,
  moduleBinding,
  parse,
  requireBinding,
} from './assertion.mts'

export interface Evidence {
  path: string
  line: number
  text: string
  kind: 'test' | 'caller'
}

const extension = /\.(?:[cm]?[jt]sx?|py)$/
const MAX_EVIDENCE_PATHS = 48
const MAX_EVIDENCE_SITES = 24
const declaration =
  /^(?:(?:export|default|async)\s+)*(?:(?:function\s*\*?|def|class)\s+|(?:const|let)\s+(?=[\w$]+\s*=\s*(?:async\s+)?(?:\(|function)))([A-Za-z_$][\w$]*)/

export function readGit(
  cwd: string,
  args: string[],
  maxBuffer: number,
  timeout = 2000,
) {
  const result = spawnSync('git', ['--no-replace-objects', ...args], {
    cwd,
    encoding: 'utf8',
    timeout,
    maxBuffer,
    stdio: ['ignore', 'pipe', 'ignore'],
  })
  return result.status === 0 ? result.stdout : undefined
}

export type ReviewGit = ((
  args: string[],
  maxBuffer: number,
  timeout?: number,
) => string | undefined) & {
  readBlobs?: (
    specs: readonly string[],
    maxBytes: number,
    timeout?: number,
  ) => Map<string, string | undefined> | undefined
  primeTrees?: (
    revision: string,
    paths: readonly string[],
  ) => Map<string, string> | undefined
  seedBlobAlias?: (
    spec: string,
    content: string | undefined,
    maxBytes: number,
    timeout?: number,
  ) => void
}

const MAX_REVIEW_GIT_CACHE = 1024

function cacheEntryKey(
  args: string[],
  maxBuffer: number,
  timeout: number,
): string {
  return JSON.stringify([maxBuffer, timeout, args])
}

function selectEligibleBlobSpecs(
  cwd: string,
  validSpecs: readonly string[],
  maxBytes: number,
  timeout: number,
): { eligible: string[]; estimatedBytes: number } | undefined {
  const check = spawnSync(
    'git',
    [
      '--no-replace-objects',
      'cat-file',
      '--batch-check=%(objecttype)\t%(objectsize)',
    ],
    {
      cwd,
      input: validSpecs.join('\n') + '\n',
      encoding: 'utf8',
      timeout,
      maxBuffer: Math.max(256 * 1024, validSpecs.length * 1024),
      stdio: ['pipe', 'pipe', 'ignore'],
    },
  )
  if (check.status !== 0 || typeof check.stdout !== 'string') {
    return undefined
  }
  const checkLines = check.stdout.endsWith('\n')
    ? check.stdout.slice(0, -1).split('\n')
    : check.stdout.split('\n')
  if (checkLines.length !== validSpecs.length) {
    return undefined
  }
  const eligible: string[] = []
  let estimatedBytes = 0
  for (let i = 0; i < validSpecs.length; i++) {
    const match = /^blob\t(\d+)$/.exec(checkLines[i] ?? '')
    const size = match ? Number(match[1]) : -1
    if (Number.isSafeInteger(size) && size >= 0 && size <= maxBytes) {
      eligible.push(validSpecs[i]!)
      estimatedBytes += size + 128
    }
  }
  return { eligible, estimatedBytes }
}

function decodeGitBatchBlobs(
  buf: Buffer,
  eligible: readonly string[],
  maxBytes: number,
  results: Map<string, string | undefined>,
): boolean {
  let offset = 0
  for (const spec of eligible) {
    const nl = buf.indexOf(0x0a, offset)
    if (nl === -1) {
      return false
    }
    const header = buf.subarray(offset, nl).toString('utf8')
    const match = /^[0-9a-f]+ blob (\d+)$/i.exec(header)
    const size = match ? Number(match[1]) : -1
    const start = nl + 1
    const end = start + size
    if (
      !Number.isSafeInteger(size) ||
      size < 0 ||
      size > maxBytes ||
      end > buf.length
    ) {
      return false
    }
    results.set(spec, buf.subarray(start, end).toString('utf8'))
    offset = end + 1
  }
  return true
}

export function readGitBlobs(
  cwd: string,
  specs: readonly string[],
  maxBytes: number,
  timeout = 2000,
): Map<string, string | undefined> | undefined {
  const results = new Map<string, string | undefined>()
  const validSpecs: string[] = []
  for (const spec of specs) {
    if (results.has(spec)) {
      continue
    }
    results.set(spec, undefined)
    if (spec && !/[\r\n\0]/.test(spec)) {
      validSpecs.push(spec)
    }
  }
  if (validSpecs.length === 0) {
    return results
  }
  const selected = selectEligibleBlobSpecs(cwd, validSpecs, maxBytes, timeout)
  if (!selected) {
    return undefined
  }
  if (selected.eligible.length === 0) {
    return results
  }
  const batch = spawnSync(
    'git',
    ['--no-replace-objects', 'cat-file', '--batch'],
    {
      cwd,
      input: selected.eligible.join('\n') + '\n',
      timeout: Math.max(timeout, 5000),
      maxBuffer: Math.max(256 * 1024, selected.estimatedBytes + 64 * 1024),
      stdio: ['pipe', 'pipe', 'ignore'],
    },
  )
  if (batch.status !== 0 || !Buffer.isBuffer(batch.stdout)) {
    return undefined
  }
  return decodeGitBatchBlobs(batch.stdout, selected.eligible, maxBytes, results)
    ? results
    : undefined
}

export function reviewGit(cwd: string): ReviewGit {
  // Review inputs are immutable revisions. Bound the cache to a single review.
  const cache = new Map<string, string | undefined>()
  const setCached = (key: string, value: string | undefined) => {
    if (!cache.has(key) && cache.size >= MAX_REVIEW_GIT_CACHE) {
      cache.delete(cache.keys().next().value!)
    }
    cache.set(key, value)
  }
  const read: ReviewGit = (args, maxBuffer, timeout = 2000) => {
    const key = cacheEntryKey(args, maxBuffer, timeout)
    if (!cache.has(key)) {
      setCached(key, readGit(cwd, args, maxBuffer, timeout))
    }
    return cache.get(key)
  }
  read.readBlobs = (specs, maxBytes, timeout = 2000) => {
    const out = new Map<string, string | undefined>()
    const missing: string[] = []
    for (const spec of specs) {
      const key = cacheEntryKey(['cat-file', 'blob', spec], maxBytes, timeout)
      if (cache.has(key)) {
        out.set(spec, cache.get(key))
      } else {
        missing.push(spec)
      }
    }
    if (missing.length > 0) {
      const fetched = readGitBlobs(cwd, missing, maxBytes, timeout)
      if (!fetched) {
        return undefined
      }
      for (const [spec, content] of fetched) {
        const key = cacheEntryKey(['cat-file', 'blob', spec], maxBytes, timeout)
        setCached(key, content)
        out.set(spec, content)
      }
    }
    return out
  }
  read.primeTrees = (revision, paths) => {
    const uniquePaths = [
      ...new Set(paths.filter(p => p.length > 0 && !p.includes('\0'))),
    ]
    if (uniquePaths.length === 0) {
      return new Map<string, string>()
    }
    const output = readGit(
      cwd,
      ['--literal-pathspecs', 'ls-tree', '-z', revision, '--', ...uniquePaths],
      Math.max(256 * 1024, uniquePaths.length * 1024),
      3000,
    )
    if (output === undefined) {
      return undefined
    }
    const rawByPath = new Map<string, string>()
    const blobIds = new Map<string, string>()
    for (const entry of output.split('\0')) {
      if (!entry) {
        continue
      }
      const tab = entry.indexOf('\t')
      if (tab === -1) {
        continue
      }
      const entryPath = entry.slice(tab + 1)
      rawByPath.set(entryPath, entry + '\0')
      const blobMatch = /^100(?:644|755) blob ([a-f\d]+)$/.exec(
        entry.slice(0, tab),
      )
      if (blobMatch) {
        blobIds.set(entryPath, blobMatch[1]!)
      }
    }
    for (const path of uniquePaths) {
      const key = cacheEntryKey(
        ['--literal-pathspecs', 'ls-tree', '-z', revision, '--', path],
        256 * 1024,
        3000,
      )
      setCached(key, rawByPath.get(path) ?? '')
    }
    return blobIds
  }
  read.seedBlobAlias = (spec, content, maxBytes, timeout = 2000) => {
    const key = cacheEntryKey(['cat-file', 'blob', spec], maxBytes, timeout)
    const bounded =
      content !== undefined && Buffer.byteLength(content) <= maxBytes
        ? content
        : undefined
    setCached(key, bounded)
  }
  return read
}

export function testPath(path: string) {
  return /(?:^|\/)(?:__tests__|tests?)(?:\/|_)|(?:^|[./_])(?:spec|test)\./i.test(
    path,
  )
}

export function distance(from: string, to: string) {
  return posix.relative(posix.dirname(from), to).split('/').length
}

type Unit = { path: string; line: number; patch: string }

type EvidenceNode = Parameters<typeof child>[0]

export function overlapsLine(
  node: EvidenceNode,
  start: number,
  end: number,
): boolean {
  return (
    typeof node.start === 'number' &&
    typeof node.end === 'number' &&
    node.start < end &&
    node.end > start
  )
}

export function declarationName(
  node: EvidenceNode,
  start: number,
  end: number,
): string | undefined {
  if (!overlapsLine(node, start, end)) {
    return undefined
  }
  if (node.type === 'FunctionDeclaration' || node.type === 'ClassDeclaration') {
    return identifier(child(node, 'id'))
  }
  for (const binding of children(node, 'declarations') ?? []) {
    const init = child(binding, 'init')
    if (
      overlapsLine(binding, start, end) &&
      ['ArrowFunctionExpression', 'FunctionExpression'].includes(
        init?.type ?? '',
      )
    ) {
      return identifier(child(binding, 'id'))
    }
  }
  return undefined
}

export function symbolAtLine(
  source: string,
  path: string,
  line: number,
): string | undefined {
  const lines = source.split('\n')
  const start = lines.slice(0, line - 1).join('\n').length + Number(line > 1)
  const end = start + (lines[line - 1]?.length ?? 0) + 1
  const program = parse(source, path)
  return ((program?.body as unknown[] | undefined) ?? [])
    .filter(isNode)
    .map(item =>
      declarationName(child(item, 'declaration') ?? item, start, end),
    )
    .find(Boolean)
}

export function changedSymbol(
  cwd: string,
  revision: string,
  unit: Unit,
  read: ReviewGit = (args, maxBuffer) => readGit(cwd, args, maxBuffer),
) {
  const source = read(
    ['cat-file', 'blob', revision + ':' + unit.path],
    128 * 1024,
  )
  if (!source) {
    return undefined
  }
  if (!unit.path.endsWith('.py')) {
    return symbolAtLine(source, unit.path, unit.line)
  }
  return source
    .split('\n')
    .slice(Math.max(0, unit.line - 80), unit.line)
    .toReversed()
    .map(line => declaration.exec(line)?.[1])
    .find(Boolean)
}

export function matchesModule(
  specifier: string,
  path: string,
  target: string,
): boolean {
  if (!specifier.startsWith('.')) {
    return false
  }
  const resolved = posix
    .join(posix.dirname(path), specifier)
    .replace(extension, '')
  return resolved === target || posix.join(resolved, 'index') === target
}

export function isRelatedCall(
  node: EvidenceNode,
  names: Set<string>,
  namespaces: Set<string>,
  symbol: string,
): boolean {
  if (node.type !== 'CallExpression') {
    return false
  }
  const callee = child(node, 'callee')
  return (
    names.has(identifier(callee) ?? '') ||
    (callee?.type === 'MemberExpression' &&
      callee.computed === false &&
      identifier(child(callee, 'property')) === symbol &&
      namespaces.has(identifier(child(callee, 'object')) ?? ''))
  )
}

export function relatedCallOffset(
  top: EvidenceNode[],
  names: Set<string>,
  namespaces: Set<string>,
  symbol: string,
): number | undefined {
  const pending = top.toReversed()
  let first: number | undefined
  for (let visited = 0; pending.length && visited < 30_000; visited++) {
    const node = pending.pop()!
    if (
      typeof node.start === 'number' &&
      isRelatedCall(node, names, namespaces, symbol)
    ) {
      first = Math.min(first ?? node.start, node.start)
    }
    for (const key of Object.keys(node)) {
      const one = child(node, key)
      if (one) {
        pending.push(one)
      } else {
        pending.push(...(children(node, key) ?? []))
      }
    }
  }
  return first
}

export function relatedBindings(
  top: EvidenceNode[],
  path: string,
  target: string,
  symbol: string,
) {
  const names = new Set<string>()
  const namespaces = new Set<string>()
  for (const item of top) {
    const specifier =
      literal(child(item, 'source')) ?? requireBinding(item)?.specifier
    if (
      typeof specifier !== 'string' ||
      !matchesModule(specifier, path, target) ||
      item.importKind === 'type'
    ) {
      continue
    }
    const direct = moduleBinding(item, specifier, symbol)
    if (direct) {
      names.add(direct)
    }
    for (const spec of children(item, 'specifiers') ?? []) {
      const local = identifier(child(spec, 'local'))
      if (!local) {
        continue
      }
      if (spec.type === 'ImportNamespaceSpecifier') {
        namespaces.add(local)
      }
      if (spec.type === 'ImportDefaultSpecifier') {
        names.add(local)
      }
    }
  }
  return { names, namespaces }
}

export function javascriptRelatedLine(
  source: string,
  path: string,
  target: string,
  symbol: string,
): number {
  const top = (
    (parse(source, path)?.body as unknown[] | undefined) ?? []
  ).filter(isNode)
  const { names, namespaces } = relatedBindings(top, path, target, symbol)
  if (!names.size && !namespaces.size) {
    return -1
  }
  const offset = relatedCallOffset(top, names, namespaces, symbol)
  return offset === undefined
    ? -1
    : source.slice(0, offset).split('\n').length - 1
}

export function pythonRelatedLine(
  lines: string[],
  path: string,
  target: string,
  symbol: string,
): number {
  const bindings = new Set<string>()
  for (const [index, raw] of lines.entries()) {
    const line = raw.split('#', 1)[0]!.trim()
    const imported = /^(from|import)\s+([\w.]+)(.*)$/.exec(line)
    if (imported) {
      const [, kind, specifier, tail] = imported
      const dots = /^\.+/.exec(specifier!)?.[0].length ?? 0
      const relative = specifier!.slice(dots).replaceAll('.', '/')
      const module = dots
        ? posix.join(posix.dirname(path), '../'.repeat(dots - 1), relative)
        : relative
      if (module === target) {
        if (kind === 'from') {
          for (const item of tail!.replace(/^\s+import\s+/, '').split(',')) {
            const [name, alias] = item.trim().split(/\s+as\s+/)
            if (name === symbol) {
              bindings.add(alias ?? name)
            }
          }
        } else if (/^(?:\s+as\s+\w+)?$/.test(tail!)) {
          bindings.add(
            (tail!.trim().split(/\s+/)[1] ?? specifier) + '.' + symbol,
          )
        }
      }
      continue
    }
    for (const binding of bindings) {
      const escaped = binding.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
      if (new RegExp('(?:^|[^.\\w$])' + escaped + '\\s*\\(').test(line)) {
        return index
      }
    }
  }
  return -1
}

export function searchEvidencePaths(
  read: ReviewGit,
  revision: string,
  unit: Unit,
  stem: string,
  symbol: string,
): string[] {
  const listing = read(
    [
      'grep',
      '--no-textconv',
      '-I',
      '-l',
      '-z',
      '-F',
      '-e',
      stem,
      '-e',
      symbol,
      revision,
      '--',
      '*.ts',
      '*.mts',
      '*.cts',
      '*.tsx',
      '*.js',
      '*.mjs',
      '*.cjs',
      '*.jsx',
      '*.py',
    ],
    512 * 1024,
  )
  if (!listing) {
    return []
  }
  return listing
    .split('\0')
    .filter(Boolean)
    .map(record => record.slice(revision.length + 1))
    .filter(path => path !== unit.path)
    .toSorted(
      (a, b) =>
        Number(testPath(b)) - Number(testPath(a)) ||
        Number(b.includes(stem)) - Number(a.includes(stem)) ||
        distance(unit.path, a) - distance(unit.path, b) ||
        (a < b ? -1 : 1),
    )
}

export function findEvidenceCandidates(
  cwd: string,
  revision: string,
  unit: Unit,
  knownSymbol?: string,
  read: ReviewGit = (args, maxBuffer) => readGit(cwd, args, maxBuffer),
): Evidence[] {
  if (!/^(?:[a-f\d]{40}|[a-f\d]{64})$/i.test(revision)) {
    return []
  }
  const module = unit.path.replace(extension, '')
  const stem = posix.basename(
    module.endsWith('/index') ? posix.dirname(module) : module,
  )
  if (!extension.test(unit.path) || !stem) {
    return []
  }
  const symbol =
    knownSymbol ??
    changedSymbol(cwd, revision, unit, read) ??
    (unit.path === 'index.js' ? 'default' : undefined)
  if (!symbol) {
    return []
  }
  const paths =
    unit.path === 'index.js'
      ? ['test.js']
      : searchEvidencePaths(read, revision, unit, stem, symbol)
  return collectEvidence(read, revision, paths, module, symbol)
}

export function collectEvidence(
  read: ReviewGit,
  revision: string,
  paths: readonly string[],
  module: string,
  symbol: string,
): Evidence[] {
  const candidates = paths.slice(0, MAX_EVIDENCE_PATHS)
  if (candidates.length > 1) {
    read.readBlobs?.(
      candidates.map(path => revision + ':' + path),
      128 * 1024,
    )
  }
  const evidence: Evidence[] = []
  for (const path of candidates) {
    const site = evidenceExcerpt(read, revision, path, module, symbol)
    if (site) {
      evidence.push(site)
      if (evidence.length === MAX_EVIDENCE_SITES) {
        break
      }
    }
  }
  return evidence
}

export function evidenceExcerpt(
  read: ReviewGit,
  revision: string,
  path: string,
  module: string,
  symbol: string,
): Evidence | undefined {
  const source = read(['cat-file', 'blob', revision + ':' + path], 128 * 1024)
  if (!source) {
    return undefined
  }
  const lines = source.split('\n')
  const used = path.endsWith('.py')
    ? pythonRelatedLine(lines, path, module, symbol)
    : javascriptRelatedLine(source, path, module, symbol)
  if (used < 0) {
    return undefined
  }
  const first = /(?:expect|assert\.\w+)\(\s*$/.test(lines[used - 1] ?? '')
    ? used - 1
    : used
  return {
    path,
    line: first + 1,
    text: lines
      .slice(first, used + 5)
      .join('\n')
      .trim()
      .slice(0, 500),
    kind: testPath(path) ? 'test' : 'caller',
  }
}

export function findEvidence(
  cwd: string,
  revision: string,
  unit: Unit,
): Evidence | undefined {
  return findEvidenceCandidates(cwd, revision, unit)[0]
}
