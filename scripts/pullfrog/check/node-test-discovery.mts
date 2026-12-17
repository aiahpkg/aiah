import { posix } from 'node:path'
import {
  child,
  children,
  identifier,
  importBindings,
  literal,
  parse,
  requireBinding,
} from '../review/assertion.mts'
import {
  distance,
  matchesModule,
  readGit,
  testPath,
} from '../review/evidence.mts'

const MAX_TEST_PATHS = 48
const MAX_EXTRA_TEST_PATHS = 2
const MAX_TEST_SOURCE_BYTES = 128 * 1024
const MAX_NODE_TEST_CANDIDATES = 24
const SHA = /^(?:[a-f\d]{40}|[a-f\d]{64})$/i

type Node = { type: string; [key: string]: unknown }

export interface NodeTestCandidate {
  path: string
  name: string
  line: number
  blobId: string
  changedModule: string
}

export interface NodeTestDiscovery {
  candidates: NodeTestCandidate[]
  scannedPaths: number
  truncated: boolean
}

export function validPath(path: string) {
  return (
    path.length > 0 &&
    !path.startsWith('/') &&
    !path.includes('\\') &&
    !path.split('/').some(part => part === '' || part === '.' || part === '..')
  )
}

export function validInput(
  base: string,
  head: string,
  paths: readonly string[],
) {
  return (
    SHA.test(base) &&
    SHA.test(head) &&
    paths.length > 0 &&
    paths.length <= 48 &&
    paths.every(validPath)
  )
}

export function treeBlobs(
  cwd: string,
  revision: string,
): Map<string, string> | undefined {
  const listing = readGit(
    cwd,
    ['ls-tree', '-rz', '--full-tree', revision],
    1024 * 1024,
    3000,
  )
  if (listing === undefined) {
    return undefined
  }
  const blobs = new Map<string, string>()
  for (const entry of listing.split('\0')) {
    const tab = entry.indexOf('\t')
    if (tab < 0) {
      continue
    }
    const [mode, kind, blobId] = entry.slice(0, tab).split(' ')
    const path = entry.slice(tab + 1)
    if (
      kind === 'blob' &&
      /^100(?:644|755)$/.test(mode ?? '') &&
      blobId &&
      validPath(path)
    ) {
      blobs.set(path, blobId)
    }
  }
  return blobs
}

export function changedPaths(
  base: Map<string, string>,
  head: Map<string, string>,
  paths: readonly string[],
) {
  return paths.filter(path => {
    const before = base.get(path)
    const after = head.get(path)
    return before && after && before !== after
  })
}

function moduleStem(path: string) {
  return posix
    .basename(path)
    .replace(/\.(?:[cm]?[jt]sx?)$/i, '')
    .replace(/\.(?:spec|test)$/i, '')
}

/**
 * Returns a small set of exact-name test paths related to changed modules.
 * Callers should pass only unchanged test blobs; import matching still needs
 * to confirm the relationship before a candidate is returned.
 */
export function prioritizeExactStemTestPaths(
  paths: readonly string[],
  changedRuntimePaths: readonly string[],
  limit = MAX_EXTRA_TEST_PATHS,
) {
  const changedByStem = new Map<string, string[]>()
  for (const target of changedRuntimePaths) {
    if (!validPath(target)) {
      continue
    }
    const stem = moduleStem(target)
    changedByStem.set(stem, [...(changedByStem.get(stem) ?? []), target])
  }
  const matchingPaths = paths.flatMap(path => {
    if (!validPath(path) || !testPath(path)) {
      return []
    }
    const targets = changedByStem.get(moduleStem(path))
    if (!targets) {
      return []
    }
    return [
      {
        path,
        distance: Math.min(...targets.map(target => distance(target, path))),
      },
    ]
  })
  return matchingPaths
    .toSorted(
      (left, right) =>
        left.distance - right.distance || left.path.localeCompare(right.path),
    )
    .slice(0, Math.max(0, Math.min(limit, MAX_EXTRA_TEST_PATHS)))
    .map(({ path }) => path)
}

export function importedSpecifiers(program: Node) {
  return (children(program, 'body') ?? []).flatMap(statement => {
    if (statement.type === 'ImportDeclaration') {
      const specifier = literal(child(statement, 'source'))
      return typeof specifier === 'string' ? [specifier] : []
    }
    const required = requireBinding(statement)
    if (required) {
      return [required.specifier]
    }
    const expression = child(statement, 'expression')
    const args = expression && children(expression, 'arguments')
    const specifier =
      expression?.type === 'CallExpression' &&
      identifier(child(expression, 'callee')) === 'require' &&
      args?.length === 1
        ? literal(args[0])
        : undefined
    return typeof specifier === 'string' ? [specifier] : []
  })
}

export function matchingChangedPath(
  specifiers: string[],
  test: string,
  changed: readonly string[],
) {
  return changed.find(target =>
    specifiers.some(specifier =>
      matchesModule(
        specifier,
        test,
        posix.normalize(target.replace(/\.[cm]?[jt]sx?$/, '')),
      ),
    ),
  )
}

export function testBindings(program: Node) {
  const names = new Set<string>()
  for (const statement of children(program, 'body') ?? []) {
    const imported =
      statement.type === 'ImportDeclaration' &&
      literal(child(statement, 'source')) === 'node:test'
        ? importBindings(statement)
        : undefined
    if (imported) {
      for (const binding of imported) {
        if (binding.imported === 'default' || binding.imported === 'test') {
          names.add(binding.local)
        }
      }
    }
    const required = requireBinding(statement)
    if (required?.specifier === 'node:test') {
      if (
        required.binding.imported === 'default' ||
        required.binding.imported === 'test'
      ) {
        names.add(required.binding.local)
      }
    }
  }
  return names
}

export function callCandidates(program: Node, source: string, path: string) {
  const names = testBindings(program)
  const found: Array<{ name: string; line: number }> = []
  for (const statement of children(program, 'body') ?? []) {
    if (statement.type !== 'ExpressionStatement') {
      continue
    }
    const call = child(statement, 'expression')
    const args = call && children(call, 'arguments')
    const name = literal(args?.[0])
    if (
      call?.type === 'CallExpression' &&
      names.has(identifier(child(call, 'callee')) ?? '') &&
      typeof name === 'string' &&
      name.trim().length > 0 &&
      typeof call.start === 'number'
    ) {
      const line = source.slice(0, call.start).split('\n').length
      found.push({ name, line })
    }
  }
  // Exact-name selection is ambiguous when a file registers that name twice.
  const counts = new Map<string, number>()
  for (const item of found) {
    counts.set(item.name, (counts.get(item.name) ?? 0) + 1)
  }
  return found
    .filter(item => counts.get(item.name) === 1)
    .map(item => ({ ...item, path }))
}

/**
 * Finds advisory source/test associations in pinned trees. This does not prove
 * transitive fixture provenance or that a discovered test was executed.
 */
export function discoverNodeTestCandidates(
  cwd: string,
  base: string,
  head: string,
  changedRuntimePaths: readonly string[],
): NodeTestDiscovery {
  if (!validInput(base, head, changedRuntimePaths)) {
    return { candidates: [], scannedPaths: 0, truncated: false }
  }
  const baseBlobs = treeBlobs(cwd, base)
  const headBlobs = treeBlobs(cwd, head)
  if (!baseBlobs || !headBlobs) {
    return { candidates: [], scannedPaths: 0, truncated: true }
  }
  const changed = changedPaths(baseBlobs, headBlobs, changedRuntimePaths)
  if (changed.length === 0) {
    return { candidates: [], scannedPaths: 0, truncated: false }
  }

  const paths = [...baseBlobs.keys()].filter(testPath).toSorted()
  const boundedPaths = paths.slice(0, MAX_TEST_PATHS)
  const unchangedPaths = paths.filter(
    path => baseBlobs.get(path) === headBlobs.get(path),
  )
  const extraPaths = prioritizeExactStemTestPaths(
    unchangedPaths.filter(path => !boundedPaths.includes(path)),
    changed,
  )
  const candidates: NodeTestCandidate[] = []
  let scannedPaths = 0
  for (const path of [...boundedPaths, ...extraPaths]) {
    scannedPaths++
    const blobId = baseBlobs.get(path)
    if (!blobId || headBlobs.get(path) !== blobId) {
      continue
    }
    const source = readGit(
      cwd,
      ['cat-file', 'blob', blobId],
      MAX_TEST_SOURCE_BYTES,
    )
    if (!source || Buffer.byteLength(source, 'utf8') > MAX_TEST_SOURCE_BYTES) {
      continue
    }
    if (!source.includes('node:test')) {
      continue
    }
    const program = parse(source, path)
    if (!program) {
      continue
    }
    const programNode = program as unknown as Node
    const matched = matchingChangedPath(
      importedSpecifiers(programNode),
      path,
      changed,
    )
    if (!matched) {
      continue
    }
    for (const candidate of callCandidates(programNode, source, path)) {
      candidates.push({ ...candidate, blobId, changedModule: matched })
      if (candidates.length >= MAX_NODE_TEST_CANDIDATES) {
        return { candidates, scannedPaths, truncated: true }
      }
    }
  }
  return {
    candidates,
    scannedPaths,
    truncated: paths.length > scannedPaths,
  }
}
