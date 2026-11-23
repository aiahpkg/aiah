// Search only committed objects. Limit candidate reads and quoted source size.
import { spawnSync } from 'node:child_process'
import { posix } from 'node:path'

export interface Evidence {
  path: string
  line: number
  text: string
  kind: 'test' | 'caller'
}

const extension = /\.(?:[cm]?[jt]sx?|py)$/
const declaration =
  /^(?:(?:export|default|async)\s+)*(?:(?:function\s*\*?|def|class)\s+|(?:const|let)\s+(?=[\w$]+\s*=\s*(?:async\s+)?(?:\(|function)))([A-Za-z_$][\w$]*)/

export function readGit(cwd: string, args: string[], maxBuffer: number) {
  const result = spawnSync('git', ['--no-replace-objects', ...args], {
    cwd,
    encoding: 'utf8',
    timeout: 2000,
    maxBuffer,
    stdio: ['ignore', 'pipe', 'ignore'],
  })
  return result.status === 0 ? result.stdout : undefined
}

export function testPath(path: string) {
  return /(?:^|\/)(?:__tests__|tests?)(?:\/|_)|[._](?:spec|test)\./i.test(path)
}

export function distance(from: string, to: string) {
  return posix.relative(posix.dirname(from), to).split('/').length
}

type Unit = { path: string; line: number; patch: string }

export function changedSymbol(cwd: string, revision: string, unit: Unit) {
  const source = readGit(
    cwd,
    ['cat-file', 'blob', revision + ':' + unit.path],
    128 * 1024,
  )
  return source
    ?.split('\n')
    .slice(Math.max(0, unit.line - 80), unit.line)
    .toReversed()
    .map(line => declaration.exec(line)?.[1])
    .find(Boolean)
}

export function findEvidenceCandidates(
  cwd: string,
  revision: string,
  unit: Unit,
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
  const symbol = changedSymbol(cwd, revision, unit)
  if (!symbol) {
    return []
  }
  const listing = readGit(
    cwd,
    [
      'grep',
      '--no-textconv',
      '-I',
      '-l',
      '-z',
      '-F',
      '-e',
      stem,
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
  const paths = listing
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
  const call = new RegExp(
    '(?:^|[^\\w$])' + symbol.replaceAll('$', '\\$') + '\\s*\\(',
  )
  const candidates: Evidence[] = []
  for (const path of paths.slice(0, 24)) {
    const source = readGit(
      cwd,
      ['cat-file', 'blob', revision + ':' + path],
      128 * 1024,
    )
    if (!source) {
      continue
    }
    const lines = source.split('\n')
    const imported = lines.findIndex(line => {
      if (/^\s*(?:\/\/|#|\*)/.test(line)) {
        return false
      }
      for (const match of line.matchAll(
        /(?:\bfrom\s*|\bimport\s*(?:\(\s*)?|\brequire\(\s*)['"](\.[^'"]+)['"]/g,
      )) {
        const target = posix
          .join(posix.dirname(path), match[1]!)
          .replace(extension, '')
        if (target === module || target + '/index' === module) {
          return true
        }
      }
      const py = /^\s*(?:from|import)\s+([\w.]+)/.exec(line)?.[1]
      if (!py || !path.endsWith('.py')) {
        return false
      }
      const dots = /^\.+/.exec(py)?.[0].length ?? 0
      const relative = py.slice(dots).replaceAll('.', '/')
      return (
        (dots
          ? posix.join(posix.dirname(path), '../'.repeat(dots - 1), relative)
          : relative) === module
      )
    })
    if (imported < 0) {
      continue
    }
    const used = lines.findIndex(
      (line, index) =>
        index !== imported &&
        !/^\s*(?:\/\/|#|\*)/.test(line) &&
        call.test(line),
    )
    if (used < 0) {
      continue
    }
    const first = /(?:expect|assert\.\w+)\(\s*$/.test(lines[used - 1] ?? '')
      ? used - 1
      : used
    candidates.push({
      path,
      line: first + 1,
      text: lines
        .slice(first, used + 5)
        .join('\n')
        .trim()
        .slice(0, 500),
      kind: testPath(path) ? 'test' : 'caller',
    })
  }
  return candidates
}

export function findEvidence(
  cwd: string,
  revision: string,
  unit: Unit,
): Evidence | undefined {
  return findEvidenceCandidates(cwd, revision, unit)[0]
}
