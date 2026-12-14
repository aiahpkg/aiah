import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

export type PortName = 'rust' | 'typescript' | 'go' | 'cpp'
export const PORT_NAMES: readonly PortName[] = [
  'rust',
  'typescript',
  'go',
  'cpp',
]

export type LockstepIssueKind =
  | 'schema'
  | 'coverage'
  | 'reference'
  | 'rejected-reintroduced'
  | 'drift'

export interface LockstepIssue {
  kind: LockstepIssueKind
  file: string
  rowId?: string
  port?: PortName
  message: string
}

export interface LockstepValidationOptions {
  strictBucketA?: boolean
}

export interface LockstepValidationReport {
  filesChecked: number
  rowsChecked: number
  errors: LockstepIssue[]
  rejectedViolations: LockstepIssue[]
  warnings: LockstepIssue[]
}

interface PortEntry {
  status?: unknown
  reason?: unknown
  path?: unknown
  note?: unknown
}

interface MatrixRow {
  id?: unknown
  name?: unknown
  description?: unknown
  category?: unknown
  ports?: Record<string, PortEntry>
  assertions?: unknown
  matrix_files?: unknown
}

interface MatrixDocument {
  area?: unknown
  rows?: unknown
}

interface ParsedMatrix {
  file: string
  doc: MatrixDocument
  rows: MatrixRow[]
  rowIds: Set<string>
}

const MATRIX_DIR = '.vowen/lockstep'
const SINGLE_LOCKSTEP_FILE = '.vowen/lockstep.json'
const LEGACY_MATRIX_DIR = 'conformance/matrix'
const MODULES_FILE = 'modules.json'
const KEBAB_CASE_RE = /^[a-z][a-z0-9]*(?:-[a-zA-Z0-9]+)*$/

const WASM_FLAT_EXPORTS: Readonly<Record<string, string>> = {
  'export-parse': 'parse',
  'export-version': 'version',
  'export-is-valid': 'is_valid',
  'export-simple': 'simple',
  'export-walk': 'walk',
  'export-full': 'full',
  'export-recursive': 'recursive',
  'export-findAll': 'findAll',
  'export-countNodes': 'countNodes',
  'export-fullAncestor': 'fullAncestor',
  'export-findNodeAt': 'findNodeAt',
  'export-findNodeAround': 'findNodeAround',
  'export-findNodeAfter': 'findNodeAfter',
  'export-findNodeBefore': 'findNodeBefore',
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

function readCached(
  root: string,
  relPath: string,
  cache: Map<string, string | null>,
): string | null {
  if (cache.has(relPath)) {
    return cache.get(relPath) ?? null
  }
  const abs = resolve(root, relPath)
  const content = existsSync(abs) ? readFileSync(abs, 'utf8') : null
  cache.set(relPath, content)
  return content
}

interface DiscoveredLockstep {
  matrixRoot: string
  files: string[]
  singleFile: boolean
}

function discoverLockstepLayout(
  root: string,
  errors: LockstepIssue[],
): DiscoveredLockstep {
  const legacyDir = resolve(root, LEGACY_MATRIX_DIR)
  if (existsSync(legacyDir)) {
    errors.push({
      kind: 'schema',
      file: LEGACY_MATRIX_DIR,
      message: `Legacy lockstep directory "${LEGACY_MATRIX_DIR}" is disallowed; store lockstep data under "${MATRIX_DIR}/" (or "${SINGLE_LOCKSTEP_FILE}" for a single file)`,
    })
  }
  const dirRoot = resolve(root, MATRIX_DIR)
  const singleFilePath = resolve(root, SINGLE_LOCKSTEP_FILE)
  const hasDir = existsSync(dirRoot)
  const hasSingle = existsSync(singleFilePath)

  if (hasDir && hasSingle) {
    errors.push({
      kind: 'schema',
      file: SINGLE_LOCKSTEP_FILE,
      message: `Found both "${SINGLE_LOCKSTEP_FILE}" and "${MATRIX_DIR}/"; use "${SINGLE_LOCKSTEP_FILE}" for a single config or "${MATRIX_DIR}/*" for multiple files`,
    })
  }
  if (hasDir) {
    const entries = readdirSync(dirRoot).toSorted()
    for (const entry of entries) {
      if (!entry.endsWith('.json')) {
        errors.push({
          kind: 'schema',
          file: `${MATRIX_DIR}/${entry}`,
          message: `Unexpected non-JSON file "${entry}" in ${MATRIX_DIR}/; keep documentation under docs/ and keep ${MATRIX_DIR}/ JSON-only`,
        })
      }
    }
    const files = entries.filter(name => name.endsWith('.json'))
    if (!files.includes(MODULES_FILE)) {
      errors.push({
        kind: 'coverage',
        file: MODULES_FILE,
        message: `Missing required inventory matrix: ${MODULES_FILE}`,
      })
    }
    return { matrixRoot: dirRoot, files, singleFile: false }
  }
  if (hasSingle) {
    return {
      matrixRoot: resolve(root, '.vowen'),
      files: ['lockstep.json'],
      singleFile: true,
    }
  }
  errors.push({
    kind: 'schema',
    file: MATRIX_DIR,
    message: `Missing lockstep configuration: expected "${MATRIX_DIR}/" or "${SINGLE_LOCKSTEP_FILE}"`,
  })
  return { matrixRoot: dirRoot, files: [], singleFile: false }
}

function validatePortEntry(
  file: string,
  rowId: string,
  category: unknown,
  port: PortName,
  entry: unknown,
  errors: LockstepIssue[],
): void {
  if (!isPlainObject(entry)) {
    errors.push({
      kind: 'schema',
      file,
      rowId,
      port,
      message: `Port "${port}" must be an object`,
    })
    return
  }
  const { status, reason } = entry
  if (status !== 'implemented' && status !== 'opt-out') {
    errors.push({
      kind: 'schema',
      file,
      rowId,
      port,
      message: `Port "${port}" has invalid status ${JSON.stringify(status)}; expected "implemented" or "opt-out"`,
    })
    return
  }
  if (status === 'opt-out' && !isNonEmptyString(reason)) {
    errors.push({
      kind: 'schema',
      file,
      rowId,
      port,
      message: `Port "${port}" has status "opt-out" without a non-empty reason`,
    })
  }
  if (category === 'rejected' && status !== 'opt-out') {
    errors.push({
      kind: 'rejected-reintroduced',
      file,
      rowId,
      port,
      message: `Rejected anti-pattern row "${rowId}" must remain "opt-out" in port "${port}", found "${status}"`,
    })
  }
  if (
    category !== 'rejected' &&
    status === 'opt-out' &&
    isNonEmptyString(reason) &&
    /^correctly clear\b/i.test(reason.trim())
  ) {
    errors.push({
      kind: 'schema',
      file,
      rowId,
      port,
      message: `Non-rejected row "${rowId}" in port "${port}" uses "opt-out" with "${reason.trim()}" — satisfied invariants/policies must use status "implemented"`,
    })
  }
}

function validateRowId(
  file: string,
  typed: MatrixRow,
  index: number,
  seenIds: Set<string>,
  errors: LockstepIssue[],
): string {
  const rowId = isNonEmptyString(typed.id) ? typed.id : `<row#${index}>`
  if (!isNonEmptyString(typed.id) || !KEBAB_CASE_RE.test(typed.id)) {
    errors.push({
      kind: 'schema',
      file,
      rowId,
      message: `Row id ${JSON.stringify(typed.id)} must be non-empty kebab-case`,
    })
    return rowId
  }
  if (seenIds.has(typed.id)) {
    errors.push({
      kind: 'schema',
      file,
      rowId,
      message: `Duplicate row id "${typed.id}"`,
    })
    return rowId
  }
  seenIds.add(typed.id)
  return rowId
}

function validateRowAssertions(
  file: string,
  rowId: string,
  typed: MatrixRow,
  errors: LockstepIssue[],
): void {
  if (file === MODULES_FILE) {
    const valid =
      Array.isArray(typed.matrix_files) &&
      typed.matrix_files.length > 0 &&
      typed.matrix_files.every(item => isNonEmptyString(item))
    if (!valid) {
      errors.push({
        kind: 'schema',
        file,
        rowId,
        message: `Modules row "${rowId}" must have a non-empty string array "matrix_files"`,
      })
    }
    return
  }
  if (!Array.isArray(typed.assertions)) {
    errors.push({
      kind: 'schema',
      file,
      rowId,
      message: `Row "${rowId}" must have an "assertions" array`,
    })
  }
}

function validateRowPorts(
  file: string,
  rowId: string,
  typed: MatrixRow,
  errors: LockstepIssue[],
): void {
  if (!isPlainObject(typed.ports)) {
    errors.push({
      kind: 'schema',
      file,
      rowId,
      message: `Row "${rowId}" missing "ports" object`,
    })
    return
  }
  let implementedCount = 0
  let validPortCount = 0
  for (const port of PORT_NAMES) {
    if (!Object.hasOwn(typed.ports, port)) {
      errors.push({
        kind: 'schema',
        file,
        rowId,
        port,
        message: `Row "${rowId}" missing required port key "${port}"`,
      })
      continue
    }
    const entry = typed.ports[port]
    validatePortEntry(file, rowId, typed.category, port, entry, errors)
    if (
      isPlainObject(entry) &&
      (entry.status === 'implemented' || entry.status === 'opt-out')
    ) {
      validPortCount += 1
      if (entry.status === 'implemented') {
        implementedCount += 1
      }
    }
  }
  if (
    typed.category !== 'rejected' &&
    validPortCount === PORT_NAMES.length &&
    implementedCount === 0
  ) {
    errors.push({
      kind: 'schema',
      file,
      rowId,
      message: `Row "${rowId}" is "opt-out" in all ports; speculative unbuilt ideas do not belong in lock-step matrices`,
    })
  }
}

function validateRow(
  file: string,
  row: unknown,
  index: number,
  seenIds: Set<string>,
  errors: LockstepIssue[],
): MatrixRow | null {
  if (!isPlainObject(row)) {
    errors.push({
      kind: 'schema',
      file,
      message: `Row at index ${index} must be an object`,
    })
    return null
  }
  const typed = row as MatrixRow
  const rowId = validateRowId(file, typed, index, seenIds, errors)
  for (const field of ['name', 'description', 'category'] as const) {
    if (!isNonEmptyString(typed[field])) {
      errors.push({
        kind: 'schema',
        file,
        rowId,
        message: `Row "${rowId}" missing non-empty "${field}"`,
      })
    }
  }
  validateRowAssertions(file, rowId, typed, errors)
  validateRowPorts(file, rowId, typed, errors)
  return typed
}

function parseAndValidateFile(
  matrixRoot: string,
  file: string,
  errors: LockstepIssue[],
): ParsedMatrix | null {
  let raw: unknown
  try {
    raw = JSON.parse(readFileSync(resolve(matrixRoot, file), 'utf8'))
  } catch (error) {
    errors.push({
      kind: 'schema',
      file,
      message: `Invalid JSON: ${error instanceof Error ? error.message : String(error)}`,
    })
    return null
  }
  if (!isPlainObject(raw)) {
    errors.push({
      kind: 'schema',
      file,
      message: 'Top-level JSON value must be an object',
    })
    return null
  }
  const doc = raw as MatrixDocument
  if (!isNonEmptyString(doc.area)) {
    errors.push({
      kind: 'schema',
      file,
      message: 'Missing non-empty top-level "area" string',
    })
  }
  if (!Array.isArray(doc.rows) || doc.rows.length === 0) {
    errors.push({
      kind: 'schema',
      file,
      message: 'Top-level "rows" must be a non-empty array',
    })
    return { file, doc, rows: [], rowIds: new Set() }
  }

  const rowIds = new Set<string>()
  const rows: MatrixRow[] = []
  for (let i = 0, { length } = doc.rows; i < length; i += 1) {
    const validated = validateRow(file, doc.rows[i], i, rowIds, errors)
    if (validated) {
      rows.push(validated)
    }
  }
  return { file, doc, rows, rowIds }
}

function validateModuleCoverage(
  files: string[],
  parsedByFile: Map<string, ParsedMatrix>,
  errors: LockstepIssue[],
): void {
  const modulesMatrix = parsedByFile.get(MODULES_FILE)
  if (!modulesMatrix) {
    return
  }
  const covered = new Set<string>()
  for (const row of modulesMatrix.rows) {
    if (!Array.isArray(row.matrix_files)) {
      continue
    }
    const rowId = isNonEmptyString(row.id) ? row.id : undefined
    for (const target of row.matrix_files) {
      if (typeof target !== 'string') {
        continue
      }
      covered.add(target)
      if (!parsedByFile.has(target)) {
        errors.push({
          kind: 'coverage',
          file: MODULES_FILE,
          rowId,
          message: `Module "${rowId ?? 'unknown'}" references missing matrix file "${target}"`,
        })
      }
    }
  }
  for (const file of files) {
    if (file !== MODULES_FILE && !covered.has(file)) {
      errors.push({
        kind: 'coverage',
        file: MODULES_FILE,
        message: `Matrix file "${file}" is not covered by ${MODULES_FILE}`,
      })
    }
  }
}

function validateSingleReference(
  file: string,
  rowId: string | undefined,
  assertion: Record<string, unknown>,
  parsedByFile: Map<string, ParsedMatrix>,
  errors: LockstepIssue[],
): void {
  const target = assertion.target
  if (!isNonEmptyString(target)) {
    errors.push({
      kind: 'reference',
      file,
      rowId,
      message: 'Reference assertion missing non-empty "target"',
    })
    return
  }
  const hashIdx = target.indexOf('#')
  const targetFile = hashIdx === -1 ? target : target.slice(0, hashIdx)
  const targetId = hashIdx === -1 ? undefined : target.slice(hashIdx + 1)
  const targetMatrix = parsedByFile.get(targetFile)
  if (!targetMatrix) {
    errors.push({
      kind: 'reference',
      file,
      rowId,
      message: `Broken reference target "${target}": file "${targetFile}" not found`,
    })
    return
  }
  if (
    targetId !== undefined &&
    (!targetId || !targetMatrix.rowIds.has(targetId))
  ) {
    errors.push({
      kind: 'reference',
      file,
      rowId,
      message: `Broken reference target "${target}": row "${targetId}" not found in ${targetFile}`,
    })
  }
}

function validateReferencesAndCoverage(
  files: string[],
  parsedByFile: Map<string, ParsedMatrix>,
  errors: LockstepIssue[],
): void {
  validateModuleCoverage(files, parsedByFile, errors)
  for (const [file, matrix] of parsedByFile) {
    for (const row of matrix.rows) {
      if (!Array.isArray(row.assertions)) {
        continue
      }
      const rowId = isNonEmptyString(row.id) ? row.id : undefined
      for (const assertion of row.assertions) {
        if (isPlainObject(assertion) && assertion.kind === 'reference') {
          validateSingleReference(file, rowId, assertion, parsedByFile, errors)
        }
      }
    }
  }
}

function parseEnumBlock(
  content: string,
  blockPattern: RegExp,
  linePattern: RegExp,
): Map<string, number> | null {
  const match = blockPattern.exec(content)
  if (!match?.[1]) {
    return null
  }
  const map = new Map<string, number>()
  for (const rawLine of match[1].split('\n')) {
    const clean = rawLine.replace(/\/\/.*$/, '').trim()
    const item = linePattern.exec(clean)
    if (item?.[1] && item[2]) {
      map.set(item[1], Number(item[2]))
    }
  }
  return map
}

function compareDiscriminantMaps(
  baseline: Map<string, number>,
  other: Map<string, number>,
  port: PortName,
  errors: LockstepIssue[],
): void {
  for (const [name, value] of baseline) {
    const otherValue = other.get(name)
    if (otherValue !== value) {
      errors.push({
        kind: 'drift',
        file: 'ast-stable.json',
        rowId: 'kind-discriminant-lock',
        port,
        message: `NodeKind::${name} discriminant mismatch: Rust=${value}, ${port}=${otherValue ?? 'missing'}`,
      })
    }
  }
  for (const [name, value] of other) {
    if (!baseline.has(name)) {
      errors.push({
        kind: 'drift',
        file: 'ast-stable.json',
        rowId: 'kind-discriminant-lock',
        port,
        message: `NodeKind::${name}=${value} exists in ${port} but is missing from Rust`,
      })
    }
  }
}

function verifyMatrixDiscriminantAssertions(
  astMatrix: ParsedMatrix,
  rsKinds: Map<string, number>,
  errors: LockstepIssue[],
): void {
  for (const rowId of [
    'kind-discriminant-lock',
    'tsrx-kind-discriminant-lock',
  ]) {
    const row = astMatrix.rows.find(r => r.id === rowId)
    if (!row || !Array.isArray(row.assertions)) {
      continue
    }
    for (const assertion of row.assertions) {
      if (
        !isPlainObject(assertion) ||
        assertion.kind !== 'discriminant' ||
        typeof assertion.name !== 'string' ||
        typeof assertion.expect !== 'number' ||
        assertion.name.includes('::')
      ) {
        continue
      }
      const actual = rsKinds.get(assertion.name)
      if (actual !== assertion.expect) {
        errors.push({
          kind: 'drift',
          file: 'ast-stable.json',
          rowId,
          port: 'rust',
          message: `Matrix discriminant ${assertion.name}=${assertion.expect} mismatches compact_ast.rs (${actual ?? 'missing'})`,
        })
      }
    }
  }
}

function verifyPortDiscriminants(
  rsKinds: Map<string, number>,
  port: PortName,
  content: string | null,
  blockPattern: RegExp,
  linePattern: RegExp,
  errors: LockstepIssue[],
): void {
  if (!content) {
    return
  }
  const portKinds = parseEnumBlock(content, blockPattern, linePattern)
  if (!portKinds || portKinds.size === 0) {
    errors.push({
      kind: 'drift',
      file: 'ast-stable.json',
      rowId: 'kind-discriminant-lock',
      port,
      message: `Failed to parse ${port} NodeKind enum`,
    })
    return
  }
  compareDiscriminantMaps(rsKinds, portKinds, port, errors)
}

function verifyNodeKindDiscriminants(
  root: string,
  parsedByFile: Map<string, ParsedMatrix>,
  cache: Map<string, string | null>,
  errors: LockstepIssue[],
): void {
  const astMatrix = parsedByFile.get('ast-stable.json')
  const lockRow = astMatrix?.rows.find(r => r.id === 'kind-discriminant-lock')
  if (!astMatrix || !lockRow?.ports) {
    return
  }
  const rsContent = readCached(
    root,
    'lang/rs/crates/ast/src/compact_ast.rs',
    cache,
  )
  if (!rsContent) {
    return
  }
  const rsKinds = parseEnumBlock(
    rsContent,
    /pub enum NodeKind\s*\{([\s\S]*?)\n\}/,
    /^([A-Za-z0-9_]+)\s*=\s*(\d+)\s*,?$/,
  )
  if (!rsKinds || rsKinds.size === 0) {
    errors.push({
      kind: 'drift',
      file: 'ast-stable.json',
      rowId: 'kind-discriminant-lock',
      port: 'rust',
      message: 'Failed to parse Rust NodeKind enum from compact_ast.rs',
    })
    return
  }

  verifyMatrixDiscriminantAssertions(astMatrix, rsKinds, errors)

  if (lockRow.ports.go?.status === 'implemented') {
    verifyPortDiscriminants(
      rsKinds,
      'go',
      readCached(root, 'lang/go/src/ast/compact_ast.go', cache),
      /type NodeKind uint16[\s\S]*?const\s*\(([\s\S]*?)\n\)/,
      /^NodeKind([A-Za-z0-9_]+)\s+NodeKind\s*=\s*(\d+)$/,
      errors,
    )
  }
  if (lockRow.ports.cpp?.status === 'implemented') {
    verifyPortDiscriminants(
      rsKinds,
      'cpp',
      readCached(root, 'lang/cpp/src/ast/compact_ast.hpp', cache),
      /enum class NodeKind\s*:\s*uint16_t\s*\{([\s\S]*?)\n\};/,
      /^([A-Za-z0-9_]+)\s*=\s*(\d+)\s*,?$/,
      errors,
    )
  }
}

function isImplemented(row: MatrixRow | undefined, port: PortName): boolean {
  return row?.ports?.[port]?.status === 'implemented'
}

interface SymbolRule {
  file: string
  rowId: string
  port: PortName
  sourcePath: string
  pattern: string | RegExp
  bucketA?: boolean
  missingDetail: string
}

function checkSymbolRules(
  root: string,
  parsedByFile: Map<string, ParsedMatrix>,
  cache: Map<string, string | null>,
  options: LockstepValidationOptions,
  rules: readonly SymbolRule[],
  errors: LockstepIssue[],
  warnings: LockstepIssue[],
): void {
  for (const rule of rules) {
    const matrix = parsedByFile.get(rule.file)
    const row = matrix?.rows.find(r => r.id === rule.rowId)
    if (!isImplemented(row, rule.port)) {
      continue
    }
    const content = readCached(root, rule.sourcePath, cache)
    if (content === null) {
      continue
    }
    const matched =
      typeof rule.pattern === 'string'
        ? content.includes(rule.pattern)
        : rule.pattern.test(content)
    if (!matched) {
      const target = rule.bucketA && !options.strictBucketA ? warnings : errors
      target.push({
        kind: 'drift',
        file: rule.file,
        rowId: rule.rowId,
        port: rule.port,
        message: rule.missingDetail,
      })
    }
  }
}

function buildSurfaceSymbolRules(): SymbolRule[] {
  const rules: SymbolRule[] = []
  for (const [rowId, exportName] of Object.entries(WASM_FLAT_EXPORTS)) {
    rules.push(
      {
        file: 'wasm.json',
        rowId,
        port: 'go',
        sourcePath: 'lang/go/src/wasm/main.go',
        pattern: `"${exportName}"`,
        missingDetail: `Go WASM marks "${rowId}" implemented, but "${exportName}" is missing from lang/go/src/wasm/main.go`,
      },
      {
        file: 'wasm.json',
        rowId,
        port: 'cpp',
        sourcePath: 'lang/cpp/src/wasm/wasm_bindings.cpp',
        pattern: `"${exportName}"`,
        missingDetail: `C++ WASM marks "${rowId}" implemented, but "${exportName}" is missing from lang/cpp/src/wasm/wasm_bindings.cpp`,
      },
    )
  }

  const asbsplRe = /ASBSPL|'A',\s*'S',\s*'B',\s*'S',\s*'P',\s*'L'/
  rules.push(
    {
      file: 'wasm.json',
      rowId: 'aqs-bindings',
      port: 'go',
      sourcePath: 'lang/go/src/wasm/main.go',
      pattern: '"aqs_match"',
      bucketA: true,
      missingDetail:
        'Go WASM marks "aqs-bindings" implemented, pending Bucket A aqs_match export in lang/go/src/wasm/main.go',
    },
    {
      file: 'wasm.json',
      rowId: 'aqs-bindings',
      port: 'cpp',
      sourcePath: 'lang/cpp/src/wasm/wasm_bindings.cpp',
      pattern: '"aqs_match"',
      bucketA: true,
      missingDetail:
        'C++ WASM marks "aqs-bindings" implemented, pending Bucket A aqs_match export in lang/cpp/src/wasm/wasm_bindings.cpp',
    },
    {
      file: 'lsp.json',
      rowId: 'did-save',
      port: 'go',
      sourcePath: 'lang/go/src/lsp/server.go',
      pattern: '"textDocument/didSave"',
      missingDetail:
        'Go LSP marks "did-save" implemented, but "textDocument/didSave" is missing from lang/go/src/lsp/server.go',
    },
    {
      file: 'lsp.json',
      rowId: 'did-save',
      port: 'cpp',
      sourcePath: 'lang/cpp/src/lsp/lsp_server.cpp',
      pattern: '"textDocument/didSave"',
      missingDetail:
        'C++ LSP marks "did-save" implemented, but "textDocument/didSave" is missing from lang/cpp/src/lsp/lsp_server.cpp',
    },
    {
      file: 'lsp.json',
      rowId: 'initialize-pre-init-rejection',
      port: 'go',
      sourcePath: 'lang/go/src/lsp/server.go',
      pattern: '-32002',
      bucketA: true,
      missingDetail:
        'Go LSP marks "initialize-pre-init-rejection" implemented, pending Bucket A -32002 guard in lang/go/src/lsp/server.go',
    },
    {
      file: 'lsp.json',
      rowId: 'initialize-pre-init-rejection',
      port: 'cpp',
      sourcePath: 'lang/cpp/src/lsp/lsp_server.cpp',
      pattern: '-32002',
      bucketA: true,
      missingDetail:
        'C++ LSP marks "initialize-pre-init-rejection" implemented, pending Bucket A -32002 guard in lang/cpp/src/lsp/lsp_server.cpp',
    },
    {
      file: 'cache.json',
      rowId: 'asbspl-magic-header',
      port: 'go',
      sourcePath: 'lang/go/src/lexer/token_cache.go',
      pattern: asbsplRe,
      missingDetail:
        'Go cache marks "asbspl-magic-header" implemented, but ASBSPL is missing from lang/go/src/lexer/token_cache.go',
    },
    {
      file: 'cache.json',
      rowId: 'asbspl-magic-header',
      port: 'cpp',
      sourcePath: 'lang/cpp/src/ast/ast_cache.cpp',
      pattern: asbsplRe,
      missingDetail:
        'C++ cache marks "asbspl-magic-header" implemented, but ASBSPL is missing from lang/cpp/src/ast/ast_cache.cpp',
    },
    {
      file: 'ids.json',
      rowId: 'txt-uses-node-end-reliable',
      port: 'go',
      sourcePath: 'lang/go/src/ids/flavors.go',
      pattern: /TxtI[dD]ForNode/,
      bucketA: true,
      missingDetail:
        'Go ids marks "txt-uses-node-end-reliable" implemented, pending Bucket A TxtIDForNode in lang/go/src/ids/flavors.go',
    },
    {
      file: 'ids.json',
      rowId: 'txt-uses-node-end-reliable',
      port: 'cpp',
      sourcePath: 'lang/cpp/src/ids/flavors.hpp',
      pattern: 'txt_id_for_node',
      bucketA: true,
      missingDetail:
        'C++ ids marks "txt-uses-node-end-reliable" implemented, pending Bucket A txt_id_for_node in lang/cpp/src/ids/flavors.hpp',
    },
    {
      file: 'ids.json',
      rowId: 'diff-positioned',
      port: 'go',
      sourcePath: 'lang/go/src/ids/diff.go',
      pattern: 'DiffPositioned',
      bucketA: true,
      missingDetail:
        'Go ids marks "diff-positioned" implemented, pending Bucket A DiffPositioned in lang/go/src/ids/diff.go',
    },
    {
      file: 'ids.json',
      rowId: 'diff-positioned',
      port: 'cpp',
      sourcePath: 'lang/cpp/src/ids/diff.hpp',
      pattern: 'diff_positioned',
      bucketA: true,
      missingDetail:
        'C++ ids marks "diff-positioned" implemented, pending Bucket A diff_positioned in lang/cpp/src/ids/diff.hpp',
    },
    {
      file: 'ast-stable.json',
      rowId: 'binary-ast-flag-utf16',
      port: 'go',
      sourcePath: 'lang/go/src/ast/compact_transfer.go',
      pattern: /FLAG_UTF16|BinaryASTFlagUTF16/i,
      bucketA: true,
      missingDetail:
        'Go ast marks "binary-ast-flag-utf16" implemented, pending Bucket A FLAG_UTF16 in lang/go/src/ast/compact_transfer.go',
    },
    {
      file: 'ast-stable.json',
      rowId: 'binary-ast-flag-utf16',
      port: 'cpp',
      sourcePath: 'lang/cpp/src/ast/compact_transfer.cpp',
      pattern: 'FLAG_UTF16',
      bucketA: true,
      missingDetail:
        'C++ ast marks "binary-ast-flag-utf16" implemented, pending Bucket A FLAG_UTF16 in lang/cpp/src/ast/compact_transfer.cpp',
    },
    {
      file: 'ast-stable.json',
      rowId: 'binary-ast-flag-ident-syms',
      port: 'go',
      sourcePath: 'lang/go/src/ast/compact_transfer.go',
      pattern: /FLAG_IDENT_SYMS|BinaryASTFlagIdentSyms/i,
      bucketA: true,
      missingDetail:
        'Go ast marks "binary-ast-flag-ident-syms" implemented, pending Bucket A FLAG_IDENT_SYMS in lang/go/src/ast/compact_transfer.go',
    },
    {
      file: 'ast-stable.json',
      rowId: 'binary-ast-flag-ident-syms',
      port: 'cpp',
      sourcePath: 'lang/cpp/src/ast/compact_transfer.cpp',
      pattern: 'FLAG_IDENT_SYMS',
      bucketA: true,
      missingDetail:
        'C++ ast marks "binary-ast-flag-ident-syms" implemented, pending Bucket A FLAG_IDENT_SYMS in lang/cpp/src/ast/compact_transfer.cpp',
    },
  )

  return rules
}

function verifySurfaceSymbols(
  root: string,
  parsedByFile: Map<string, ParsedMatrix>,
  cache: Map<string, string | null>,
  options: LockstepValidationOptions,
  errors: LockstepIssue[],
  warnings: LockstepIssue[],
): void {
  checkSymbolRules(
    root,
    parsedByFile,
    cache,
    options,
    buildSurfaceSymbolRules(),
    errors,
    warnings,
  )
}

/**
 * Validate all lockstep language-parity matrices against schema,
 * cross-reference, anti-pattern, and live source-backed symbol invariants.
 */
export function validateLockstepMatrices(
  root: string,
  options: LockstepValidationOptions = {},
): LockstepValidationReport {
  const errors: LockstepIssue[] = []
  const warnings: LockstepIssue[] = []
  const { matrixRoot, files, singleFile } = discoverLockstepLayout(root, errors)
  const parsedByFile = new Map<string, ParsedMatrix>()
  let rowsChecked = 0

  for (const file of files) {
    const parsed = parseAndValidateFile(matrixRoot, file, errors)
    if (parsed) {
      parsedByFile.set(file, parsed)
      rowsChecked += parsed.rows.length
    }
  }

  if (!singleFile) {
    validateReferencesAndCoverage(files, parsedByFile, errors)
  } else {
    for (const [file, matrix] of parsedByFile) {
      for (const row of matrix.rows) {
        if (!Array.isArray(row.assertions)) {
          continue
        }
        const rowId = isNonEmptyString(row.id) ? row.id : undefined
        for (const assertion of row.assertions) {
          if (isPlainObject(assertion) && assertion.kind === 'reference') {
            validateSingleReference(
              file,
              rowId,
              assertion,
              parsedByFile,
              errors,
            )
          }
        }
      }
    }
  }

  const fileCache = new Map<string, string | null>()
  verifyNodeKindDiscriminants(root, parsedByFile, fileCache, errors)
  verifySurfaceSymbols(root, parsedByFile, fileCache, options, errors, warnings)

  const rejectedViolations = errors.filter(
    issue => issue.kind === 'rejected-reintroduced',
  )
  return {
    filesChecked: files.length,
    rowsChecked,
    errors,
    rejectedViolations,
    warnings,
  }
}

/**
 * Run lockstep validation, print diagnostics, and return exit code: 0 on pass,
 * 1 on schema/coverage/reference/drift violation, 2 on rejected-anti-pattern
 * violation.
 */
export function runLockstepCheck(
  root: string,
  options: LockstepValidationOptions = {},
): number {
  const report = validateLockstepMatrices(root, options)
  for (const warning of report.warnings) {
    console.warn(`[warn:${warning.kind}] ${warning.file}: ${warning.message}`)
  }
  for (const error of report.errors) {
    console.error(`[${error.kind}] ${error.file}: ${error.message}`)
  }
  if (report.rejectedViolations.length > 0) {
    return 2
  }
  if (report.errors.length > 0) {
    return 1
  }
  console.log(
    `lockstep check passed: ${report.filesChecked} matrix files, ${report.rowsChecked} rows verified (${report.warnings.length} pending Bucket A warnings).`,
  )
  return 0
}
