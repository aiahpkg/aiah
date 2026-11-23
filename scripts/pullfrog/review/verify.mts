// Replay a single changed expression under explicit JSON bindings. A result
// describes that expression, conditional on reaching it with those bindings.
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { parseAst } from 'rolldown/parseAst'

const unsupported = Symbol('unsupported expression')
type Statement = ReturnType<typeof parseAst>['body'][number]
type Expression = Extract<
  Statement,
  { type: 'ExpressionStatement' }
>['expression']

export function memberValue(
  node: Extract<Expression, { type: 'MemberExpression' }>,
  bindings: object,
): unknown {
  if (
    node.computed ||
    node.optional ||
    node.property.type !== 'Identifier' ||
    node.object.type === 'Super'
  ) {
    return unsupported
  }
  const value = evaluate(node.object, bindings)
  if (typeof value === 'string' && node.property.name === 'length') {
    return value.length
  }
  return value &&
    typeof value === 'object' &&
    Object.hasOwn(value, node.property.name)
    ? Reflect.get(value, node.property.name)
    : unsupported
}

export function conditionalValue(
  node: Extract<Expression, { type: 'ConditionalExpression' }>,
  bindings: object,
): unknown {
  const condition = evaluate(node.test, bindings)
  return condition === unsupported
    ? unsupported
    : evaluate(condition ? node.consequent : node.alternate, bindings)
}

export function unaryValue(
  node: Extract<Expression, { type: 'UnaryExpression' }>,
  bindings: object,
): unknown {
  const value = evaluate(node.argument, bindings)
  if (value !== unsupported && node.operator === '!') {
    return !value
  }
  return typeof value === 'number' && node.operator === '-'
    ? -value
    : unsupported
}

export function booleanCallValue(
  node: Extract<Expression, { type: 'CallExpression' }>,
  bindings: object,
): unknown {
  const arg = node.arguments[0]
  if (
    node.optional ||
    node.callee.type !== 'Identifier' ||
    node.callee.name !== 'Boolean' ||
    Object.hasOwn(bindings, 'Boolean') ||
    node.arguments.length !== 1 ||
    !arg ||
    arg.type === 'SpreadElement'
  ) {
    return unsupported
  }
  const value = evaluate(arg, bindings)
  return value === unsupported ? unsupported : Boolean(value)
}

export function logicalValue(
  node: Extract<Expression, { type: 'LogicalExpression' }>,
  bindings: object,
): unknown {
  const left = evaluate(node.left, bindings)
  if (left === unsupported) {
    return unsupported
  }
  switch (node.operator) {
    case '??':
      return left ?? evaluate(node.right, bindings)
    case '||':
      return left || evaluate(node.right, bindings)
    case '&&':
      return left && evaluate(node.right, bindings)
  }
  return unsupported
}

export function comparisonValue(
  node: Extract<Expression, { type: 'BinaryExpression' }>,
  bindings: object,
): unknown {
  if (node.left.type === 'PrivateIdentifier') {
    return unsupported
  }
  const left = evaluate(node.left, bindings)
  const right = evaluate(node.right, bindings)
  if (left === unsupported || right === unsupported) {
    return unsupported
  }
  if (node.operator === '===') {
    return left === right
  }
  if (node.operator === '!==') {
    return left !== right
  }
  if (typeof left === 'number' && typeof right === 'number') {
    switch (node.operator) {
      case '<':
        return left < right
      case '<=':
        return left <= right
      case '>':
        return left > right
      case '>=':
        return left >= right
    }
  }
  return unsupported
}

export function evaluate(node: Expression, bindings: object): unknown {
  switch (node.type) {
    case 'Identifier':
      return Object.hasOwn(bindings, node.name)
        ? Reflect.get(bindings, node.name)
        : unsupported
    case 'Literal':
      return node.value === null ||
        ['string', 'boolean'].includes(typeof node.value) ||
        Number.isFinite(node.value)
        ? node.value
        : unsupported
    case 'MemberExpression':
      return memberValue(node, bindings)
    case 'ConditionalExpression':
      return conditionalValue(node, bindings)
    case 'UnaryExpression':
      return unaryValue(node, bindings)
    case 'CallExpression':
      return booleanCallValue(node, bindings)
    case 'LogicalExpression':
      return logicalValue(node, bindings)
    case 'BinaryExpression':
      return comparisonValue(node, bindings)
  }
  return unsupported
}

export function jsResult(source: string, bindings: object): unknown {
  try {
    const program = parseAst('(' + source + '\n)')
    const statement = program.body[0]
    if (
      program.body.length === 1 &&
      statement?.type === 'ExpressionStatement'
    ) {
      return evaluate(statement.expression, bindings)
    }
  } catch {
    // A malformed or unsupported expression cannot supply verified evidence.
  }
  return unsupported
}

export function changedExpression(line: string, python: boolean) {
  const match = python
    ? /^(\s*)return\s+(.+?)\s*$/.exec(line)
    : /^(\s*)(return\s+|[A-Za-z_$][\w$]*\s*:\s*)(.+?)\s*$/.exec(line)
  if (!match) {
    return undefined
  }
  if (python) {
    return { indent: match[1], field: 'return', source: match[2]! }
  }
  const field = match[2]!.trim()
  const terminator = field === 'return' ? /;$/ : /,$/
  return { indent: match[1], field, source: match[3]!.replace(terminator, '') }
}

export function changedPair(patch: string, python: boolean) {
  const lines = patch.split(/\r?\n/)
  const header = lines.findIndex(line => line.startsWith('@@ '))
  const body = header === -1 ? lines : lines.slice(header + 1)
  if (body.some(line => line.startsWith('@@'))) {
    return undefined
  }
  const removed = body.filter(line => line.startsWith('-'))
  const added = body.filter(line => line.startsWith('+'))
  if (removed.length !== 1 || added.length !== 1) {
    return undefined
  }
  if (body.indexOf(added[0]!) !== body.indexOf(removed[0]!) + 1) {
    return undefined
  }
  const before = changedExpression(removed[0]!.slice(1), python)
  const after = changedExpression(added[0]!.slice(1), python)
  if (
    !before ||
    !after ||
    before.field !== after.field ||
    before.indent !== after.indent ||
    before.source.length > 2048 ||
    after.source.length > 2048
  ) {
    return undefined
  }
  return [before.source, after.source] as const
}

/**
 * Apply one reviewed hunk to its exact base snapshot without executing it.
 */
export function applySnapshotHunk(
  source: string,
  patch: string,
): string | undefined {
  const lines = patch.split(/\r?\n/)
  const header = /^@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@/.exec(
    lines[0] ?? '',
  )
  if (!header || lines.slice(1).some(line => line.startsWith('@@'))) {
    return undefined
  }
  const body = snapshotHunkLines(lines.slice(1))
  if (body === undefined) {
    return undefined
  }
  const { before, after } = body
  const sourceLines = source.split(/\r?\n/)
  const oldCount = Number(header[2] ?? '1')
  const newCount = Number(header[3] ?? '1')
  // A zero-length old range names the line before the insertion.
  const start = Number(header[1]) - Number(oldCount !== 0)
  const sourceCount =
    source.endsWith('\n') || source === ''
      ? sourceLines.length - 1
      : sourceLines.length
  if (
    start < 0 ||
    start + oldCount > sourceCount ||
    before.length !== oldCount ||
    after.length !== newCount ||
    sourceLines.slice(start, start + before.length).join('\n') !==
      before.join('\n')
  ) {
    return undefined
  }
  sourceLines.splice(start, before.length, ...after)
  return sourceLines.join('\n')
}

export function snapshotHunkLines(
  lines: string[],
): { before: string[]; after: string[] } | undefined {
  const before: string[] = []
  const after: string[] = []
  for (const line of lines) {
    if (!line || line === '\\ No newline at end of file') {
      continue
    }
    switch (line[0]) {
      case ' ':
        before.push(line.slice(1))
        after.push(line.slice(1))
        break
      case '-':
        before.push(line.slice(1))
        break
      case '+':
        after.push(line.slice(1))
        break
      default:
        return undefined
    }
  }
  return { before, after }
}

export function verifyCounterexample(
  patch: string,
  path: string,
  input: unknown,
): { before: unknown; after: unknown } | undefined {
  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    return undefined
  }
  const python = path.endsWith('.py')
  if (!python && !/\.[cm]?[jt]sx?$/.test(path)) {
    return undefined
  }
  const pair = changedPair(patch, python)
  if (!pair) {
    return undefined
  }
  const [before, after] = pair
  if (python) {
    const result = spawnSync(
      'python3',
      [
        '-I',
        '-S',
        fileURLToPath(new URL('./python-expression.py', import.meta.url)),
      ],
      {
        input: JSON.stringify({
          sources: [before, after],
          bindings: input,
        }),
        encoding: 'utf8',
        timeout: 2000,
        maxBuffer: 128 * 1024,
      },
    )
    return result.status === 0 ? JSON.parse(result.stdout) : undefined
  }
  const oldValue = jsResult(before, input)
  const newValue = jsResult(after, input)
  if (oldValue === unsupported || newValue === unsupported) {
    return undefined
  }
  return { before: oldValue, after: newValue }
}
