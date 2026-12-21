// Replay a single changed expression under explicit JSON bindings. A result
// describes that expression, conditional on reaching it with those bindings.
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import type { parseAst } from 'rolldown/parseAst'
import { arrayOperation } from './array-operation.mts'
import {
  child,
  children,
  flatArrayElements,
  fromString,
  identifier,
  literal,
  loadParseAst,
  numericOperation,
  singleSpreadOperand,
  spreadOperand,
} from './assertion.mts'
import {
  literalInteger,
  regexpPunctuation,
  stringOperation,
} from './string-operation.mts'

const unsupported = Symbol('unsupported expression')
const emptyReduction = Symbol('empty array reduction')

export interface ReplayResult {
  before: unknown
  after: unknown
  afterError?: 'TypeError'
}
type Statement = ReturnType<typeof parseAst>['body'][number]
type Expression = Extract<
  Statement,
  { type: 'ExpressionStatement' }
>['expression']

export function memberValue(
  node: Extract<Expression, { type: 'MemberExpression' }>,
  bindings: object,
): unknown {
  if (node.optional || node.object.type === 'Super') {
    return unsupported
  }
  const value = evaluate(node.object, bindings)
  if (node.computed) {
    return indexedValue(
      value,
      literalInteger(
        node.property as unknown as Parameters<typeof literalInteger>[0],
      ),
    )
  }
  if (node.property.type !== 'Identifier') {
    return unsupported
  }
  if (typeof value === 'string' && node.property.name === 'length') {
    return value.length
  }
  return value &&
    typeof value === 'object' &&
    Object.hasOwn(value, node.property.name)
    ? Reflect.get(value, node.property.name)
    : unsupported
}

export function indexedValue(
  value: unknown,
  index: number | undefined,
): unknown {
  if (index === undefined || index < 0) {
    return unsupported
  }
  if (typeof value === 'string') {
    return index < value.length ? value.charAt(index) : unsupported
  }
  return Array.isArray(value) && Object.hasOwn(value, index)
    ? value[index]
    : unsupported
}

export function stringCharacters(
  value: unknown,
): string[] | typeof unsupported {
  return typeof value === 'string' ? Array.from(value) : unsupported
}

export function isReplayArray(value: unknown): value is Array<string | number> {
  if (!Array.isArray(value) || value.length > 32) {
    return false
  }
  for (let index = 0; index < value.length; index++) {
    const item: unknown = value[index]
    if (
      !Object.hasOwn(value, index) ||
      (typeof item !== 'string' && !Number.isSafeInteger(item))
    ) {
      return false
    }
  }
  return true
}

export function spreadValue(
  value: unknown,
): Array<string | number> | typeof unsupported {
  return isReplayArray(value) ? [...value] : stringCharacters(value)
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

export function extremumValue(
  method: 'min' | 'max',
  left: unknown,
  argument:
    | Extract<Expression, { type: 'CallExpression' }>['arguments'][number]
    | undefined,
  bindings: object,
): unknown {
  if (!argument || argument.type === 'SpreadElement') {
    return unsupported
  }
  const right = evaluate(argument, bindings)
  return typeof left === 'number' &&
    Number.isFinite(left) &&
    typeof right === 'number' &&
    Number.isFinite(right)
    ? Math[method](left, right)
    : unsupported
}

export function numericCallValue(
  node: Extract<Expression, { type: 'CallExpression' }>,
  bindings: object,
): unknown {
  const operation = numericOperation(
    node.callee as unknown as Parameters<typeof numericOperation>[0],
  )
  const arg = node.arguments[0]
  if (
    !operation ||
    node.optional ||
    node.arguments.length !== operation.arity ||
    !arg ||
    arg.type === 'SpreadElement' ||
    Object.hasOwn(bindings, operation.receiver)
  ) {
    return unsupported
  }
  const value = evaluate(arg, bindings)
  if (value === unsupported) {
    return unsupported
  }
  switch (operation.method) {
    case 'isInteger':
      return Number.isInteger(value)
    case 'isNaN':
      return Number.isNaN(value)
    case 'min':
    case 'max':
      return extremumValue(operation.method, value, node.arguments[1], bindings)
    case 'floor':
      return typeof value === 'number' &&
        Number.isSafeInteger(Math.floor(value))
        ? Math.floor(value)
        : unsupported
  }
}

export function memberCallValue(
  node: Extract<Expression, { type: 'CallExpression' }>,
  bindings: object,
  observeThrow = false,
): unknown {
  const callee = node.callee as unknown as Parameters<typeof child>[0]
  if (node.optional || callee.computed || callee.optional) {
    return unsupported
  }
  const args = children(
    node as unknown as Parameters<typeof child>[0],
    'arguments',
  )
  const method = identifier(child(callee, 'property'))
  const receiver = child(callee, 'object')
  const array = arrayOperation(method, receiver, args)
  if (array) {
    return replayArrayOperation(array, bindings, observeThrow)
  }
  const operation = stringOperation(method, receiver, args)
  if (!operation) {
    if (
      fromString(callee) &&
      args?.length === 1 &&
      !Object.hasOwn(bindings, 'Array')
    ) {
      return stringCharacters(
        evaluate(args[0] as unknown as Expression, bindings),
      )
    }
    return numericCallValue(node, bindings)
  }
  return replayStringOperation(operation, bindings)
}

export function replayArrayOperation(
  operation: NonNullable<ReturnType<typeof arrayOperation>>,
  bindings: object,
  observeThrow = false,
): unknown {
  if (operation.method === 'reduce') {
    const result = replayArrayReduction(
      operation.receiver,
      operation.initial,
      bindings,
    )
    return result === emptyReduction && !observeThrow ? unsupported : result
  }
  if (operation.method === 'join') {
    const value = evaluate(
      operation.receiver as unknown as Expression,
      bindings,
    )
    return isReplayArray(value) ? value.join(operation.separator) : unsupported
  }
  // Only fresh array literals can be sorted. Never mutate the test bindings.
  const values: unknown[] = []
  for (const element of operation.operands) {
    const spread = spreadOperand(element)
    const value = evaluate(
      (spread ?? element) as unknown as Expression,
      bindings,
    )
    if (spread) {
      const spreadValues = spreadValue(value)
      if (
        spreadValues === unsupported ||
        values.length + spreadValues.length > 32
      ) {
        return unsupported
      }
      values.push(...spreadValues)
    } else {
      values.push(value)
    }
  }
  if (!isReplayArray(values)) {
    return unsupported
  }
  if (!operation.numeric) {
    return values.toSorted()
  }
  return values.every(value => typeof value === 'number')
    ? values.toSorted((left, right) => left - right)
    : unsupported
}

export function replayArrayReduction(
  receiver: NonNullable<ReturnType<typeof child>>,
  initial: ReturnType<typeof child>,
  bindings: object,
): unknown {
  const values = evaluate(receiver as unknown as Expression, bindings)
  if (
    !isReplayArray(values) ||
    !values.every(item => typeof item === 'number')
  ) {
    return unsupported
  }
  if (!initial && values.length === 0) {
    return emptyReduction
  }
  const start = initial
    ? evaluate(initial as unknown as Expression, bindings)
    : values[0]
  if (typeof start !== 'number' || !Number.isSafeInteger(start)) {
    return unsupported
  }
  let sum: unknown = start
  for (const value of initial ? values : values.slice(1)) {
    sum = arithmeticValue('+', sum, value)
  }
  return sum
}

export function replayStringOperation(
  operation: NonNullable<ReturnType<typeof stringOperation>>,
  bindings: object,
): unknown {
  const { expression, method } = operation
  const value =
    expression && evaluate(expression as unknown as Expression, bindings)
  if (typeof value !== 'string') {
    return unsupported
  }
  switch (method) {
    case 'prefix':
      return value.startsWith(operation.pattern)
    case 'indexOf':
      return value.indexOf(operation.pattern)
    case 'split':
      return value.split(operation.pattern)
    case 'slice': {
      const offsets = operation.offsets.map(offset =>
        evaluate(offset as unknown as Expression, bindings),
      )
      return offsets.every(Number.isSafeInteger)
        ? value.slice(offsets[0] as number, offsets[1] as number | undefined)
        : unsupported
    }
    case 'normalize':
      return value.normalize(operation.form)
    case 'escape-regexp-punctuation':
      return value.replaceAll(regexpPunctuation, String.raw`\$&`)
    case 'replace':
      if (operation.anchored) {
        return value.startsWith(operation.pattern)
          ? operation.replacement + value.slice(operation.pattern.length)
          : value
      }
      return value.replaceAll(operation.pattern, operation.replacement)
  }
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
  if (node.operator === '+' || node.operator === '%' || node.operator === '/') {
    return arithmeticValue(node.operator, left, right)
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

export function arithmeticValue(
  operator: '+' | '%' | '/',
  left: unknown,
  right: unknown,
): unknown {
  if (
    operator === '+' &&
    typeof left === 'string' &&
    typeof right === 'string'
  ) {
    return left + right
  }
  if (
    typeof left !== 'number' ||
    typeof right !== 'number' ||
    !Number.isSafeInteger(left) ||
    !Number.isSafeInteger(right)
  ) {
    return unsupported
  }
  if (operator === '/') {
    return right === 0 ? unsupported : left / right
  }
  const result = operator === '+' ? left + right : left % right
  return Number.isSafeInteger(result) ? result : unsupported
}

export function flatArrayValue(
  node: Parameters<typeof flatArrayElements>[0],
  bindings: object,
): unknown {
  const elements = flatArrayElements(node)
  if (!elements) {
    return unsupported
  }
  const values = elements.map(element =>
    evaluate(element as unknown as Expression, bindings),
  )
  return values.every(
    value =>
      value === null ||
      typeof value === 'string' ||
      typeof value === 'boolean' ||
      Number.isFinite(value),
  )
    ? values
    : unsupported
}

export function evaluate(
  node: Expression,
  bindings: object,
  observeThrow = false,
): unknown {
  switch (node.type) {
    case 'Identifier':
      return Object.hasOwn(bindings, node.name)
        ? Reflect.get(bindings, node.name)
        : unsupported
    case 'Literal': {
      const value = literal(node as unknown as Parameters<typeof literal>[0])
      return value === undefined ? unsupported : value
    }
    case 'ArrayExpression': {
      const array = node as unknown as Parameters<typeof singleSpreadOperand>[0]
      const spread = singleSpreadOperand(array)
      return spread
        ? spreadValue(evaluate(spread as unknown as Expression, bindings))
        : flatArrayValue(array, bindings)
    }
    case 'MemberExpression':
      return memberValue(node, bindings)
    case 'ConditionalExpression':
      return conditionalValue(node, bindings)
    case 'UnaryExpression':
      return unaryValue(node, bindings)
    case 'CallExpression':
      return node.callee.type === 'MemberExpression'
        ? memberCallValue(node, bindings, observeThrow)
        : booleanCallValue(node, bindings)
    case 'LogicalExpression':
      return logicalValue(node, bindings)
    case 'BinaryExpression':
      return comparisonValue(node, bindings)
  }
  return unsupported
}

export function jsResult(source: string, bindings: object): unknown {
  const parseAst = loadParseAst()
  try {
    const program = parseAst('(' + source + '\n)')
    const statement = program.body[0]
    if (
      program.body.length === 1 &&
      statement?.type === 'ExpressionStatement'
    ) {
      return evaluate(statement.expression, bindings, true)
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
): ReplayResult | undefined {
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
  return verifyExpressions(pair, path, input)
}

export function verifyExpressions(
  pair: readonly [string, string],
  path: string,
  input: object,
): ReplayResult | undefined {
  const python = path.endsWith('.py')
  if (pair.some(source => source.length > 2048)) {
    return undefined
  }
  const [before, after] = pair
  if (python) {
    const result = spawnSync(
      'python3',
      [
        '-I',
        '-S',
        fileURLToPath(new URL('./python/expression.py', import.meta.url)),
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
  if (
    oldValue === unsupported ||
    oldValue === emptyReduction ||
    newValue === unsupported
  ) {
    return undefined
  }
  if (newValue === emptyReduction) {
    return { before: oldValue, after: undefined, afterError: 'TypeError' }
  }
  return { before: oldValue, after: newValue }
}
