import { createRequire } from 'node:module'
import { posix } from 'node:path'
import type { parseAst as ParseAst } from 'rolldown/parseAst'

import { arrayOperation } from './array-operation.mts'
import { literalInteger, stringOperation } from './string-operation.mts'

let cachedParseAst: typeof ParseAst | undefined
export function loadParseAst(): typeof ParseAst {
  if (!cachedParseAst) {
    const loaded = (
      createRequire(import.meta.url)('rolldown/parseAst') as {
        parseAst?: unknown
      }
    )?.parseAst
    if (typeof loaded !== 'function') {
      throw new TypeError(
        'Expected "rolldown/parseAst" to export a parseAst function.',
      )
    }
    cachedParseAst = loaded as typeof ParseAst
  }
  return cachedParseAst
}

type AstNode = { type: string; [key: string]: unknown }
type Program = ReturnType<typeof ParseAst>

export const replayBuiltins = new Set(['Array', 'Boolean', 'Math', 'Number'])

export function isNode(value: unknown): value is AstNode {
  return (
    typeof value === 'object' &&
    value !== null &&
    'type' in value &&
    typeof value.type === 'string'
  )
}

export function child(node: AstNode, key: string): AstNode | undefined {
  const value = node[key]
  return isNode(value) ? value : undefined
}

export function children(node: AstNode, key: string): AstNode[] | undefined {
  const value = node[key]
  return Array.isArray(value) && value.every(isNode) ? value : undefined
}

export function literal(node: AstNode | undefined): unknown {
  if (node?.type !== 'Literal') {
    return undefined
  }
  const value = node.value
  return value === null ||
    (['string', 'number', 'boolean'].includes(typeof value) &&
      (typeof value !== 'number' || Number.isFinite(value)))
    ? value
    : undefined
}

export function flatArrayElements(
  node: AstNode | undefined,
): AstNode[] | undefined {
  if (node?.type !== 'ArrayExpression') {
    return undefined
  }
  const elements = children(node, 'elements')
  return elements &&
    elements.length <= 32 &&
    elements.every(element => element.type !== 'ArrayExpression')
    ? elements
    : undefined
}

export function literalArray(node: AstNode | undefined): unknown[] | undefined {
  const elements = flatArrayElements(node)
  if (!elements) {
    return undefined
  }
  const values = elements.map(literal)
  return values.includes(undefined) ? undefined : values
}

export function numericOperation(node: AstNode | undefined) {
  if (
    node?.type !== 'MemberExpression' ||
    node.computed !== false ||
    node.optional === true
  ) {
    return undefined
  }
  const receiver = identifier(child(node, 'object'))
  const method = identifier(child(node, 'property'))
  if (receiver === 'Number' && (method === 'isInteger' || method === 'isNaN')) {
    return { receiver, method, arity: 1 }
  }
  if (receiver === 'Math' && method === 'floor') {
    return { receiver, method, arity: 1 }
  }
  if (receiver === 'Math' && (method === 'min' || method === 'max')) {
    return { receiver, method, arity: 2 }
  }
  return undefined
}

export function fromString(node: AstNode | undefined): boolean {
  return (
    node?.type === 'MemberExpression' &&
    node.computed === false &&
    node.optional !== true &&
    identifier(child(node, 'object')) === 'Array' &&
    identifier(child(node, 'property')) === 'from'
  )
}

export function spreadOperand(
  spread: AstNode | undefined,
): AstNode | undefined {
  const operand = spread?.type === 'SpreadElement' && child(spread, 'argument')
  return operand &&
    (operand.type === 'Identifier' ||
      (operand.type === 'Literal' && typeof operand.value === 'string'))
    ? operand
    : undefined
}

export function singleSpreadOperand(node: AstNode): AstNode | undefined {
  const elements = children(node, 'elements')
  return elements?.length === 1 ? spreadOperand(elements[0]) : undefined
}

// oxlint-disable-next-line complexity -- expression grammar must reject every unsupported AST node.
export function safeExpression(
  node: AstNode | undefined,
  names: Set<string>,
): boolean {
  if (!node) {
    return false
  }
  const left = child(node, 'left'),
    right = child(node, 'right')
  switch (node.type) {
    case 'Identifier':
      return typeof node.name === 'string' && names.has(node.name)
    case 'Literal':
      return literal(node) !== undefined || node.value === null
    case 'ArrayExpression':
      return (
        flatArrayElements(node)?.every(element =>
          safeExpression(element, names),
        ) === true || safeExpression(singleSpreadOperand(node), names)
      )
    case 'MemberExpression': {
      const property = child(node, 'property')
      if (node.computed === true) {
        const index = literalInteger(property)
        return (
          node.optional !== true &&
          index !== undefined &&
          index >= 0 &&
          safeExpression(child(node, 'object'), names)
        )
      }
      return (
        node.computed === false &&
        node.optional !== true &&
        property?.type === 'Identifier' &&
        property.name === 'length' &&
        safeExpression(child(node, 'object'), names)
      )
    }
    case 'UnaryExpression':
      return (
        ['!', '-'].includes(String(node.operator)) &&
        safeExpression(child(node, 'argument'), names)
      )
    case 'BinaryExpression':
      return (
        ['===', '!==', '<', '<=', '>', '>=', '+', '%', '/'].includes(
          String(node.operator),
        ) &&
        safeExpression(left, names) &&
        safeExpression(right, names)
      )
    case 'LogicalExpression':
      return (
        ['&&', '||', '??'].includes(String(node.operator)) &&
        safeExpression(left, names) &&
        safeExpression(right, names)
      )
    case 'ConditionalExpression':
      return (
        safeExpression(child(node, 'test'), names) &&
        safeExpression(child(node, 'consequent'), names) &&
        safeExpression(child(node, 'alternate'), names)
      )
    case 'CallExpression': {
      const callee = child(node, 'callee'),
        args = children(node, 'arguments')
      if (node.optional === true) {
        return false
      }
      const member =
        callee?.type === 'MemberExpression' &&
        callee.computed === false &&
        callee.optional !== true
      const method = member ? identifier(child(callee, 'property')) : undefined
      const receiver = member ? child(callee, 'object') : undefined
      const array = arrayOperation(method, receiver, args)
      if (array) {
        if (array.method === 'sort') {
          return array.operands.every(operand =>
            safeExpression(spreadOperand(operand) ?? operand, names),
          )
        }
        return (
          safeExpression(array.receiver, names) &&
          (array.method === 'join' ||
            !array.initial ||
            safeExpression(array.initial, names))
        )
      }
      const string = stringOperation(method, receiver, args)
      if (string) {
        return (
          safeExpression(string.expression, names) &&
          (string.method !== 'slice' ||
            string.offsets.every(offset => safeExpression(offset, names)))
        )
      }
      const numeric = numericOperation(callee)
      return (
        (identifier(callee) === 'Boolean' ||
          (!names.has('Array') && fromString(callee)) ||
          (numeric !== undefined && !names.has(numeric.receiver))) &&
        args?.length === (numeric?.arity ?? 1) &&
        args.every(arg => safeExpression(arg, names))
      )
    }
    default:
      return false
  }
}

export function parse(source: string, filename: string): Program | undefined {
  const parseAst = loadParseAst()
  const lang = filename.endsWith('.tsx')
    ? 'tsx'
    : filename.endsWith('.jsx')
      ? 'jsx'
      : /\.[cm]?ts$/.test(filename)
        ? 'ts'
        : 'js'
  try {
    return parseAst(source, { lang }, filename)
  } catch {
    return undefined
  }
}

export function exactSpecifier(testPath: string, target: string): string {
  const relative = posix.relative(posix.dirname(testPath), target)
  return relative.startsWith('.') ? relative : `./${relative}`
}

// oxlint-disable-next-line complexity -- every accepted branch is a pure return/guard; fail closed otherwise.
export function returnFlow(
  source: string,
  statements: AstNode[],
  names: Set<string>,
  condition?: { name: string; expression: string },
): string | undefined {
  if (!statements.length) {
    return undefined
  }
  const first = statements[0]!
  if (first.type === 'ReturnStatement' && statements.length === 1) {
    const expression = child(first, 'argument')
    return safeExpression(expression, names) &&
      typeof expression?.start === 'number' &&
      typeof expression.end === 'number'
      ? source.slice(expression.start, expression.end)
      : undefined
  }
  if (first.type !== 'IfStatement' || child(first, 'alternate')) {
    return undefined
  }
  const test = child(first, 'test')
  const consequent = child(first, 'consequent')
  const branch =
    consequent?.type === 'BlockStatement'
      ? children(consequent, 'body')
      : consequent
        ? [consequent]
        : undefined
  const branchReturn = branch?.[0]
  const branchValue =
    branchReturn?.type === 'ReturnStatement'
      ? child(branchReturn, 'argument')
      : undefined
  const fallback = returnFlow(source, statements.slice(1), names, condition)
  const conditionExpression =
    condition && identifier(test) === condition.name
      ? condition.expression
      : undefined
  if (
    !test ||
    (conditionExpression === undefined && !safeExpression(test, names)) ||
    branch?.length !== 1 ||
    !safeExpression(branchValue, names) ||
    typeof test.start !== 'number' ||
    typeof test.end !== 'number' ||
    typeof branchValue?.start !== 'number' ||
    typeof branchValue.end !== 'number' ||
    fallback === undefined
  ) {
    return undefined
  }
  return (
    '(' +
    (conditionExpression ?? source.slice(test.start, test.end)) +
    ') ? (' +
    source.slice(branchValue.start, branchValue.end) +
    ') : (' +
    fallback +
    ')'
  )
}

type Binding = { local: string; imported: string }
type SuiteBindings = {
  functionName: string
  testName: string
  assertionName: string
  style: 'node' | 'vitest'
}

export function identifier(node: AstNode | undefined): string | undefined {
  return node?.type === 'Identifier' && typeof node.name === 'string'
    ? node.name
    : undefined
}

export function importBindings(node: AstNode): Binding[] | undefined {
  if (
    node.type !== 'ImportDeclaration' ||
    node.importKind === 'type' ||
    children(node, 'attributes')?.length !== 0
  ) {
    return undefined
  }
  const result: Binding[] = []
  for (const part of children(node, 'specifiers') ?? []) {
    const local = identifier(child(part, 'local'))
    const imported =
      part.type === 'ImportDefaultSpecifier'
        ? 'default'
        : part.type === 'ImportSpecifier' && part.importKind !== 'type'
          ? identifier(child(part, 'imported'))
          : undefined
    if (!local || !imported) {
      return undefined
    }
    result.push({ local, imported })
  }
  return result.length ? result : undefined
}

// oxlint-disable-next-line complexity -- recognize literal CommonJS bindings without accepting computed names or executable patterns.
export function requireBinding(
  node: AstNode,
): { specifier: string; binding: Binding; argument: AstNode } | undefined {
  const declaration = children(node, 'declarations')
  const item = declaration?.[0]
  const init = item && child(item, 'init')
  const arg = init && children(init, 'arguments')
  const specifier = literal(arg?.[0])
  const pattern = item && child(item, 'id')
  if (
    node.type !== 'VariableDeclaration' ||
    node.kind !== 'const' ||
    declaration?.length !== 1 ||
    init?.type !== 'CallExpression' ||
    init.optional === true ||
    identifier(child(init, 'callee')) !== 'require' ||
    arg?.length !== 1 ||
    typeof specifier !== 'string' ||
    !pattern
  ) {
    return undefined
  }
  const direct = identifier(pattern)
  if (direct && !['require', 'module', 'exports'].includes(direct)) {
    return {
      specifier,
      binding: { local: direct, imported: 'default' },
      argument: arg[0]!,
    }
  }
  const properties = children(pattern, 'properties')
  const property = properties?.[0]
  if (
    pattern.type !== 'ObjectPattern' ||
    properties?.length !== 1 ||
    property?.type !== 'Property' ||
    property.computed !== false
  ) {
    return undefined
  }
  const imported = identifier(child(property, 'key'))
  const local = identifier(child(property, 'value'))
  return imported && local && !['require', 'module', 'exports'].includes(local)
    ? { specifier, binding: { local, imported }, argument: arg[0]! }
    : undefined
}

export function moduleBinding(
  node: AstNode,
  specifier: string,
  name: string,
): string | undefined {
  if (
    node.type === 'ImportDeclaration' &&
    literal(child(node, 'source')) === specifier
  ) {
    return importBindings(node)?.find(binding => binding.imported === name)
      ?.local
  }
  const required = requireBinding(node)
  return required?.specifier === specifier &&
    required.binding.imported === 'default'
    ? required.binding.local
    : undefined
}

// oxlint-disable-next-line complexity -- require the complete CommonJS module.exports assignment shape.
export function exportedFunction(
  top: AstNode[],
  filename: string,
): AstNode | undefined {
  const first = top[0]
  if (!filename.endsWith('.cjs')) {
    return top.length === 1 &&
      first?.type === 'ExportNamedDeclaration' &&
      first.exportKind !== 'type'
      ? child(first, 'declaration')
      : undefined
  }
  const statement = top[1]
  const assignment = statement && child(statement, 'expression')
  const left = assignment && child(assignment, 'left')
  const name = first && identifier(child(first, 'id'))
  return top.length === 2 &&
    name &&
    !['require', 'module', 'exports'].includes(name) &&
    first?.type === 'FunctionDeclaration' &&
    statement?.type === 'ExpressionStatement' &&
    assignment?.type === 'AssignmentExpression' &&
    assignment.operator === '=' &&
    left?.type === 'MemberExpression' &&
    left.computed === false &&
    identifier(child(left, 'object')) === 'module' &&
    identifier(child(left, 'property')) === 'exports' &&
    identifier(child(assignment, 'right')) === name
    ? first
    : undefined
}

// oxlint-disable-next-line complexity -- check runner, target, and assertion bindings against their exact module specifiers.
export function suiteBindings(
  declarations: AstNode[],
  moduleSpecifier: string,
  fnName: string,
  commonjs: boolean,
): SuiteBindings | undefined {
  const sources = new Map<string, Binding[]>()
  for (const node of declarations) {
    const required = commonjs ? requireBinding(node) : undefined
    const source = commonjs
      ? required?.specifier
      : literal(child(node, 'source'))
    const bindings = commonjs
      ? required && [required.binding]
      : importBindings(node)
    if (typeof source !== 'string' || !bindings || sources.has(source)) {
      return undefined
    }
    sources.set(source, bindings)
  }
  const target = sources.get(moduleSpecifier)
  if (
    target?.length !== 1 ||
    target[0]?.imported !== (commonjs ? 'default' : fnName)
  ) {
    return undefined
  }
  const functionName = target[0].local
  const vitest = sources.get('vitest')
  if (!commonjs && sources.size === 2 && vitest?.length === 2) {
    const testName = vitest.find(binding =>
      ['it', 'test'].includes(binding.imported),
    )?.local
    const assertionName = vitest.find(
      binding => binding.imported === 'expect',
    )?.local
    if (testName && assertionName) {
      return { functionName, testName, assertionName, style: 'vitest' }
    }
    return undefined
  }
  const runner = sources.get('node:test')
  const assert = sources.get('node:assert/strict')
  if (
    sources.size !== 3 ||
    runner?.length !== 1 ||
    assert?.length !== 1 ||
    !['it', 'test'].includes(runner[0]!.imported) ||
    assert[0]!.imported !== 'default'
  ) {
    return undefined
  }
  return {
    functionName,
    testName: runner[0]!.local,
    assertionName: assert[0]!.local,
    style: 'node',
  }
}

// oxlint-disable-next-line complexity -- check both matcher chains without allowing modifiers or optional calls.
export function assertionArguments(
  assertion: AstNode | undefined,
  bindings: SuiteBindings,
): [AstNode, AstNode, boolean] | undefined {
  if (assertion?.type !== 'CallExpression' || assertion.optional === true) {
    return undefined
  }
  const member = child(assertion, 'callee')
  if (
    member?.type !== 'MemberExpression' ||
    member.computed !== false ||
    member.optional === true
  ) {
    return undefined
  }
  const matcher = identifier(child(member, 'property'))
  const subject = child(member, 'object')
  const args = children(assertion, 'arguments')
  if (bindings.style === 'node') {
    return identifier(subject) === bindings.assertionName &&
      ['equal', 'strictEqual', 'deepStrictEqual'].includes(matcher ?? '') &&
      args?.length === 2
      ? [args[0]!, args[1]!, matcher === 'deepStrictEqual']
      : undefined
  }
  const expectArgs = subject && children(subject, 'arguments')
  if (
    !['toBe', 'toEqual'].includes(matcher ?? '') ||
    args?.length !== 1 ||
    subject?.type !== 'CallExpression' ||
    subject.optional === true ||
    identifier(child(subject, 'callee')) !== bindings.assertionName ||
    expectArgs?.length !== 1
  ) {
    return undefined
  }
  return [expectArgs[0]!, args[0]!, false]
}

// oxlint-disable-next-line complexity -- the verifier accepts one exported pure function with positional inputs.
export function readPureFunction(path: string, source: string) {
  const implementation = parse(source, path)
  if (!implementation) {
    return undefined
  }
  const fn = exportedFunction(implementation.body as unknown as AstNode[], path)
  if (
    fn?.type !== 'FunctionDeclaration' ||
    fn.async === true ||
    fn.generator === true
  ) {
    return undefined
  }
  const fnName = child(fn, 'id'),
    params = children(fn, 'params'),
    body = child(fn, 'body'),
    statements = body && children(body, 'body')
  if (
    fnName?.type !== 'Identifier' ||
    typeof fnName.name !== 'string' ||
    replayBuiltins.has(fnName.name) ||
    !params ||
    params.length < 1 ||
    params.some(p => p.type !== 'Identifier' || typeof p.name !== 'string') ||
    !statements ||
    statements.length < 1
  ) {
    return undefined
  }
  const parameters = params.map(p => p.name as string)
  const names = new Set(parameters)
  const expression = returnFlow(source, statements, names)
  if (names.size !== params.length || names.has('Boolean') || !expression) {
    return undefined
  }
  return { name: fnName.name, parameters, expression }
}

/**
 * Extracts a witness from a pure exported function and a literal
 * assertion from a recognized runner.
 */
// oxlint-disable-next-line complexity -- fail closed at each grammar boundary.
export function singleAssertionWitness(
  path: string,
  testPath: string,
  source: string,
  test: string,
):
  | {
      name: string
      input: Record<string, unknown>
      expected: unknown
      expression: string
      line: number
      runner?: 'vitest'
    }
  | undefined {
  const commonjs = path.endsWith('.cjs')
  if (
    !/\.(?:mts|mjs|cjs)$/.test(path) ||
    !/\.(?:mts|mjs|cjs)$/.test(testPath) ||
    commonjs !== testPath.endsWith('.cjs') ||
    /[?#%\\]/.test(path) ||
    /[?#%\\]/.test(testPath)
  ) {
    return undefined
  }
  const implementation = readPureFunction(path, source)
  const suite = parse(test, testPath)
  if (!implementation || !suite) {
    return undefined
  }
  const { name, parameters, expression } = implementation

  const top = suite.body as unknown as AstNode[]
  const declarations = top.filter(
    n => n.type === (commonjs ? 'VariableDeclaration' : 'ImportDeclaration'),
  )
  if (top.length !== declarations.length + 1) {
    return undefined
  }
  const bindings = suiteBindings(
    declarations,
    exactSpecifier(testPath, path),
    name,
    commonjs,
  )
  if (
    !bindings ||
    new Set([bindings.testName, bindings.functionName, bindings.assertionName])
      .size !== 3
  ) {
    return undefined
  }
  const callStatement = top.find(n => n.type === 'ExpressionStatement')
  const call = callStatement && child(callStatement, 'expression')
  const callee = call && child(call, 'callee'),
    args = call && children(call, 'arguments')
  const title = args?.[0]
  if (
    call?.type !== 'CallExpression' ||
    callee?.type !== 'Identifier' ||
    callee.name !== bindings.testName ||
    call.optional === true ||
    args?.length !== 2 ||
    title?.type !== 'Literal' ||
    typeof title.value !== 'string'
  ) {
    return undefined
  }
  const callback = args[1]
  const callbackBody = callback && child(callback, 'body')
  const callbackStatements = callbackBody && children(callbackBody, 'body')
  if (
    !callback ||
    (callback.type !== 'ArrowFunctionExpression' &&
      callback.type !== 'FunctionExpression') ||
    callback.async === true ||
    callback.generator === true ||
    child(callback, 'id') ||
    children(callback, 'params')?.length !== 0 ||
    (callbackBody?.type === 'BlockStatement' &&
      (callbackStatements?.length !== 1 ||
        callbackStatements[0]?.type !== 'ExpressionStatement'))
  ) {
    return undefined
  }
  const assertion =
    callbackBody?.type === 'BlockStatement'
      ? child(callbackStatements![0]!, 'expression')
      : callbackBody
  const assertionArgs = assertionArguments(assertion, bindings)
  if (!assertion || !assertionArgs) {
    return undefined
  }
  const actual = assertionArgs[0],
    actualCallee = actual && child(actual, 'callee'),
    actualArgs = actual && children(actual, 'arguments')
  const expectedNode = assertionArgs[1]
  const expected =
    assertionArgs[2] && expectedNode.type === 'ArrayExpression'
      ? literalArray(expectedNode)
      : literal(expectedNode)
  if (
    actual?.type !== 'CallExpression' ||
    actualCallee?.type !== 'Identifier' ||
    actualCallee.name !== bindings.functionName ||
    actual.optional === true ||
    actualArgs?.length !== parameters.length ||
    expected === undefined
  ) {
    return undefined
  }
  const input: Record<string, unknown> = {}
  for (let i = 0; i < parameters.length; i++) {
    const argument = actualArgs[i]
    const value =
      argument?.type === 'ArrayExpression'
        ? literalArray(argument)
        : literal(argument)
    if (value === undefined) {
      return undefined
    }
    Object.defineProperty(input, parameters[i]!, { value, enumerable: true })
  }
  const assertionStart = assertion.start
  if (typeof assertionStart !== 'number') {
    return undefined
  }
  return {
    name,
    input,
    expected,
    expression,
    line: test.slice(0, assertionStart).split('\n').length,
    ...(bindings.style === 'vitest' ? { runner: 'vitest' as const } : {}),
  }
}

export function assertionWitnesses(
  path: string,
  testPath: string,
  source: string,
  test: string,
) {
  const suite = parse(test, testPath)
  if (!suite || suite.body.length > 15) {
    return []
  }
  const top = suite.body as unknown as AstNode[]
  const calls = top.filter(node => node.type === 'ExpressionStatement')
  const declarationType = testPath.endsWith('.cjs')
    ? 'VariableDeclaration'
    : 'ImportDeclaration'
  if (
    calls.length < 1 ||
    top.some(
      node =>
        node.type !== declarationType && node.type !== 'ExpressionStatement',
    )
  ) {
    return []
  }
  const witnesses: Array<
    NonNullable<ReturnType<typeof singleAssertionWitness>>
  > = []
  for (const selected of calls) {
    const start = selected.start
    const end = selected.end
    if (typeof start !== 'number' || typeof end !== 'number') {
      return []
    }
    let isolated = test
    for (const other of calls) {
      if (other === selected) {
        continue
      }
      const otherStart = other.start
      const otherEnd = other.end
      if (typeof otherStart !== 'number' || typeof otherEnd !== 'number') {
        return []
      }
      isolated =
        isolated.slice(0, otherStart) +
        isolated.slice(otherStart, otherEnd).replaceAll(/[^\n]/g, ' ') +
        isolated.slice(otherEnd)
    }
    const witness = singleAssertionWitness(path, testPath, source, isolated)
    // Every test in a multi-test file must fit the narrow grammar before any
    // one of its assertions can count as evidence.
    if (!witness) {
      return []
    }
    witnesses.push(witness)
  }
  return witnesses
}

export function assertionWitness(
  path: string,
  testPath: string,
  source: string,
  test: string,
) {
  return assertionWitnesses(path, testPath, source, test)[0]
}

/**
 * Recognize an unchanged, one-hop exported function that only forwards args.
 */
// oxlint-disable-next-line complexity -- validate the whole one-hop AST shape before trusting caller tests.
export function callerPassthrough(
  callerPath: string,
  targetPath: string,
  source: string,
): { callerName: string; targetName: string } | undefined {
  const commonjs = callerPath.endsWith('.cjs')
  if (
    !/\.(?:mts|mjs|cjs)$/.test(callerPath) ||
    /[?#%\\]/.test(callerPath) ||
    commonjs !== targetPath.endsWith('.cjs')
  ) {
    return undefined
  }
  const program = parse(source, callerPath)
  const top = program?.body as unknown as AstNode[] | undefined
  const loader = top?.[0]
  if (!loader || !top) {
    return undefined
  }
  const specifier = exactSpecifier(callerPath, targetPath)
  const required = commonjs ? requireBinding(loader) : undefined
  const imports = commonjs
    ? required?.specifier === specifier &&
      required.binding.imported === 'default' && [required.binding]
    : literal(child(loader, 'source')) === specifier && importBindings(loader)
  const binding = imports && imports.length === 1 ? imports[0] : undefined
  const fn = exportedFunction(top.slice(1), callerPath)
  const fnName = fn && child(fn, 'id')
  const params = fn && children(fn, 'params')
  const body = fn && child(fn, 'body')
  const statements = body && children(body, 'body')
  const returned = statements?.[0]
  const call =
    returned?.type === 'ReturnStatement'
      ? child(returned, 'argument')
      : undefined
  const callee = call && child(call, 'callee')
  const args = call && children(call, 'arguments')
  if (
    !binding ||
    (!commonjs && binding.imported === 'default') ||
    fn?.type !== 'FunctionDeclaration' ||
    fn.async === true ||
    fn.generator === true ||
    typeof fnName?.name !== 'string' ||
    !params ||
    params.some(
      parameter =>
        parameter.type !== 'Identifier' ||
        typeof parameter.name !== 'string' ||
        parameter.name === binding.local,
    ) ||
    new Set(params.map(parameter => parameter.name)).size !== params.length ||
    statements?.length !== 1 ||
    returned?.type !== 'ReturnStatement' ||
    call?.type !== 'CallExpression' ||
    call.optional === true ||
    callee?.type !== 'Identifier' ||
    callee.name !== binding.local ||
    args?.length !== params.length ||
    args.some(
      (argument, index) =>
        argument.type !== 'Identifier' || argument.name !== params[index]?.name,
    )
  ) {
    return undefined
  }
  return { callerName: String(fnName.name), targetName: binding.imported }
}

// oxlint-disable-next-line complexity -- rewrite only one exact named import after AST validation.
export function passthroughTestSource(
  callerPath: string,
  targetPath: string,
  callerName: string,
  targetName: string,
  testPath: string,
  testSource: string,
): string | undefined {
  const program = parse(testSource, testPath)
  if (!program) {
    return undefined
  }
  if (callerPath.endsWith('.cjs')) {
    if (!testPath.endsWith('.cjs') || !targetPath.endsWith('.cjs')) {
      return undefined
    }
    const matches = (program.body as unknown as AstNode[])
      .map(requireBinding)
      .filter(node => node?.specifier === exactSpecifier(testPath, callerPath))
    const match = matches[0]
    const start = match?.argument.start
    const end = match?.argument.end
    if (
      matches.length !== 1 ||
      match?.binding.imported !== 'default' ||
      typeof start !== 'number' ||
      typeof end !== 'number'
    ) {
      return undefined
    }
    return (
      testSource.slice(0, start) +
      JSON.stringify(exactSpecifier(testPath, targetPath)) +
      '\n'.repeat(testSource.slice(start, end).split('\n').length - 1) +
      testSource.slice(end)
    )
  }
  const declarations = (program.body as unknown as AstNode[]).filter(
    node =>
      node.type === 'ImportDeclaration' &&
      child(node, 'source')?.value === exactSpecifier(testPath, callerPath),
  )
  if (declarations.length !== 1) {
    return undefined
  }
  const declaration = declarations[0]!
  const specifiers = children(declaration, 'specifiers')
  const specifier = specifiers?.[0]
  const imported = specifier && child(specifier, 'imported')
  const local = specifier && child(specifier, 'local')
  const start = declaration.start
  const end = declaration.end
  if (
    specifiers?.length !== 1 ||
    specifier?.type !== 'ImportSpecifier' ||
    imported?.type !== 'Identifier' ||
    imported.name !== callerName ||
    local?.type !== 'Identifier' ||
    typeof local.name !== 'string' ||
    declaration.importKind === 'type' ||
    specifier.importKind === 'type' ||
    children(declaration, 'attributes')?.length !== 0 ||
    typeof start !== 'number' ||
    typeof end !== 'number'
  ) {
    return undefined
  }
  const alias =
    targetName === local.name ? targetName : `${targetName} as ${local.name}`
  const replacement =
    `import { ${alias} } from ${JSON.stringify(exactSpecifier(testPath, targetPath))}` +
    '\n'.repeat(testSource.slice(start, end).split('\n').length - 1)
  return testSource.slice(0, start) + replacement + testSource.slice(end)
}
