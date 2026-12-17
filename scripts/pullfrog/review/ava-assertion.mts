// Recognize package-root functions and literal AVA checks. Neither
// the package entry point nor the test runner is executed.
import {
  child,
  children,
  identifier,
  importBindings,
  isNode,
  literal,
  parse,
  replayBuiltins,
  returnFlow,
  safeExpression,
} from './assertion.mts'
import type { assertionWitnesses } from './assertion.mts'

type Node = Parameters<typeof child>[0]

export function moduleExports(node: Node | undefined): boolean {
  return (
    node?.type === 'MemberExpression' &&
    node.computed === false &&
    identifier(child(node, 'object')) === 'module' &&
    identifier(child(node, 'property')) === 'exports'
  )
}

export function commonjsExport(
  node: Node | undefined,
  defaultAlias = false,
): Node | undefined {
  const assignment = node && child(node, 'expression')
  const left = assignment && child(assignment, 'left')
  if (
    node?.type !== 'ExpressionStatement' ||
    assignment?.type !== 'AssignmentExpression' ||
    assignment.operator !== '=' ||
    !left
  ) {
    return undefined
  }
  const matches = defaultAlias
    ? left.type === 'MemberExpression' &&
      left.computed === false &&
      identifier(child(left, 'property')) === 'default' &&
      moduleExports(child(left, 'object'))
    : moduleExports(left)
  return matches ? child(assignment, 'right') : undefined
}

export function soleConstant(node: Node | undefined) {
  if (node?.type !== 'VariableDeclaration' || node.kind !== 'const') {
    return undefined
  }
  const bindings = children(node, 'declarations')
  const binding = bindings?.[0]
  const name = binding && identifier(child(binding, 'id'))
  const value = binding && child(binding, 'init')
  return bindings?.length === 1 && name && value ? { name, value } : undefined
}

// oxlint-disable-next-line complexity -- validate a single synchronous default export and its exact parameter binding.
export function readAvaEsm(source: string, declaration: Node | undefined) {
  const fn =
    declaration?.type === 'ExportDefaultDeclaration' &&
    child(declaration, 'declaration')
  if (!fn || fn.type !== 'FunctionDeclaration' || fn.async || fn.generator) {
    return undefined
  }
  const name = identifier(child(fn, 'id'))
  const params = children(fn, 'params')
  const parameter = identifier(params?.[0])
  const body = child(fn, 'body')
  const statements = body && children(body, 'body')
  if (
    !name ||
    !parameter ||
    params?.length !== 1 ||
    !statements?.length ||
    [name, parameter].some(binding => replayBuiltins.has(binding))
  ) {
    return undefined
  }
  const expression = avaEsmExpression(source, statements, parameter)
  return expression
    ? { name, parameter, expression, esm: true, stringsOnly: false }
    : undefined
}

export function avaEsmExpression(
  source: string,
  statements: Node[],
  parameter: string,
) {
  const names = new Set([parameter])
  const local = soleConstant(statements[0])
  if (!local) {
    return returnFlow(source, statements, names)
  }
  const guard = statements[1]
  if (
    local.name === parameter ||
    replayBuiltins.has(local.name) ||
    guard?.type !== 'IfStatement' ||
    identifier(child(guard, 'test')) !== local.name ||
    !safeExpression(local.value, names) ||
    typeof local.value.start !== 'number' ||
    typeof local.value.end !== 'number'
  ) {
    return undefined
  }
  return returnFlow(source, statements.slice(1), names, {
    name: local.name,
    expression: source.slice(local.value.start, local.value.end),
  })
}

// oxlint-disable-next-line complexity -- reject side effects and recognize only one named arrow and its direct CommonJS export.
export function readAvaFunction(source: string) {
  const top =
    (parse(source, 'index.js')?.body as unknown[] | undefined)?.filter(
      isNode,
    ) ?? []
  if (top.length === 1 && top[0]?.type === 'ExportDefaultDeclaration') {
    return readAvaEsm(source, top[0])
  }
  if (literal(top[0] && child(top[0], 'expression')) === 'use strict') {
    top.shift()
  }
  if (top.length === 1) {
    return readAvaArrow(source, 'module.exports', commonjsExport(top[0]))
  }
  const declaration = top[0]
  const declarations = declaration && children(declaration, 'declarations')
  const binding = declarations?.[0]
  const name = binding && identifier(child(binding, 'id'))
  const arrow = binding && child(binding, 'init')
  if (
    (top.length !== 2 && top.length !== 3) ||
    declaration?.type !== 'VariableDeclaration' ||
    declaration.kind !== 'const' ||
    declarations?.length !== 1 ||
    !name ||
    replayBuiltins.has(name) ||
    ['module', 'exports', 'require'].includes(name) ||
    identifier(commonjsExport(top[1])) !== name ||
    (top.length === 3 && identifier(commonjsExport(top[2], true)) !== name)
  ) {
    return undefined
  }
  return readAvaArrow(source, name, arrow)
}

export function readAvaArrow(
  source: string,
  name: string,
  arrow: Node | undefined,
) {
  if (arrow?.type !== 'ArrowFunctionExpression' || arrow.async !== false) {
    return undefined
  }
  const params = children(arrow, 'params')
  const parameter = identifier(params?.[0])
  const body = child(arrow, 'body')
  const statements = body?.type === 'BlockStatement' && children(body, 'body')
  if (
    params?.length !== 1 ||
    !parameter ||
    replayBuiltins.has(parameter) ||
    !statements
  ) {
    return undefined
  }
  const stringsOnly = isStringGuard(statements[0], parameter)
  const expression = returnFlow(
    source,
    stringsOnly ? statements.slice(1) : statements,
    new Set([parameter]),
  )
  return expression
    ? { name, parameter, expression, esm: false, stringsOnly }
    : undefined
}

// oxlint-disable-next-line complexity -- accept only a literal TypeError on the non-string branch.
export function isStringGuard(node: Node | undefined, parameter: string) {
  if (node?.type !== 'IfStatement' || child(node, 'alternate')) {
    return false
  }
  const condition = child(node, 'test')
  const type = condition && child(condition, 'left')
  const branch = child(node, 'consequent')
  const statements =
    branch?.type === 'BlockStatement' && children(branch, 'body')
  const statement =
    statements && statements.length === 1 ? statements[0] : undefined
  const thrown = statement && child(statement, 'argument')
  const args = thrown && children(thrown, 'arguments')
  return (
    condition?.type === 'BinaryExpression' &&
    condition.operator === '!==' &&
    type?.type === 'UnaryExpression' &&
    type.operator === 'typeof' &&
    identifier(child(type, 'argument')) === parameter &&
    literal(child(condition, 'right')) === 'string' &&
    statement?.type === 'ThrowStatement' &&
    thrown?.type === 'NewExpression' &&
    identifier(child(thrown, 'callee')) === 'TypeError' &&
    args?.length === 1 &&
    typeof literal(args[0]) === 'string'
  )
}

export function avaImport(node: Node, name: string): string | undefined {
  if (literal(child(node, 'source')) !== name) {
    return undefined
  }
  const bindings = importBindings(node)
  return bindings?.length === 1 && bindings[0]?.imported === 'default'
    ? bindings[0].local
    : undefined
}

export function staticAvaArgument(node: Node | undefined): unknown {
  const value = literal(node)
  if (value !== undefined) {
    return value
  }
  if (node?.type !== 'CallExpression' || node.optional === true) {
    return undefined
  }
  const callee = child(node, 'callee')
  const args = children(node, 'arguments')
  const source = callee && literal(child(callee, 'object'))
  if (
    callee?.type !== 'MemberExpression' ||
    callee.optional === true ||
    callee.computed !== false ||
    identifier(child(callee, 'property')) !== 'codePointAt' ||
    typeof source !== 'string' ||
    args?.length !== 1 ||
    literal(args[0]) !== 0
  ) {
    return undefined
  }
  return source.codePointAt(0)
}

// oxlint-disable-next-line complexity -- no callbacks or modifiers inside the literal AVA assertions.
export function avaAssertion(
  statement: Node,
  testBinding: string,
  functionBinding: string,
  local?: { name: string; value: unknown },
) {
  const call = child(statement, 'expression')
  const matcher = call && child(call, 'callee')
  const method = matcher && identifier(child(matcher, 'property'))
  const args = call && children(call, 'arguments')
  const actual = args?.[0]
  const inputs = actual && children(actual, 'arguments')
  if (
    statement.type !== 'ExpressionStatement' ||
    call?.type !== 'CallExpression' ||
    call.optional === true ||
    typeof call.start !== 'number' ||
    matcher?.type !== 'MemberExpression' ||
    matcher.computed !== false ||
    matcher.optional === true ||
    identifier(child(matcher, 'object')) !== testBinding ||
    (method !== 'true' && method !== 'false' && method !== 'is') ||
    args?.length !== (method === 'is' ? 2 : 1) ||
    actual?.type !== 'CallExpression' ||
    actual.optional === true ||
    identifier(child(actual, 'callee')) !== functionBinding ||
    inputs?.length !== 1
  ) {
    return undefined
  }
  const arg = inputs[0]
  const value =
    local && identifier(arg) === local.name
      ? local.value
      : staticAvaArgument(arg)
  if (method === 'is') {
    const expected =
      local && identifier(args[1]) === local.name
        ? local.value
        : literal(args[1])
    return typeof value === 'string' && typeof expected === 'string'
      ? { expected, value, start: call.start }
      : undefined
  }
  // Recognize the inert NaN call in the suite but keep non-JSON values out of findings.
  if (value === undefined && identifier(arg) !== 'NaN') {
    return undefined
  }
  return { expected: method === 'true', value, start: call.start }
}

// These independent checks can coexist with literal assertions. The verifier
// never constructs or executes the RegExp from an AVA test.
// oxlint-disable-next-line complexity -- validate the whole inert assertion shape.
export function avaRegexCheck(statement: Node, context: string, fn: string) {
  const call = child(statement, 'expression')
  const matcher = call && child(call, 'callee')
  const args = call && children(call, 'arguments')
  const regex = args?.[1]
  const regexArgs = regex && children(regex, 'arguments')
  const input = regexArgs?.[0]
  const inputArgs = input && children(input, 'arguments')
  const subject = literal(args?.[0])
  return (
    statement.type === 'ExpressionStatement' &&
    call?.type === 'CallExpression' &&
    call.optional !== true &&
    matcher?.type === 'MemberExpression' &&
    matcher.computed === false &&
    matcher.optional !== true &&
    identifier(child(matcher, 'object')) === context &&
    identifier(child(matcher, 'property')) === 'regex' &&
    args?.length === 2 &&
    typeof subject === 'string' &&
    subject.length <= 128 &&
    regex?.type === 'NewExpression' &&
    identifier(child(regex, 'callee')) === 'RegExp' &&
    regexArgs?.length === 2 &&
    literal(regexArgs[1]) === 'u' &&
    input?.type === 'CallExpression' &&
    input.optional !== true &&
    identifier(child(input, 'callee')) === fn &&
    inputArgs?.length === 1 &&
    literal(inputArgs[0]) === subject
  )
}

// oxlint-disable-next-line complexity -- verify every test callback before returning evidence.
export function avaTest(
  statement: Node,
  testName: string,
  functionName: string,
) {
  const call = child(statement, 'expression')
  const args = call && children(call, 'arguments')
  const callback = args?.[1]
  const params = callback && children(callback, 'params')
  const context = identifier(params?.[0])
  const body = callback && child(callback, 'body')
  const statements = body && children(body, 'body')
  if (
    !context ||
    new Set([testName, functionName, context, 'NaN']).size !== 4 ||
    statement.type !== 'ExpressionStatement' ||
    call?.type !== 'CallExpression' ||
    call.optional === true ||
    identifier(child(call, 'callee')) !== testName ||
    args?.length !== 2 ||
    typeof literal(args[0]) !== 'string' ||
    callback?.type !== 'ArrowFunctionExpression' ||
    callback.async === true ||
    params?.length !== 1 ||
    body?.type !== 'BlockStatement' ||
    !statements?.length ||
    statements.length > 20
  ) {
    return undefined
  }
  const binding = soleConstant(statements[0])
  const value = literal(binding?.value)
  if (
    binding &&
    (typeof value !== 'string' ||
      [testName, functionName, context, 'NaN'].includes(binding.name))
  ) {
    return undefined
  }
  const local = binding && { name: binding.name, value }
  if (
    statements.length === 1 &&
    ![testName, functionName, context].includes('RegExp') &&
    avaRegexCheck(statements[0]!, context, functionName)
  ) {
    return []
  }
  const proofs = []
  for (const node of binding ? statements.slice(1) : statements) {
    const proof = avaAssertion(node, context, functionName, local)
    if (!proof) {
      return undefined
    }
    proofs.push(proof)
  }
  return proofs.length ? proofs : undefined
}

export function avaWitnesses(
  source: string,
  test: string,
): ReturnType<typeof assertionWitnesses> {
  const implementation = readAvaFunction(source)
  const top =
    (parse(test, 'test.js')?.body as unknown[] | undefined)?.filter(isNode) ??
    []
  if (!implementation || top.length < 3 || top.length > 10) {
    return []
  }
  const testName = avaImport(top[0]!, 'ava')
  const functionName =
    avaImport(top[1]!, './index.js') ??
    (!implementation.esm ? avaImport(top[1]!, '.') : undefined)
  if (!testName || !functionName) {
    return []
  }
  const witnesses: ReturnType<typeof assertionWitnesses> = []
  for (const statement of top.slice(2)) {
    const proofs = avaTest(statement, testName, functionName)
    if (!proofs) {
      return []
    }
    const supported = proofs.filter(
      proof =>
        proof.value !== undefined &&
        (!implementation.stringsOnly || typeof proof.value === 'string'),
    )
    for (const proof of supported) {
      witnesses.push({
        name: implementation.name,
        input: { [implementation.parameter]: proof.value },
        expected: proof.expected,
        expression: implementation.expression,
        line: test.slice(0, proof.start).split('\n').length,
      })
    }
  }
  return witnesses
}
