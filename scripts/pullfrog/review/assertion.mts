import { posix } from 'node:path'
import { parseAst } from 'rolldown/parseAst'

type AstNode = { type: string; [key: string]: unknown }
type Program = ReturnType<typeof parseAst>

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
    case 'MemberExpression': {
      const property = child(node, 'property')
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
        ['===', '!==', '<', '<=', '>', '>='].includes(String(node.operator)) &&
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
      return (
        callee?.type === 'Identifier' &&
        callee.name === 'Boolean' &&
        node.optional !== true &&
        args?.length === 1 &&
        safeExpression(args[0], names)
      )
    }
    default:
      return false
  }
}

export function parse(source: string, filename: string): Program | undefined {
  try {
    return parseAst(
      source,
      { lang: filename.endsWith('.mts') ? 'ts' : 'js' },
      filename,
    )
  } catch {
    return undefined
  }
}

export function exactSpecifier(testPath: string, target: string): string {
  const relative = posix.relative(posix.dirname(testPath), target)
  return relative.startsWith('.') ? relative : `./${relative}`
}

/**
 * Extracts a witness from a pure exported function and a literal node:test
 * assertion.
 */
// oxlint-disable-next-line complexity -- fail closed at each grammar boundary.
export function assertionWitness(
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
    }
  | undefined {
  if (
    !/\.(?:mts|mjs)$/.test(path) ||
    !/\.(?:mts|mjs)$/.test(testPath) ||
    /[?#%\\]/.test(path) ||
    /[?#%\\]/.test(testPath)
  ) {
    return undefined
  }
  const implementation = parse(source, path),
    suite = parse(test, testPath)
  if (!implementation || !suite || implementation.body.length !== 1) {
    return undefined
  }
  const exported = implementation.body[0] as unknown as AstNode
  const fn = child(exported, 'declaration')
  if (
    exported.type !== 'ExportNamedDeclaration' ||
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
    fnName.name === 'Boolean' ||
    !params ||
    params.length < 1 ||
    params.some(p => p.type !== 'Identifier' || typeof p.name !== 'string') ||
    !statements ||
    statements.length !== 1 ||
    statements[0]?.type !== 'ReturnStatement'
  ) {
    return undefined
  }
  const returned = child(statements[0], 'argument')
  const names = new Set(params.map(p => p.name as string))
  if (
    names.size !== params.length ||
    names.has('Boolean') ||
    !safeExpression(returned, names)
  ) {
    return undefined
  }

  const top = suite.body as unknown as AstNode[]
  const imports = top.filter(n => n.type === 'ImportDeclaration')
  if (top.length !== imports.length + 1 || imports.length !== 3) {
    return undefined
  }
  const moduleSpecifier = exactSpecifier(testPath, path)
  const sourceOf = (n: AstNode) => child(n, 'source')?.value
  const testImport = imports.find(n => sourceOf(n) === 'node:test')
  const assertImport = imports.find(n => sourceOf(n) === 'node:assert/strict')
  const moduleImport = imports.find(n => sourceOf(n) === moduleSpecifier)
  if (
    !testImport ||
    !assertImport ||
    !moduleImport ||
    imports.some(n => ![testImport, assertImport, moduleImport].includes(n))
  ) {
    return undefined
  }
  const testSpecs = children(testImport, 'specifiers'),
    assertSpecs = children(assertImport, 'specifiers'),
    moduleSpecs = children(moduleImport, 'specifiers')
  const testSpec = testSpecs?.[0],
    assertSpec = assertSpecs?.[0],
    moduleSpec = moduleSpecs?.[0]
  const testImported = testSpec && child(testSpec, 'imported')
  const imported = moduleSpec && child(moduleSpec, 'imported')
  const testBinding = testSpec && child(testSpec, 'local')
  const assertBinding = assertSpec && child(assertSpec, 'local')
  const functionBinding = moduleSpec && child(moduleSpec, 'local')
  if (
    testSpecs?.length !== 1 ||
    testSpec?.type !== 'ImportSpecifier' ||
    testImport.importKind === 'type' ||
    testSpec.importKind === 'type' ||
    !['test', 'it'].includes(String(testImported?.name)) ||
    assertSpecs?.length !== 1 ||
    assertSpec?.type !== 'ImportDefaultSpecifier' ||
    assertImport.importKind === 'type' ||
    moduleSpecs?.length !== 1 ||
    moduleSpec?.type !== 'ImportSpecifier' ||
    moduleImport.importKind === 'type' ||
    moduleSpec.importKind === 'type' ||
    imported?.name !== fnName.name ||
    !testBinding ||
    !assertBinding ||
    !functionBinding ||
    typeof testBinding.name !== 'string' ||
    typeof assertBinding.name !== 'string' ||
    typeof functionBinding.name !== 'string'
  ) {
    return undefined
  }
  if (
    [testImport, assertImport, moduleImport].some(
      n => children(n, 'attributes')?.length !== 0,
    )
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
    callee.name !== testBinding.name ||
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
    callback.type !== 'ArrowFunctionExpression' ||
    callback.async === true ||
    callback.generator === true ||
    child(callback, 'id') ||
    children(callback, 'params')?.length !== 0 ||
    callbackBody?.type !== 'BlockStatement' ||
    callbackStatements?.length !== 1 ||
    callbackStatements[0]?.type !== 'ExpressionStatement'
  ) {
    return undefined
  }
  const assertion = child(callbackStatements[0]!, 'expression')
  const assertionCallee = assertion && child(assertion, 'callee')
  const assertionObject = assertionCallee && child(assertionCallee, 'object')
  const assertionProperty =
    assertionCallee && child(assertionCallee, 'property')
  const assertionArgs = assertion && children(assertion, 'arguments')
  if (
    assertion?.type !== 'CallExpression' ||
    assertionCallee?.type !== 'MemberExpression' ||
    assertionCallee.computed === true ||
    assertionCallee.optional === true ||
    assertionObject?.type !== 'Identifier' ||
    assertionObject.name !== assertBinding.name ||
    assertionProperty?.type !== 'Identifier' ||
    !['equal', 'strictEqual'].includes(String(assertionProperty.name)) ||
    assertionArgs?.length !== 2
  ) {
    return undefined
  }
  const actual = assertionArgs[0],
    actualCallee = actual && child(actual, 'callee'),
    actualArgs = actual && children(actual, 'arguments')
  const expected = literal(assertionArgs[1])
  if (
    actual?.type !== 'CallExpression' ||
    actualCallee?.type !== 'Identifier' ||
    actualCallee.name !== functionBinding.name ||
    actualArgs?.length !== params.length ||
    expected === undefined
  ) {
    return undefined
  }
  const input: Record<string, unknown> = {}
  for (let i = 0; i < params.length; i++) {
    const value = literal(actualArgs[i])
    if (value === undefined) {
      return undefined
    }
    input[params[i]!.name as string] = value
  }
  const start = returned?.start,
    end = returned?.end,
    assertionStart = assertion.start
  if (
    typeof start !== 'number' ||
    typeof end !== 'number' ||
    typeof assertionStart !== 'number'
  ) {
    return undefined
  }
  return {
    name: fnName.name,
    input,
    expected,
    expression: source.slice(start, end),
    line: test.slice(0, assertionStart).split('\n').length,
  }
}
