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

// oxlint-disable-next-line complexity -- every accepted branch is a pure return/guard; fail closed otherwise.
export function returnFlow(
  source: string,
  statements: AstNode[],
  names: Set<string>,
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
  const fallback = returnFlow(source, statements.slice(1), names)
  if (
    !test ||
    !safeExpression(test, names) ||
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
    source.slice(test.start, test.end) +
    ') ? (' +
    source.slice(branchValue.start, branchValue.end) +
    ') : (' +
    fallback +
    ')'
  )
}

/**
 * Extracts a witness from a pure exported function and a literal node:test
 * assertion.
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
    statements.length < 1
  ) {
    return undefined
  }
  const names = new Set(params.map(p => p.name as string))
  const expression = returnFlow(source, statements, names)
  if (names.size !== params.length || names.has('Boolean') || !expression) {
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
  const assertionStart = assertion.start
  if (typeof assertionStart !== 'number') {
    return undefined
  }
  return {
    name: fnName.name,
    input,
    expected,
    expression,
    line: test.slice(0, assertionStart).split('\n').length,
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
  if (
    calls.length < 1 ||
    top.some(
      node =>
        node.type !== 'ImportDeclaration' &&
        node.type !== 'ExpressionStatement',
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
  if (!/\.(?:mts|mjs)$/.test(callerPath) || /[?#%\\]/.test(callerPath)) {
    return undefined
  }
  const program = parse(source, callerPath)
  if (!program || program.body.length !== 2) {
    return undefined
  }
  const importNode = program.body.find(
    node => node.type === 'ImportDeclaration',
  ) as unknown as AstNode | undefined
  const exportNode = program.body.find(
    node => node.type === 'ExportNamedDeclaration',
  ) as unknown as AstNode | undefined
  const importSource = importNode && child(importNode, 'source')?.value
  const specifiers = importNode && children(importNode, 'specifiers')
  const specifier = specifiers?.[0]
  const imported = specifier && child(specifier, 'imported')
  const local = specifier && child(specifier, 'local')
  const fn = exportNode && child(exportNode, 'declaration')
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
    importSource !== exactSpecifier(callerPath, targetPath) ||
    importNode?.importKind === 'type' ||
    specifiers?.length !== 1 ||
    specifier?.type !== 'ImportSpecifier' ||
    specifier.importKind === 'type' ||
    imported?.type !== 'Identifier' ||
    local?.type !== 'Identifier' ||
    typeof imported.name !== 'string' ||
    typeof local.name !== 'string' ||
    children(importNode!, 'attributes')?.length !== 0 ||
    exportNode?.exportKind === 'type' ||
    fn?.type !== 'FunctionDeclaration' ||
    fn.async === true ||
    fn.generator === true ||
    typeof fnName?.name !== 'string' ||
    !params ||
    params.some(
      parameter =>
        parameter.type !== 'Identifier' ||
        typeof parameter.name !== 'string' ||
        parameter.name === local.name,
    ) ||
    new Set(params.map(parameter => parameter.name)).size !== params.length ||
    statements?.length !== 1 ||
    returned?.type !== 'ReturnStatement' ||
    call?.type !== 'CallExpression' ||
    call.optional === true ||
    callee?.type !== 'Identifier' ||
    callee.name !== local.name ||
    args?.length !== params.length ||
    args.some(
      (argument, index) =>
        argument.type !== 'Identifier' || argument.name !== params[index]?.name,
    )
  ) {
    return undefined
  }
  return { callerName: String(fnName.name), targetName: String(imported.name) }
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
