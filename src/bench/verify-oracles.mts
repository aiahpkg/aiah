import { parse } from '../external/acorn.js'
import { isLockstepPatch } from '../lockstep/patch.mts'
import { applyOraclePatch } from './patch.mts'

export interface OracleNode {
  type: string
  [key: string]: unknown
}

export function callsSymbol(code: string, symbol: string): boolean {
  return (
    parseOracleNodes(code)?.some(
      node =>
        node.type === 'CallExpression' &&
        isOracleNode(node['callee']) &&
        node['callee'].type === 'Identifier' &&
        node['callee']['name'] === symbol,
    ) ?? false
  )
}

export function countInterpolatedTemplates(code: string): number {
  return (
    parseOracleNodes(code)?.filter(
      node =>
        node.type === 'TemplateLiteral' &&
        Array.isArray(node['expressions']) &&
        node['expressions'].length > 0,
    ).length ?? 0
  )
}

export function hasInterpolatedTemplateLiteral(code: string): boolean {
  return countInterpolatedTemplates(code) > 0
}

export function hasLooseEquality(code: string): boolean {
  return (
    parseOracleNodes(code)?.some(
      node =>
        node.type === 'BinaryExpression' &&
        (node['operator'] === '!=' || node['operator'] === '=='),
    ) ?? false
  )
}

export function hasStrictEquality(code: string): boolean {
  return (
    parseOracleNodes(code)?.some(
      node => node.type === 'BinaryExpression' && node['operator'] === '===',
    ) ?? false
  )
}

export function importsSymbol(code: string, symbol: string): boolean {
  return (
    parseOracleNodes(code)?.some(node =>
      isImportedOracleSymbol(node, symbol),
    ) ?? false
  )
}

export function isImportedOracleSymbol(
  node: OracleNode,
  symbol: string,
): boolean {
  return (
    [
      'ImportDefaultSpecifier',
      'ImportNamespaceSpecifier',
      'ImportSpecifier',
    ].includes(node.type) &&
    isOracleNode(node['local']) &&
    node['local']['name'] === symbol
  )
}

export function isOracleNode(value: unknown): value is OracleNode {
  return (
    typeof value === 'object' &&
    value !== null &&
    'type' in value &&
    typeof value.type === 'string'
  )
}

// Original source lets the oracle compare the entire file before and after.
// Without it, only one complete, self-contained changed statement is supported.
export function isTemplateLiteralPatch(
  value: { patch: string },
  original?: string | undefined,
): boolean {
  if (original !== undefined) {
    const updated = applyOraclePatch(original, value.patch)
    return (
      updated !== undefined && isEquivalentTemplateRewrite(original, updated)
    )
  }
  return isStandaloneTemplateLiteralPatch(value.patch)
}

export function isStandaloneTemplateLiteralPatch(source: string): boolean {
  const patch = source.endsWith('\n') ? source : `${source}\n`
  const lines = patch.split(/\r?\n/)
  const newHeader = lines[1] ?? ''
  if (
    !newHeader.startsWith('+++ b/') ||
    !isLockstepPatch(newHeader.slice(6), patch)
  ) {
    return false
  }
  let hunkCount = 0
  let additions = 0
  let removals = 0
  const before: string[] = []
  const after: string[] = []
  for (const line of lines.slice(2)) {
    if (line.startsWith('@@')) {
      hunkCount += 1
      continue
    }
    if (line.startsWith('\\')) {
      continue
    }
    if (line.startsWith(' ')) {
      before.push(line.slice(1))
      after.push(line.slice(1))
    } else if (line.startsWith('-')) {
      removals += 1
      before.push(line.slice(1))
    } else if (line.startsWith('+')) {
      additions += 1
      after.push(line.slice(1))
    }
  }
  if (hunkCount !== 1 || additions !== 1 || removals !== 1) {
    return false
  }
  const wrap = (body: string[]): string =>
    `function __aiah_bench__() {\n${body.join('\n')}\n}`
  return isEquivalentTemplateRewrite(wrap(before), wrap(after))
}

export function isEquivalentTemplateRewrite(
  before: string,
  after: string,
): boolean {
  const beforeNodes = parseOracleNodes(before)
  const afterNodes = parseOracleNodes(after)
  if (beforeNodes === undefined || afterNodes === undefined) {
    return false
  }
  let rewrites = 0
  const equivalent = (left: unknown, right: unknown): boolean => {
    if (Array.isArray(left) || Array.isArray(right)) {
      return (
        Array.isArray(left) &&
        Array.isArray(right) &&
        left.length === right.length &&
        left.every((item, index) => equivalent(item, right[index]))
      )
    }
    if (!isOracleNode(left) || !isOracleNode(right)) {
      return equivalentPlainValue(left, right)
    }
    if (
      left.type === 'BinaryExpression' &&
      left['operator'] === '+' &&
      right.type === 'TemplateLiteral'
    ) {
      if (isEquivalentConcatTemplate(left, right, beforeNodes[0]!)) {
        rewrites += 1
        return true
      }
    }
    if (left.type !== right.type) {
      return false
    }
    const leftKeys = comparableKeys(left)
    const rightKeys = comparableKeys(right)
    return (
      leftKeys.length === rightKeys.length &&
      leftKeys.every(
        key => rightKeys.includes(key) && equivalent(left[key], right[key]),
      )
    )
  }
  return equivalent(beforeNodes[0], afterNodes[0]) && rewrites === 1
}

export function isEquivalentConcatTemplate(
  concat: OracleNode,
  template: OracleNode,
  root: OracleNode,
): boolean {
  const left = concat['left']
  if (!hasEquivalentConcatOperands(concat, template, root)) {
    return false
  }
  const quasis = template['quasis'] as OracleNode[]
  const head = quasis[0]!
  const tail = quasis[1]!
  const headValue = head['value']
  const tailValue = tail['value']
  return (
    isObject(headValue) &&
    headValue['cooked'] === (left as OracleNode)['value'] &&
    head['tail'] === false &&
    isObject(tailValue) &&
    tailValue['cooked'] === '' &&
    tail['tail'] === true
  )
}

export function hasEquivalentConcatOperands(
  concat: OracleNode,
  template: OracleNode,
  root: OracleNode,
): boolean {
  const right = concat['right']
  const quasis = template['quasis']
  const expressions = template['expressions']
  if (
    !isStringLiteral(concat['left']) ||
    !isKnownStringValue(right, root, concat) ||
    !Array.isArray(quasis) ||
    quasis.length !== 2 ||
    !isOracleNode(quasis[0]) ||
    !isOracleNode(quasis[1]) ||
    !Array.isArray(expressions) ||
    expressions.length !== 1 ||
    !equivalentAst(right, expressions[0])
  ) {
    return false
  }
  return true
}

export function isStringLiteral(value: unknown): value is OracleNode {
  return (
    isOracleNode(value) &&
    value.type === 'Literal' &&
    typeof value['value'] === 'string'
  )
}

export function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

export function isKnownStringValue(
  value: unknown,
  root: OracleNode,
  use: OracleNode,
  seen = new Set<string>(),
): boolean {
  if (!isOracleNode(value)) {
    return false
  }
  switch (value.type) {
    case 'Literal':
      return typeof value['value'] === 'string'
    case 'TemplateLiteral':
      return true
    case 'Identifier':
      return isKnownStringIdentifier(value, root, use, seen)
    default:
      return false
  }
}

export function isKnownStringIdentifier(
  value: OracleNode,
  root: OracleNode,
  use: OracleNode,
  seen = new Set<string>(),
): boolean {
  const name = value['name']
  if (typeof name !== 'string' || seen.has(name)) {
    return false
  }
  seen.add(name)
  const declarations = findVariableDeclarations(root, name)
  if (declarations.length !== 1) {
    return false
  }
  const match = declarations[0]!
  return (
    isEarlierDirectConstInBlock(
      match.declaration,
      match.parent,
      value,
      root,
      use,
    ) &&
    isKnownStringValue(match.declaration['init'], root, match.declaration, seen)
  )
}

export function findVariableDeclarations(
  root: OracleNode,
  name: string,
): Array<{ declaration: OracleNode; parent: OracleNode | undefined }> {
  const declarations: Array<{
    declaration: OracleNode
    parent: OracleNode | undefined
  }> = []
  const visit = (node: OracleNode, parent?: OracleNode): void => {
    if (
      node.type === 'VariableDeclarator' &&
      isOracleNode(node['id']) &&
      node['id'].type === 'Identifier' &&
      node['id']['name'] === name
    ) {
      declarations.push({ declaration: node, parent })
    }
    for (const child of Object.values(node)) {
      if (isOracleNode(child)) {
        visit(child, node)
      } else if (Array.isArray(child)) {
        for (const item of child) {
          if (isOracleNode(item)) {
            visit(item, node)
          }
        }
      }
    }
  }
  visit(root)
  return declarations
}

export function isEarlierDirectConstInBlock(
  declaration: OracleNode,
  parent: OracleNode | undefined,
  value: OracleNode,
  root: OracleNode,
  use: OracleNode,
): boolean {
  const block = nearestBlock(root, use)
  return (
    parent?.type === 'VariableDeclaration' &&
    parent['kind'] === 'const' &&
    typeof declaration['start'] === 'number' &&
    typeof value['start'] === 'number' &&
    declaration['start'] < value['start'] &&
    block !== undefined &&
    nearestBlock(root, declaration) === block &&
    Array.isArray(block['body']) &&
    block['body'].includes(parent)
  )
}

export function nearestBlock(
  root: OracleNode,
  target: OracleNode,
): OracleNode | undefined {
  const blocks: OracleNode[] = []
  let result: OracleNode | undefined
  const visit = (node: OracleNode): void => {
    if (node.type === 'BlockStatement') {
      blocks.push(node)
    }
    if (node === target) {
      result = blocks[blocks.length - 1]
      return
    }
    for (const child of Object.values(node)) {
      if (isOracleNode(child)) {
        visit(child)
      } else if (Array.isArray(child)) {
        for (const item of child) {
          if (isOracleNode(item)) {
            visit(item)
            if (result !== undefined) {
              return
            }
          }
        }
      }
      if (result !== undefined) {
        return
      }
    }
    if (node.type === 'BlockStatement') {
      blocks.pop()
    }
  }
  visit(root)
  return result
}

export function equivalentAst(left: unknown, right: unknown): boolean {
  if (Array.isArray(left) || Array.isArray(right)) {
    return (
      Array.isArray(left) &&
      Array.isArray(right) &&
      left.length === right.length &&
      left.every((item, index) => equivalentAst(item, right[index]))
    )
  }
  if (!isOracleNode(left) || !isOracleNode(right)) {
    return equivalentPlainValue(left, right)
  }
  const leftKeys = comparableKeys(left)
  const rightKeys = comparableKeys(right)
  return (
    left.type === right.type &&
    leftKeys.length === rightKeys.length &&
    leftKeys.every(
      key => rightKeys.includes(key) && equivalentAst(left[key], right[key]),
    )
  )
}

export function equivalentPlainValue(left: unknown, right: unknown): boolean {
  if (Array.isArray(left) || Array.isArray(right)) {
    return (
      Array.isArray(left) &&
      Array.isArray(right) &&
      left.length === right.length &&
      left.every((item, index) => equivalentPlainValue(item, right[index]))
    )
  }
  if (isObject(left) || isObject(right)) {
    if (!isObject(left) || !isObject(right)) {
      return false
    }
    const leftKeys = Object.keys(left).filter(key => key !== 'raw')
    const rightKeys = Object.keys(right).filter(key => key !== 'raw')
    return (
      leftKeys.length === rightKeys.length &&
      leftKeys.every(
        key =>
          rightKeys.includes(key) &&
          equivalentPlainValue(left[key], right[key]),
      )
    )
  }
  return left === right
}

export function comparableKeys(node: OracleNode): string[] {
  return Object.keys(node).filter(
    key => !['start', 'end', 'loc', 'range', 'raw'].includes(key),
  )
}

export function isValidJavaScript(code: string): boolean {
  return parseOracleNodes(code) !== undefined
}

export function parseOracleNodes(code: string): OracleNode[] | undefined {
  let root: unknown
  try {
    root = parse(code, { ecmaVersion: 'latest', sourceType: 'module' })
  } catch {
    return undefined
  }
  if (!isOracleNode(root)) {
    return undefined
  }
  const nodes: OracleNode[] = []
  const pending = [root]
  while (pending.length > 0) {
    const node = pending.pop()!
    nodes.push(node)
    const values = Object.values(node)
    for (let i = 0, length = values.length; i < length; i += 1) {
      const value = values[i]
      if (isOracleNode(value)) {
        pending.push(value)
      } else if (Array.isArray(value)) {
        pending.push(...value.filter(isOracleNode))
      }
    }
  }
  return nodes
}

export function repairResolvesLintErrors(
  value: { fixed: string },
  lintErrors: string,
): boolean {
  const nodes = parseOracleNodes(value.fixed)
  if (!nodes) {
    return false
  }
  const unused = unusedImportSymbols(lintErrors)
  return !nodes.some(
    node =>
      (node.type === 'BinaryExpression' &&
        (node['operator'] === '!=' || node['operator'] === '==')) ||
      unused.some(symbol => isImportedOracleSymbol(node, symbol)),
  )
}

/**
 * Verify a lint repair for a bounded fixture by comparing its syntax tree with
 * the original after applying only the diagnosed edits. This never evaluates
 * model-generated JavaScript. Formatting may change, but expressions,
 * statements, and control flow must remain identical.
 */
export function repairPreservesBehavior(
  fixed: string,
  original: string,
  lintErrors: string,
): boolean {
  const originalNodes = parseOracleNodes(original)
  const fixedNodes = parseOracleNodes(fixed)
  if (originalNodes === undefined || fixedNodes === undefined) {
    return false
  }

  const unused = unusedImportSymbols(lintErrors)
  if (
    unused.length > 0 &&
    !unused.some(symbol => importsSymbol(original, symbol))
  ) {
    return false
  }
  const normalizeEquality = /\beqeqeq\b/i.test(lintErrors)
  const normalize = (value: unknown, applyRepair: boolean): unknown => {
    if (Array.isArray(value)) {
      return value
        .map(item => normalize(item, applyRepair))
        .filter(item => item !== OMIT_NODE)
    }
    if (!isOracleNode(value)) {
      return value
    }
    if (
      applyRepair &&
      value.type === 'ImportDeclaration' &&
      Array.isArray(value['specifiers']) &&
      value['specifiers'].length > 0
    ) {
      const specifiers = value['specifiers'].filter(
        specifier =>
          !(
            isOracleNode(specifier) &&
            isOracleNode(specifier['local']) &&
            unused.includes(String(specifier['local']['name']))
          ),
      )
      if (specifiers.length === 0) {
        return OMIT_NODE
      }
      return normalizeObject({ ...value, specifiers }, applyRepair)
    }
    if (
      applyRepair &&
      normalizeEquality &&
      value.type === 'BinaryExpression' &&
      (value['operator'] === '==' || value['operator'] === '!=')
    ) {
      return normalizeObject(
        { ...value, operator: `${value['operator']}=` },
        applyRepair,
      )
    }
    return normalizeObject(value, applyRepair)
  }
  const normalizeObject = (
    value: OracleNode,
    applyRepair: boolean,
  ): Record<string, unknown> => {
    const normalized: Record<string, unknown> = Object.create(null)
    for (const [key, child] of Object.entries(value)) {
      if (
        key === 'start' ||
        key === 'end' ||
        key === 'loc' ||
        key === 'range' ||
        key === 'raw'
      ) {
        continue
      }
      const item = normalize(child, applyRepair)
      if (item !== OMIT_NODE) {
        normalized[key] = item
      }
    }
    return normalized
  }

  return (
    JSON.stringify(normalize(originalNodes[0], true)) ===
    JSON.stringify(normalize(fixedNodes[0], false))
  )
}

const OMIT_NODE = Symbol('omit normalized AST node')

// Diagnostic messages are text. Only JavaScript source goes through the parser.
export function unusedImportSymbols(lintErrors: string): string[] {
  const symbols: string[] = []
  for (const match of lintErrors.matchAll(/'([^']+)'[^\n]*never used/g)) {
    const symbol = match[1]
    if (symbol !== undefined) {
      symbols.push(symbol)
    }
  }
  return symbols
}
