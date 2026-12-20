import { execFileSync } from 'node:child_process'
import { isMainModule, runMain } from '../../_shared/cli.mts'
import { child, children, identifier, isNode, parse } from './assertion.mts'

type Node = Parameters<typeof child>[0]
type Helper = { name: string; source: string }
const MAX_SOURCE_BYTES = 768 * 1024
const MAX_HELPER_BYTES = 3 * 1024
const MAX_HELPERS = 5
const MAX_DEPTH = 3

export function childNodes(node: Node): Node[] {
  return Object.values(node).flatMap(value =>
    isNode(value) ? [value] : Array.isArray(value) ? value.filter(isNode) : [],
  )
}

export function isFunctionExpression(node: Node): boolean {
  return (
    node.type === 'FunctionExpression' ||
    node.type === 'ArrowFunctionExpression'
  )
}

export function isFunctionBinding(node: Node): boolean {
  if (node.type === 'FunctionDeclaration') {
    return true
  }
  if (node.type !== 'VariableDeclarator') {
    return false
  }
  const value = child(node, 'init')
  if (!value) {
    return false
  }
  return (
    isFunctionExpression(value) ||
    (value.type === 'CallExpression' &&
      (children(value, 'arguments')?.filter(isFunctionExpression).length ??
        0) === 1)
  )
}

export function indexFunctions(source: string, path: string) {
  const program = parse(source, path)
  const declarations = new Map<
    string,
    { node: Node; start: number; end: number }
  >()
  const duplicate = new Set<string>()
  const pending: Node[] = isNode(program) ? [program] : []
  while (pending.length) {
    const node = pending.pop()!
    for (const descendant of childNodes(node)) {
      pending.push(descendant)
    }
    if (!isFunctionBinding(node)) {
      continue
    }
    const name = identifier(child(node, 'id'))
    if (
      !name ||
      typeof node.start !== 'number' ||
      typeof node.end !== 'number'
    ) {
      continue
    }
    if (declarations.has(name)) {
      duplicate.add(name)
    }
    declarations.set(name, { node, start: node.start, end: node.end })
  }
  for (const name of duplicate) {
    declarations.delete(name)
  }
  return declarations
}

export function directCalls(
  node: Node,
  source: string,
  callbackReferences?: Set<string>,
): Map<string, string[]> {
  const calls = new Map<string, string[]>()
  const pending = [node]
  while (pending.length) {
    const current = pending.pop()!
    if (current.type === 'CallExpression') {
      const name = identifier(child(current, 'callee'))
      if (name) {
        const expressions = calls.get(name) ?? []
        const args = children(current, 'arguments') ?? []
        if (callbackReferences) {
          for (const arg of args) {
            const reference = identifier(arg)
            if (reference) {
              callbackReferences.add(reference)
            }
          }
        }
        expressions.push(
          JSON.stringify(
            args.map(arg =>
              isFunctionExpression(arg)
                ? arg.type
                : source.slice(Number(arg.start), Number(arg.end)),
            ),
          ),
        )
        calls.set(name, expressions)
      }
    }
    for (const descendant of childNodes(current).toReversed()) {
      pending.push(descendant)
    }
  }
  return calls
}

export function retrieveUnchangedHelpers(
  before: string,
  after: string,
  path: string,
  symbol: string,
): Helper[] {
  if (
    !/\.[cm]?[jt]sx?$/.test(path) ||
    Math.max(Buffer.byteLength(before), Buffer.byteLength(after)) >
      MAX_SOURCE_BYTES
  ) {
    return []
  }
  const oldIndex = indexFunctions(before, path)
  const newIndex = indexFunctions(after, path)
  const oldRoot = oldIndex.get(symbol)
  const newRoot = newIndex.get(symbol)
  if (!oldRoot || !newRoot) {
    return []
  }
  const oldReferences = new Set<string>()
  const newReferences = new Set<string>()
  const oldCalls = directCalls(oldRoot.node, before, oldReferences)
  const newCalls = directCalls(newRoot.node, after, newReferences)
  const changedReferences = [...new Set([...oldReferences, ...newReferences])]
    .filter(name => oldReferences.has(name) !== newReferences.has(name))
    .filter(name => oldIndex.has(name) && newIndex.has(name))
  const preferredReferences = new Set(changedReferences)
  const roots = [
    ...new Set([...changedReferences, ...oldCalls.keys(), ...newCalls.keys()]),
  ]
  const pending = roots.map(name => ({
    name,
    depth: 1,
    priority:
      preferredReferences.has(name) ||
      (oldCalls.has(name) &&
        newCalls.has(name) &&
        JSON.stringify(oldCalls.get(name)) !==
          JSON.stringify(newCalls.get(name)))
        ? 0
        : 1,
  }))
  const seen = new Set([symbol])
  const helpers: Helper[] = []
  let remaining = MAX_HELPER_BYTES
  while (pending.length) {
    pending.sort((a, b) => a.priority - b.priority || a.depth - b.depth)
    const { name, depth, priority } = pending.shift()!
    if (seen.has(name)) {
      continue
    }
    seen.add(name)
    const old = oldIndex.get(name)
    const next = newIndex.get(name)
    if (!old || !next) {
      continue
    }
    const source = before.slice(old.start, old.end)
    const bytes = Buffer.byteLength(source)
    if (source !== after.slice(next.start, next.end) || bytes > remaining) {
      continue
    }
    remaining -= bytes
    helpers.push({ name, source })
    if (helpers.length === MAX_HELPERS) {
      break
    }
    if (depth < MAX_DEPTH) {
      pending.push(
        ...[...directCalls(old.node, before).keys()].map(callee => ({
          name: callee,
          depth: depth + 1,
          priority,
        })),
      )
    }
  }
  return helpers
}

export function main(args = process.argv.slice(2)): Helper[] {
  const [base, head, path, symbol] = args
  if (args.length !== 4 || !base || !head || !path || !symbol) {
    throw new Error(usage)
  }
  const read = (revision: string) =>
    execFileSync('git', ['cat-file', 'blob', revision + ':' + path], {
      encoding: 'utf8',
      maxBuffer: MAX_SOURCE_BYTES,
    })
  return retrieveUnchangedHelpers(read(base), read(head), path, symbol)
}

const usage =
  'node scripts/pullfrog/review/helpers.mts <base> <head> <path> <symbol> --json'

if (isMainModule(import.meta.url)) {
  await runMain(
    () => main(process.argv.slice(2).filter(arg => arg !== '--json')),
    {
      help: usage,
      describe:
        'Retrieve unchanged JavaScript and TypeScript helpers for review diagnostics.',
      json: 'result',
      mutates: false,
    },
  )
}
