import {
  child,
  children,
  identifier,
  literal,
  literalArray,
} from './assertion.mts'

type Node = Parameters<typeof child>[0]

export function sortOperands(receiver: Node | undefined): Node[] | undefined {
  if (receiver?.type !== 'ArrayExpression') {
    return undefined
  }
  const elements = children(receiver, 'elements')
  return elements && elements.length <= 32 ? elements : undefined
}

export function ascendingComparator(node: Node | undefined): boolean {
  return binaryCallback(node, '-')
}

export function binaryCallback(
  node: Node | undefined,
  operator: '+' | '-',
): boolean {
  if (node?.type !== 'ArrowFunctionExpression' || node.async !== false) {
    return false
  }
  const params = children(node, 'params')
  const body = child(node, 'body')
  if (params?.length !== 2 || body?.type !== 'BinaryExpression') {
    return false
  }
  const [left, right] = params.map(identifier)
  return (
    left !== undefined &&
    right !== undefined &&
    left !== right &&
    body.operator === operator &&
    identifier(child(body, 'left')) === left &&
    identifier(child(body, 'right')) === right
  )
}

export function arrayOperation(
  method: string | undefined,
  receiver: Node | undefined,
  args: Node[] | undefined,
) {
  if (method === 'reduce') {
    return arrayReduction(receiver, args)
  }
  if (method === 'sort') {
    const operands = sortOperands(receiver)
    const numeric = args?.length === 1 && ascendingComparator(args[0])
    if (operands && (args?.length === 0 || numeric)) {
      return { method, operands, numeric }
    }
  }
  const separator = literal(args?.length === 1 ? args[0] : undefined)
  if (method === 'join' && receiver && typeof separator === 'string') {
    return { method, receiver, separator }
  }
  return undefined
}

export function arrayReduction(
  receiver: Node | undefined,
  args: Node[] | undefined,
) {
  if (
    receiver &&
    (receiver.type === 'Identifier' || literalArray(receiver) !== undefined) &&
    args &&
    (args.length === 1 || args.length === 2) &&
    binaryCallback(args[0], '+')
  ) {
    return { method: 'reduce' as const, receiver, initial: args[1] }
  }
  return undefined
}
