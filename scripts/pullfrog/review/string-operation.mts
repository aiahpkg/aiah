// Decode literal regular expressions to strings. Repository patterns never
// run in the regex engine.
import { child } from './assertion.mts'

type Node = Parameters<typeof child>[0]
type NormalizationForm = 'NFC' | 'NFD' | 'NFKC' | 'NFKD'
export const regexpPunctuation = /[|\\{}()[\]^$+*?.]/g

export function regexText(
  node: Node | undefined,
  mode: 'prefix' | 'global' | 'global-prefix',
): string | undefined {
  if (
    node?.type !== 'Literal' ||
    typeof node.regex !== 'object' ||
    !node.regex
  ) {
    return undefined
  }
  const { flags, pattern } = node.regex as {
    flags?: unknown
    pattern?: unknown
  }
  const anchored = mode !== 'global'
  if (
    typeof pattern !== 'string' ||
    pattern.length > 80 ||
    flags !== (mode === 'prefix' ? '' : 'g') ||
    (anchored && !pattern.startsWith('^'))
  ) {
    return undefined
  }
  const text = anchored ? pattern.slice(1) : pattern
  if (
    !/^(?:[a-zA-Z0-9 _/-]|\\[\\^$.*+?()[\]{}|/]|\\u[0-9a-fA-F]{4})+$/.test(text)
  ) {
    return undefined
  }
  return text.replaceAll(
    /\\(?:u([0-9a-fA-F]{4})|([\\^$.*+?()[\]{}|/]))/g,
    (_matched, hex: string | undefined, punctuation: string) =>
      hex === undefined
        ? punctuation
        : String.fromCharCode(Number.parseInt(hex, 16)),
  )
}

export function stringOperation(
  method: string | undefined,
  receiver: Node | undefined,
  args: Node[] | undefined,
):
  | ReturnType<typeof literalStringOperation>
  | ReturnType<typeof punctuationEscapeOperation>
  | {
      expression: Node | undefined
      method: 'replace'
      pattern: string
      replacement: string
      anchored: boolean
    }
  | {
      expression: Node | undefined
      method: 'slice'
      offsets: Node[]
    }
  | {
      expression: Node | undefined
      method: 'normalize'
      form: NormalizationForm
    } {
  const argument = args?.length === 1 ? args[0] : undefined
  switch (method) {
    case 'slice':
      return args && (args.length === 1 || args.length === 2)
        ? { expression: receiver, method: 'slice', offsets: args }
        : undefined
    case 'normalize': {
      const form = literalNormalizationForm(args)
      return form && { expression: receiver, method: 'normalize', form }
    }
    case 'test': {
      const prefix = argument && regexText(receiver, 'prefix')
      return prefix === undefined
        ? undefined
        : { expression: argument, method: 'prefix', pattern: prefix }
    }
    case 'replace':
      return (
        literalReplacement(receiver, args) ??
        punctuationEscapeOperation(receiver, args)
      )
    default:
      return literalStringOperation(method, receiver, argument)
  }
}

export function punctuationEscapeOperation(
  receiver: Node | undefined,
  args: Node[] | undefined,
) {
  if (
    args?.length !== 2 ||
    args[0]?.type !== 'Literal' ||
    args[1]?.type !== 'Literal' ||
    args[1].value !== String.raw`\$&`
  ) {
    return undefined
  }
  const regex = args[0].regex as
    | { pattern?: unknown; flags?: unknown }
    | undefined
  return regex?.pattern === regexpPunctuation.source && regex.flags === 'g'
    ? { expression: receiver, method: 'escape-regexp-punctuation' as const }
    : undefined
}

export function literalStringOperation(
  method: string | undefined,
  receiver: Node | undefined,
  argument: Node | undefined,
):
  | {
      expression: Node | undefined
      method: 'prefix' | 'indexOf' | 'split'
      pattern: string
    }
  | undefined {
  if (argument?.type !== 'Literal' || typeof argument.value !== 'string') {
    return undefined
  }
  switch (method) {
    case 'startsWith':
      return { expression: receiver, method: 'prefix', pattern: argument.value }
    case 'indexOf':
    case 'split':
      return { expression: receiver, method, pattern: argument.value }
    default:
      return undefined
  }
}

export function literalNormalizationForm(
  args: Node[] | undefined,
): NormalizationForm | undefined {
  if (args?.length === 0) {
    return 'NFC'
  }
  if (args?.length === 1 && args[0]?.type === 'Literal') {
    const { value } = args[0]
    if (
      value === 'NFC' ||
      value === 'NFD' ||
      value === 'NFKC' ||
      value === 'NFKD'
    ) {
      return value
    }
  }
  return undefined
}

export function literalInteger(node: Node | undefined): number | undefined {
  const negative = node?.type === 'UnaryExpression' && node.operator === '-'
  const literal = negative ? child(node, 'argument') : node
  if (
    literal?.type !== 'Literal' ||
    typeof literal.value !== 'number' ||
    !Number.isSafeInteger(literal.value)
  ) {
    return undefined
  }
  return negative ? -literal.value : literal.value
}

export function literalReplacement(
  receiver: Node | undefined,
  args: Node[] | undefined,
):
  | {
      expression: Node | undefined
      method: 'replace'
      pattern: string
      replacement: string
      anchored: boolean
    }
  | undefined {
  if (args?.length !== 2) {
    return undefined
  }
  const prefix = regexText(args[0], 'global-prefix')
  const pattern = prefix ?? regexText(args[0], 'global')
  const replacement = args[1]?.value
  return pattern !== undefined &&
    args[1]?.type === 'Literal' &&
    typeof replacement === 'string' &&
    !replacement.includes('$')
    ? {
        expression: receiver,
        method: 'replace',
        pattern,
        replacement,
        anchored: prefix !== undefined,
      }
    : undefined
}
