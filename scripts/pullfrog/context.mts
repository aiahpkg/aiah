import { isMainModule } from '../../src/is-main-module.mts'
import {
  DEFAULT_FOCUSED_REVIEW_CONTEXT,
  gemmaContextTokens,
} from '../repo/smolmaxxing/context.mts'

export const REVIEW_OUTPUT_TOKENS = 512
export const DEFAULT_CONTEXT_TOKENS = 32_768

export function contextTokens(value = process.env.AIAH_CONTEXT): number {
  return gemmaContextTokens(value, DEFAULT_CONTEXT_TOKENS, 'AIAH_CONTEXT')
}

export function focusedContextTokens(value = process.env.AIAH_CONTEXT): number {
  const window = gemmaContextTokens(
    value,
    DEFAULT_FOCUSED_REVIEW_CONTEXT,
    'AIAH_CONTEXT',
  )
  if (window <= REVIEW_OUTPUT_TOKENS) {
    throw new Error(
      `The context window is too small for the ${REVIEW_OUTPUT_TOKENS}-token response reserve.`,
    )
  }
  return window
}

export function main(
  args = process.argv.slice(2),
  value = process.env.AIAH_CONTEXT,
): void {
  const tokens = args.includes('--focused')
    ? focusedContextTokens(value)
    : contextTokens(value)
  console.log('AIAH_CONTEXT=' + tokens)
}

if (isMainModule(import.meta.url)) {
  main()
}
