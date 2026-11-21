import { isMainModule } from '../../src/is-main-module.mts'
import { gemmaContextTokens } from '../repo/smolmaxxing/context.mts'

const DEFAULT_CONTEXT_TOKENS = 32_768
export const REVIEW_OUTPUT_TOKENS = 512

export function contextTokens(value = process.env.AIAH_CONTEXT): number {
  return gemmaContextTokens(value, DEFAULT_CONTEXT_TOKENS, 'AIAH_CONTEXT')
}

export function focusedContextTokens(value = process.env.AIAH_CONTEXT): number {
  const window = contextTokens(value)
  if (window <= REVIEW_OUTPUT_TOKENS) {
    throw new Error(
      `The context window is too small for the ${REVIEW_OUTPUT_TOKENS}-token response reserve.`,
    )
  }
  return window
}

if (isMainModule(import.meta.url)) {
  const tokens = process.argv.includes('--focused')
    ? focusedContextTokens()
    : contextTokens()
  console.log('AIAH_CONTEXT=' + tokens)
}
