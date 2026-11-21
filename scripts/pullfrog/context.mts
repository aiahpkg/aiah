import { isMainModule } from '../../src/is-main-module.mts'

const DEFAULT_CONTEXT_TOKENS = 32_768

export function contextTokens(value = process.env.AIAH_CONTEXT): number {
  if (!value) {
    return DEFAULT_CONTEXT_TOKENS
  }
  const tokens = Number(value)
  if (!/^[1-9]\d*$/.test(value) || tokens > 131_072) {
    throw new Error('AIAH_CONTEXT must be between 1 and 131072 tokens.')
  }
  return tokens
}

if (isMainModule(import.meta.url)) {
  console.log('AIAH_CONTEXT=' + contextTokens())
}
