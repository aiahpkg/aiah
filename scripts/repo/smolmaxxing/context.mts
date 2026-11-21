import { isMainModule } from '../../../src/is-main-module.mts'

// gemma4.context_length in the GGUF revision recorded in gemma.pin.
export const GEMMA_CONTEXT_LIMIT = 131_072
const DEFAULT_ACTION_CONTEXT = 4096

export function gemmaContextTokens(
  value: string | undefined,
  fallback: number,
  setting: string,
): number {
  const text = value || String(fallback)
  const tokens = Number(text)
  if (!/^[1-9]\d*$/.test(text) || tokens > GEMMA_CONTEXT_LIMIT) {
    throw new Error(
      `${setting} must be between 1 and ${GEMMA_CONTEXT_LIMIT} tokens.`,
    )
  }
  return tokens
}

if (isMainModule(import.meta.url)) {
  console.log(
    gemmaContextTokens(process.argv[2], DEFAULT_ACTION_CONTEXT, 'context'),
  )
}
