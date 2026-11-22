import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

import { expect, it, vi } from 'vitest'

import {
  DEFAULT_CONTEXT_TOKENS,
  contextTokens,
  focusedContextTokens,
  main,
} from '../../../../scripts/pullfrog/context.mts'
import {
  CI_PREFILL_TOKENS_PER_SECOND,
  DEFAULT_FOCUSED_REVIEW_CONTEXT,
  FOCUSED_REVIEW_TARGET_MS,
  REVIEW_REQUEST_TIMEOUT_MS,
} from '../../../../scripts/repo/smolmaxxing/context.mts'

it('applies the pinned Gemma ceiling in the action and focused review', () => {
  const actionContext = fileURLToPath(
    new URL(
      '../../../../scripts/repo/smolmaxxing/context.mts',
      import.meta.url,
    ),
  )
  const resolveActionContext = (value: string) =>
    execFileSync(process.execPath, [actionContext, value], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    }).trim()

  expect(resolveActionContext('')).toBe('4096')
  expect(resolveActionContext('131072')).toBe('131072')
  expect(() => resolveActionContext('131073')).toThrow()
  expect(contextTokens('')).toBe(DEFAULT_CONTEXT_TOKENS)
  expect(DEFAULT_CONTEXT_TOKENS).toBe(32_768)
  expect(focusedContextTokens('')).toBe(2400)
  expect(DEFAULT_FOCUSED_REVIEW_CONTEXT).toBe(
    Math.floor(
      (Math.min(FOCUSED_REVIEW_TARGET_MS, REVIEW_REQUEST_TIMEOUT_MS) / 1000) *
        CI_PREFILL_TOKENS_PER_SECOND,
    ),
  )
  expect(focusedContextTokens('513')).toBe(513)
  expect(focusedContextTokens('131072')).toBe(131_072)
  expect(() => focusedContextTokens('512')).toThrow(
    '512-token response reserve',
  )
  expect(() => focusedContextTokens('131073')).toThrow('131072 tokens')
})

it('prints the budget for regular and focused workflow requests', () => {
  const output = vi.spyOn(console, 'log').mockImplementation(() => {})
  main([], '')
  expect(output).toHaveBeenLastCalledWith('AIAH_CONTEXT=32768')
  main(['--focused'], '2000')
  expect(output).toHaveBeenLastCalledWith('AIAH_CONTEXT=2000')
})
