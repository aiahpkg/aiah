import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

import { expect, it } from 'vitest'

import {
  contextTokens,
  focusedContextTokens,
} from '../../../../scripts/pullfrog/context.mts'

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
  expect(contextTokens('')).toBe(32_768)
  expect(focusedContextTokens('513')).toBe(513)
  expect(focusedContextTokens('131072')).toBe(131_072)
  expect(() => focusedContextTokens('512')).toThrow(
    '512-token response reserve',
  )
  expect(() => focusedContextTokens('131073')).toThrow('131072 tokens')
})
