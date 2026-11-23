import assert from 'node:assert/strict'
import { test } from 'node:test'
import { fallback } from './aiah-publisher-canary.mjs'

test('preserves a configured zero', () => { assert.equal(fallback(0), 0) })
