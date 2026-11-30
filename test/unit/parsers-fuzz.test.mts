// socket-lint: mirror-exempt — cross-cutting property/fuzz suite across control-tokens, semver, and SBOM scanner boundaries
/**
 * @file Property/fuzz tests for pure untrusted-input parsers:
 *
 *   - `src/control-tokens.mts` (chat template framing & round-trip)
 *   - `src/semver.mts` (total-order laws & affected-range safety)
 *   - `src/sbom-scan.mts` (arbitrary/corrupt SBOM input resilience).
 */

import fc from 'fast-check'
import { describe, expect, test } from 'vitest'

import {
  formatControlTokens,
  parseControlTokens,
} from '../../src/control-tokens.mts'
import { findSbomAnomalies } from '../../src/sbom-scan.mts'
import {
  compareSemverVersions,
  isVersionInAffectedRange,
  parseSemverParts,
} from '../../src/semver.mts'

const semverStringArb = fc.oneof(
  fc.string({ maxLength: 40 }),
  fc
    .tuple(
      fc.integer({ min: 0, max: 999 }),
      fc.integer({ min: 0, max: 999 }),
      fc.integer({ min: 0, max: 999 }),
    )
    .map(([a, b, c]) => `${a}.${b}.${c}`),
  fc.constantFrom(
    '',
    '0.0.0',
    '1.2.3-alpha.1',
    'v1.2.3',
    '...',
    'NaN.Infinity.-1',
    '999999999.0.0',
  ),
)

describe.concurrent('pure parser property & fuzz suites', () => {
  test.concurrent('parseControlTokens never throws on arbitrary or adversarial control-token strings', () => {
    const adversarialArb = fc.oneof(
      fc.string({ maxLength: 300 }),
      fc.constantFrom(
        '',
        '<|turn>user\nhi<turn|>',
        '<|turn>model\n<|thought>secret<thought|>answer<turn|>',
        '<|turn>user\nunclosed',
        '<|turn><|turn><turn|><turn|>',
        '<|turn>system\n\u0000\n<turn|>',
      ),
    )
    fc.assert(
      fc.property(adversarialArb, input => {
        const messages = parseControlTokens(input)
        expect(Array.isArray(messages)).toBe(true)
        for (const msg of messages) {
          expect(['system', 'user', 'assistant']).toContain(msg.role)
          expect(typeof msg.content).toBe('string')
        }
      }),
      { numRuns: 200 },
    )
  })

  test.concurrent('formatControlTokens and parseControlTokens round-trip ordinary messages', () => {
    const safeTextArb = fc
      .string({ minLength: 1, maxLength: 120 })
      .filter(
        s =>
          s.trim().length > 0 &&
          !s.includes('<|turn>') &&
          !s.includes('<turn|>'),
      )
    const messageArb = fc.record({
      role: fc.constantFrom(
        'system' as const,
        'user' as const,
        'assistant' as const,
      ),
      content: safeTextArb,
    })
    fc.assert(
      fc.property(
        fc.array(messageArb, { minLength: 1, maxLength: 8 }),
        messages => {
          const formatted = formatControlTokens(messages)
          const parsed = parseControlTokens(formatted)
          expect(parsed).toHaveLength(messages.length)
          for (let i = 0; i < messages.length; i++) {
            expect(parsed[i]?.role).toBe(messages[i]?.role)
            expect(parsed[i]?.content).toBe(messages[i]?.content.trim())
          }
        },
      ),
      { numRuns: 150 },
    )
  })

  test.concurrent('compareSemverVersions satisfies reflexivity and antisymmetry on arbitrary strings', () => {
    fc.assert(
      fc.property(semverStringArb, semverStringArb, (a, b) => {
        const pa = parseSemverParts(a)
        expect(Number.isFinite(pa.major)).toBe(true)
        expect(Number.isFinite(pa.minor)).toBe(true)
        expect(Number.isFinite(pa.patch)).toBe(true)
        expect(compareSemverVersions(a, a)).toBe(0)
        expect(Math.sign(compareSemverVersions(a, b)) + 0).toBe(
          -Math.sign(compareSemverVersions(b, a)) + 0,
        )
      }),
      { numRuns: 250 },
    )
  })

  test.concurrent('isVersionInAffectedRange only matches explicit < and <= upper bounds', () => {
    fc.assert(
      fc.property(
        semverStringArb,
        fc.string({ maxLength: 40 }),
        (version, range) => {
          const matched = isVersionInAffectedRange(version, range)
          expect(typeof matched).toBe('boolean')
          if (!range.trim().startsWith('<')) {
            expect(matched).toBe(false)
          }
        },
      ),
      { numRuns: 250 },
    )
  })

  test.concurrent('findSbomAnomalies is total and deterministic on arbitrary/corrupt SBOM text', () => {
    fc.assert(
      fc.property(fc.oneof(fc.string({ maxLength: 400 }), fc.json()), text => {
        const first = findSbomAnomalies(text)
        const second = findSbomAnomalies(text)
        expect(Array.isArray(first)).toBe(true)
        expect(first).toEqual(second)
      }),
      { numRuns: 200 },
    )
  })
})
