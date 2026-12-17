import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { loadBotConfig } from '../../../scripts/bot/config.mts'
import {
  isSignOffOrEmpty,
  maskIgnoredRegions,
  parseBotCommand,
  parseBotCommandMatch,
  validateSafeRepoPath,
} from '../../../scripts/bot/grammar.mts'

const repoRoot = fileURLToPath(new URL('../../..', import.meta.url))
const config = loadBotConfig(repoRoot)

describe('aiah-bot command grammar', () => {
  describe('trigger placement and case sensitivity', () => {
    it('recognizes /aiah and /AIAH at line start and with optional [agent] prefix', () => {
      const lower = parseBotCommand(
        '/aiah Where is this error handled?',
        config,
      )
      expect(lower).toMatchObject({
        kind: 'question',
        prompt: 'Where is this error handled?',
        agentPrefixed: false,
      })

      const upper = parseBotCommand(
        '  /AIAH Review this change for bugs.',
        config,
      )
      expect(upper).toMatchObject({
        kind: 'review',
        prompt: 'Review this change for bugs.',
        agentPrefixed: false,
      })

      const prefixed = parseBotCommand('[agent] /aiah run lint', config)
      expect(prefixed).toMatchObject({
        kind: 'run',
        check: { name: 'lint', flags: [] },
        agentPrefixed: true,
      })

      const upperPrefix = parseBotCommand('[AGENT]   /AIAH run build', config)
      expect(upperPrefix).toMatchObject({
        kind: 'run',
        check: { name: 'build', flags: [] },
        agentPrefixed: true,
      })
    })

    it('recognizes /aiah at sentence starts after ., ?, or !', () => {
      expect(
        parseBotCommand(
          'Looks solid. /aiah Review this change for bugs.',
          config,
        ),
      ).toMatchObject({
        kind: 'review',
        prompt: 'Review this change for bugs.',
      })

      expect(
        parseBotCommand('Did CI pass? /AIAH run typecheck', config),
      ).toMatchObject({
        kind: 'run',
        check: { name: 'typecheck', flags: [] },
      })

      expect(
        parseBotCommand('Nice fix! /aiah Where is this error handled?', config),
      ).toMatchObject({
        kind: 'question',
        prompt: 'Where is this error handled?',
      })
    })

    it('preserves exact offsets even when emoji surrogate pairs precede the command', () => {
      const body = '🤖 🚀 Looks good! /aiah run lint'
      expect(maskIgnoredRegions(body).length).toBe(body.length)
      expect(parseBotCommand(body, config)).toMatchObject({
        kind: 'run',
        check: { name: 'lint', flags: [] },
      })
    })
  })

  describe('ignored Markdown and HTML contexts', () => {
    it('ignores examples inside block quotes, fenced code, suggestions, inline code, HTML comments, <code>, and <pre>', () => {
      const samples = [
        '> /aiah run lint',
        '  >> /aiah Where is this handled?',
        '```\n/aiah run lint\n```',
        '~~~bash\n/aiah run typecheck\n~~~',
        '```suggestion\n/aiah run build\n```',
        'Use `/aiah run lint` or ``/aiah run test`` to trigger.',
        '<!-- /aiah run lint -->',
        '<!--\n/aiah run lint\n-->',
        '<code>/aiah run lint</code>',
        '<CODE class="lang-sh">/aiah run lint</CODE>',
        '<pre>\n/aiah run lint\n</pre>',
        '<pre><code>/aiah run lint</code></pre>',
      ]
      for (const sample of samples) {
        expect(parseBotCommand(sample, config), sample).toBeUndefined()
      }
    })

    it('accepts a real command placed below an ignored example', () => {
      const belowQuote = '> Example: /aiah run lint\n\n/aiah run typecheck'
      expect(parseBotCommand(belowQuote, config)).toMatchObject({
        kind: 'run',
        check: { name: 'typecheck', flags: [] },
      })

      const belowFence =
        '```md\n/aiah run lint\n```\n/aiah Where is this error handled?'
      expect(parseBotCommand(belowFence, config)).toMatchObject({
        kind: 'question',
        prompt: 'Where is this error handled?',
      })

      const belowHtml =
        '<!-- /aiah run lint -->\n<pre>\n```\n/aiah run build\n</pre>\n/aiah run check:package'
      expect(parseBotCommand(belowHtml, config)).toMatchObject({
        kind: 'run',
        check: { name: 'check:package', flags: [] },
      })

      const belowFenceWithPre = '```html\n<pre>\n```\n/aiah run lint'
      expect(parseBotCommand(belowFenceWithPre, config)).toMatchObject({
        kind: 'run',
        check: { name: 'lint', flags: [] },
      })

      const afterInlineCode = 'Avoid `/aiah run build`. /aiah run lint'
      expect(parseBotCommand(afterInlineCode, config)).toMatchObject({
        kind: 'run',
        check: { name: 'lint', flags: [] },
      })

      // Backslash-escaped backtick must not pair with a later inline code span and swallow /aiah.
      const escapedTick = 'Type \\` here. /aiah Where is `foo` defined?'
      expect(parseBotCommand(escapedTick, config)).toMatchObject({
        kind: 'question',
        prompt: 'Where is `foo` defined?',
      })
    })

    it('does not create fake line/sentence triggers from masked spans or 4-space indented code blocks', () => {
      const falsePositives = [
        '`foo` /aiah run lint',
        '<code>foo</code> /aiah run lint',
        'Done. `foo` /aiah run lint',
        'Example:\n\n    /aiah run lint',
        'Example:\n\n    Sentence one. /aiah run lint',
        '\t/aiah run lint',
        '\tDone! /aiah run build',
      ]
      for (const sample of falsePositives) {
        expect(parseBotCommand(sample, config), sample).toBeUndefined()
      }

      // Unclosed HTML tags inside an indented code block must not swallow a real command below.
      const afterIndentedHtml =
        'Example:\n\n    <pre>\n    Done. /aiah run build\n\n/aiah run typecheck'
      expect(parseBotCommand(afterIndentedHtml, config)).toMatchObject({
        kind: 'run',
        check: { name: 'typecheck', flags: [] },
      })

      // Adversarial HTML comments, quoted attributes inside <pre>, nested fences, and list-indented fences.
      const adversarialIgnored = [
        '<pre>\n<!-- </pre> -->\n/aiah run build\n</pre>',
        '<pre>\n<span title="</pre>">Done. /aiah run build</span>\n</pre>',
        '````md\n```\n/aiah run build\n```\n/aiah run test\n````',
        '- Example:\n    ~~~sh\n    Done. /aiah run build\n    ~~~',
      ]
      for (const sample of adversarialIgnored) {
        expect(parseBotCommand(sample, config), sample).toBeUndefined()
      }

      // Unquoted `<` expressions like `a<b` inside <pre> must not swallow the real </pre> close tag.
      const ltExprInPre = '<pre>\nif (a<b) return\n</pre>\n/aiah run lint'
      expect(parseBotCommand(ltExprInPre, config)).toMatchObject({
        kind: 'run',
        check: { name: 'lint', flags: [] },
      })

      // Disabling allowAgentPrefix rejects [agent] /aiah at line start.
      const noAgentCfg = {
        ...config,
        trigger: { ...config.trigger, allowAgentPrefix: false },
      }
      expect(
        parseBotCommand('[agent] /aiah run lint', noAgentCfg),
      ).toBeUndefined()

      // CRLF input and maxRequestChars truncation preserve command parsing.
      const longBody = `/aiah ${'q'.repeat(config.budgets.maxRequestChars + 200)}\r\n`
      const truncated = parseBotCommand(longBody, config)
      expect(truncated).toMatchObject({
        kind: 'question',
        truncated: true,
      })
      expect(truncated?.rawRequest.length).toBe(config.budgets.maxRequestChars)
    })
  })

  describe('lookalikes and sign-off links', () => {
    it('ignores lookalikes and path/URL occurrences', () => {
      const lookalikes = [
        '/aiah.yaml',
        '/aiah-bot is configured',
        '/aiah(blah) test',
        '/aiah/scripts/bot.mts',
        'Check /aiah.yaml for details.',
        'See https://github.com/aiahpkg/aiah for info.',
        'Edit scripts/aiah now.',
        'mid-sentence /aiah run lint without sentence punctuation',
      ]
      for (const sample of lookalikes) {
        expect(parseBotCommand(sample, config), sample).toBeUndefined()
      }
    })

    it('ignores bare triggers and sign-off links alone', () => {
      const signOffs = [
        '/aiah',
        '/aiah   ',
        '/aiah [aiah](https://github.com/aiahpkg/aiah)',
        '/aiah — [Aiah Bot](https://github.com/aiahpkg/aiah)',
        '/aiah https://github.com/aiahpkg/aiah',
        '/aiah <https://github.com/aiahpkg/aiah>',
        '/aiah <!-- marker -->',
        '/aiah [wiki](https://en.wikipedia.org/wiki/Foo_(bar)_baz)',
        '/aiah [aiah](https://github.com/aiahpkg/aiah "Aiah Bot")',
        '/aiah [aiah][1]\n\n[1]: https://github.com/aiahpkg/aiah',
        '/aiah [aiah]\n\n[aiah]: https://github.com/aiahpkg/aiah "Aiah Bot"',
        '/aiah [![badge](https://img.shields.io/b.svg) Aiah](https://github.com/aiahpkg/aiah)',
      ]
      for (const sample of signOffs) {
        expect(parseBotCommand(sample, config), sample).toBeUndefined()
      }
      expect(isSignOffOrEmpty('[aiah](https://example.com)')).toBe(true)
      expect(isSignOffOrEmpty('[not-defined]')).toBe(false)
      expect(
        isSignOffOrEmpty('Check [docs][1]\n\n[1]: https://example.com'),
      ).toBe(false)
      expect(isSignOffOrEmpty('Compare https://example.com with main')).toBe(
        false,
      )
    })

    it('skips a leading sign-off trigger and parses a real command below it', () => {
      const text =
        '/aiah [aiah](https://github.com/aiahpkg/aiah)\n/aiah run lint'
      expect(parseBotCommand(text, config)).toMatchObject({
        kind: 'run',
        check: { name: 'lint', flags: [] },
      })
    })
  })

  describe('named checks, single-file targeting, flags, auto, and structured tasks', () => {
    it('parses all allowed named checks with optional pnpm / pnpm run prefixes', () => {
      expect(parseBotCommand('/aiah run lint', config)).toMatchObject({
        kind: 'run',
        check: { name: 'lint', flags: [] },
      })
      expect(parseBotCommand('/aiah run pnpm typecheck', config)).toMatchObject(
        {
          kind: 'run',
          check: { name: 'typecheck', flags: [] },
        },
      )
      expect(
        parseBotCommand('/aiah run pnpm run check:package', config),
      ).toMatchObject({
        kind: 'run',
        check: { name: 'check:package', flags: [] },
      })
      expect(parseBotCommand('/aiah run build', config)).toMatchObject({
        kind: 'run',
        check: { name: 'build', flags: [] },
      })
    })

    it('parses single-file path and approved Vitest flags on the same line only', () => {
      const parsed = parseBotCommand(
        '/aiah run test test/unit/bot/grammar.test.mts --bail=1 --reporter=verbose --maxWorkers=2\nPlease explain any failure.',
        config,
      )
      expect(parsed).toMatchObject({
        kind: 'run',
        check: {
          name: 'test',
          file: 'test/unit/bot/grammar.test.mts',
          flags: ['--bail=1', '--reporter=verbose', '--maxWorkers=2'],
        },
        note: 'Please explain any failure.',
      })

      const flagsFirst = parseBotCommand(
        '/aiah run pnpm test --maxWorkers=1 test/unit/bot/config.test.mts --bail=1',
        config,
      )
      expect(flagsFirst).toMatchObject({
        kind: 'run',
        check: {
          name: 'test',
          file: 'test/unit/bot/config.test.mts',
          flags: ['--maxWorkers=1', '--bail=1'],
        },
      })
    })

    it('rejects unsafe paths, multiple files, unapproved flags, and unknown checks', () => {
      expect(
        parseBotCommand('/aiah run test ../etc/passwd', config),
      ).toMatchObject({ kind: 'invalid' })
      expect(
        parseBotCommand('/aiah run test /etc/passwd', config),
      ).toMatchObject({ kind: 'invalid' })
      expect(
        parseBotCommand('/aiah run test a.test.mts b.test.mts', config),
      ).toMatchObject({ kind: 'invalid' })
      expect(
        parseBotCommand('/aiah run test --config=evil.js', config),
      ).toMatchObject({ kind: 'invalid' })
      expect(
        parseBotCommand('/aiah run test --maxWorkers=8', config),
      ).toMatchObject({ kind: 'invalid' })
      expect(
        parseBotCommand('/aiah run lint src/index.mts', config),
      ).toMatchObject({ kind: 'invalid' })
      expect(parseBotCommand('/aiah run shell', config)).toMatchObject({
        kind: 'invalid',
      })
      expect(parseBotCommand('/aiah run pnpm auto', config)).toMatchObject({
        kind: 'invalid',
      })
      expect(validateSafeRepoPath('src/foo/../bar.mts')).toBeUndefined()
      expect(validateSafeRepoPath('src/foo;rm.mts')).toBeUndefined()
      expect(validateSafeRepoPath('test/unit/bot/grammar.test.mts')).toBe(
        'test/unit/bot/grammar.test.mts',
      )
    })

    it('parses /aiah run auto and Aiah-native structured tasks', () => {
      expect(
        parseBotCommand(
          '/aiah run auto Did the grammar parser change break anything?',
          config,
        ),
      ).toMatchObject({
        kind: 'run-auto',
        question: 'Did the grammar parser change break anything?',
      })

      expect(parseBotCommand('/aiah summarize', config)).toMatchObject({
        kind: 'task',
        task: 'summarize',
        prompt: '',
      })
      expect(
        parseBotCommand('/aiah triage: prioritize regressions', config),
      ).toMatchObject({
        kind: 'task',
        task: 'triage',
        prompt: 'prioritize regressions',
      })
      expect(parseBotCommand('/aiah commit-msg', config)).toMatchObject({
        kind: 'task',
        task: 'commit-msg',
      })

      const matched = parseBotCommandMatch(
        'Issue details: crash on empty stdin in src/cli.mts.\n\n/aiah triage',
        config,
      )
      expect(matched?.command).toMatchObject({ kind: 'task', task: 'triage' })
      expect(matched?.precedingContext).toContain('crash on empty stdin')
    })
  })
})
