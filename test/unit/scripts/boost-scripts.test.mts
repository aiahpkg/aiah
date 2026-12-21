import { spawnSync } from 'node:child_process'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readlinkSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import {
  detectHotLoopSimdSpills,
  extractElfBssBytes,
  filterUnexpectedHotLoopSpills,
  findCrossFamilySymbols,
  MAX_BSS_BYTES,
  parseNmSymbols,
} from '../../../scripts/boot/metal/check/elf-audit.mts'
import { extractIsaFunctionDefs } from '../../../scripts/check/codify-extra.mts'
import {
  compareSameIsaMetrics,
  extractGuestPinFromLogs,
  parseMetalRunMetrics,
  runMetalAb,
  runMetalPublish,
} from '../../../scripts/boot/metal/ci.mts'
import { parseMetalGenerationLog } from '../../../scripts/boot/metal/ci/roofline-summary.mts'
import { resolveMetalWorkflowStepScript } from '../../../scripts/boot/metal/ci/workflow-steps.mts'
import { assertBotReplyComments, runBotE2e } from '../../../scripts/bot/e2e.mts'
import {
  isRegistryQuarantineError,
  NPM_SMOKE_QUARANTINED_EXIT_CODE,
  runNpmSmoke,
} from '../../../scripts/check/npm-smoke.mts'
import { findUnexpectedSnapshotFiles } from '../../../scripts/check/snapshot-files.mts'
import {
  buildWebGpuHarnessHtml,
  collectAllWgslVariants,
  findChromeExecutable,
  validateWgslVariantsStatically,
  WEBGPU_UNAVAILABLE_EXIT_CODE,
} from '../../../scripts/check/webgpu-smoke.mts'
import { normalizeCacheSymlinks } from '../../../scripts/ci/conformance-setup.mts'
import {
  verifyCachedValidation,
  verifyRestoredRuntime,
} from '../../../scripts/ci/prebake-workflow.mts'
import { resolveDistTag } from '../../../scripts/ci/publish-npm.mts'
import { resolveReleaseTarget } from '../../../scripts/ci/release-github.mts'
import {
  checkIdToFunctionName,
  scaffoldCodifyCheck,
  validateCodifyCheckId,
} from '../../../scripts/codify-new.mts'
import { runNpmApprove } from '../../../scripts/npm-approve.mts'
import {
  collectNpmStaged,
  parsePnpmStageList,
} from '../../../scripts/npm-staged.mts'
import { REPO_ROOT } from '../../../scripts/paths/root.mts'
import {
  collectReleaseStatus,
  parseRemoteSemverTagMap,
  parseRemoteSemverTags,
} from '../../../scripts/release-status.mts'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = mkdtempSync(path.join(tmpdir(), 'aiah-boost-test-'))
  tempDirs.push(dir)
  return dir
}

function writeFixture(root: string, rel: string, content: string): void {
  const full = path.join(root, rel)
  mkdirSync(path.dirname(full), { recursive: true })
  writeFileSync(full, content, 'utf8')
}

function buildSyntheticElf64(bssSize: number): Buffer {
  // Minimal ELF64 with 3 sections: null, .shstrtab, .bss
  const strTab = Buffer.from('\0.shstrtab\0.bss\0', 'utf8')
  const shoff = 64 + strTab.length
  const shentsize = 64
  const shnum = 3
  const buf = Buffer.alloc(shoff + shentsize * shnum)
  buf[0] = 0x7f
  buf[1] = 0x45
  buf[2] = 0x4c
  buf[3] = 0x46
  buf[4] = 2 // ELFCLASS64
  buf[5] = 1 // little-endian
  buf.writeBigUInt64LE(BigInt(shoff), 40)
  buf.writeUInt16LE(shentsize, 58)
  buf.writeUInt16LE(shnum, 60)
  buf.writeUInt16LE(1, 62) // shstrndx = 1
  strTab.copy(buf, 64)

  // Section 1: .shstrtab
  const sh1 = shoff + shentsize
  buf.writeUInt32LE(1, sh1) // name offset ".shstrtab"
  buf.writeUInt32LE(3, sh1 + 4) // SHT_STRTAB
  buf.writeBigUInt64LE(64n, sh1 + 24)
  buf.writeBigUInt64LE(BigInt(strTab.length), sh1 + 32)

  // Section 2: .bss
  const sh2 = shoff + 2 * shentsize
  buf.writeUInt32LE(11, sh2) // name offset ".bss"
  buf.writeUInt32LE(8, sh2 + 4) // SHT_NOBITS
  buf.writeBigUInt64LE(BigInt(bssSize), sh2 + 32)
  return buf
}

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('scripts/release-status.mts', () => {
  it('emits up-to-date, bump-needed, ready-to-publish, version-drift, and journal-in-progress verdicts', async () => {
    const dir = makeTempDir()
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: '@aiah/core', version: '0.2.2', private: false }),
    )
    writeFixture(
      dir,
      'packages/node/package.json',
      JSON.stringify({ name: '@aiah/node', version: '0.2.2', private: false }),
    )
    writeFixture(dir, '.config/release.json', JSON.stringify({ tag: 'v0.2.2' }))

    const gitClean = (args: readonly string[]) => {
      if (args[0] === 'describe') {
        return 'v0.2.2'
      }
      if (args[0] === 'rev-list') {
        return '0'
      }
      return ''
    }
    const upToDate = await collectReleaseStatus(
      { root: dir },
      { fetchRegistryVersion: async () => '0.2.2', runGit: gitClean },
    )
    expect(upToDate.verdict).toBe('up-to-date')
    expect(upToDate.ok).toBe(true)

    const bumpNeeded = await collectReleaseStatus(
      { root: dir },
      {
        fetchRegistryVersion: async () => '0.2.2',
        runGit: args =>
          args[0] === 'describe'
            ? 'v0.2.2'
            : args[0] === 'rev-list'
              ? '3'
              : 'abc1234 feat: new thing',
      },
    )
    expect(bumpNeeded.verdict).toBe('bump-needed')
    expect(bumpNeeded.commitsSinceTag).toBe(3)

    const ready = await collectReleaseStatus(
      { root: dir },
      { fetchRegistryVersion: async () => '0.2.1', runGit: gitClean },
    )
    expect(ready.verdict).toBe('ready-to-publish')

    // Active journal takes precedence.
    writeFixture(
      dir,
      '.cache/vowen/npm-publish/journal.json',
      JSON.stringify({ targetVersion: '0.2.2', staged: [] }),
    )
    const journalActive = await collectReleaseStatus(
      { root: dir },
      { fetchRegistryVersion: async () => '0.2.2', runGit: gitClean },
    )
    expect(journalActive.verdict).toBe('journal-in-progress')
    rmSync(path.join(dir, '.cache/vowen/npm-publish/journal.json'))

    // Release tag drift -> version-drift + ok=false.
    writeFixture(dir, '.config/release.json', JSON.stringify({ tag: 'v0.2.1' }))
    const drift = await collectReleaseStatus(
      { root: dir, offline: true },
      { runGit: gitClean },
    )
    expect(drift.verdict).toBe('version-drift')
    expect(drift.ok).toBe(false)
  })

  it('distinguishes src/ commits vs docs/tooling commits and inspects remote tags', async () => {
    expect(
      parseRemoteSemverTags(
        [
          'aaaa111\trefs/tags/v0.2.0',
          'bbbb222\trefs/tags/v0.2.2',
          'cccc333\trefs/tags/v0.2.2^{}',
          'dddd444\trefs/tags/v0.2.1',
          'eeee555\trefs/tags/metal-latest',
        ].join('\n'),
      ),
    ).toEqual(['v0.2.2', 'v0.2.1', 'v0.2.0'])

    const dir = makeTempDir()
    writeFixture(
      dir,
      'package.json',
      JSON.stringify({ name: '@aiah/core', version: '0.2.2', private: false }),
    )
    writeFixture(dir, '.config/release.json', JSON.stringify({ tag: 'v0.2.2' }))

    // Docs/tooling-only commits (0 src/package changes) -> bump-optional.
    const docsOnly = await collectReleaseStatus(
      { root: dir },
      {
        fetchRegistryVersion: async () => '0.2.2',
        runGit: args => {
          if (args[0] === 'describe') {
            return 'v0.2.2'
          }
          if (args[0] === 'ls-remote') {
            return 'aaaa111\trefs/tags/v0.2.2\n'
          }
          if (args[0] === 'rev-list') {
            return args.includes('src/') ? '0' : '2'
          }
          if (args[0] === 'log') {
            return args.includes('src/')
              ? ''
              : 'aaa1111 docs: update readme\nbbb2222 chore: tweak script'
          }
          return ''
        },
      },
    )
    expect(docsOnly.ok).toBe(true)
    expect(docsOnly.verdict).toBe('bump-optional')
    expect(docsOnly.commitsSinceTag).toBe(2)
    expect(docsOnly.srcCommitsSinceTag).toBe(0)
    expect(docsOnly.nonSrcCommitsSinceTag).toBe(2)
    expect(docsOnly.latestRemoteTag).toBe('v0.2.2')
    expect(docsOnly.remoteTagExists).toBe(true)
    expect(docsOnly.remoteTagAhead).toBe(false)

    // Mixed commits with 1 src/ change -> bump-needed.
    const srcChanged = await collectReleaseStatus(
      { root: dir },
      {
        fetchRegistryVersion: async () => '0.2.2',
        runGit: args => {
          if (args[0] === 'describe') {
            return 'v0.2.1'
          }
          if (args[0] === 'ls-remote') {
            return 'aaaa111\trefs/tags/v0.2.2\n'
          }
          if (args[0] === 'rev-list') {
            return args.includes('src/') ? '1' : '3'
          }
          if (args[0] === 'log') {
            return args.includes('src/')
              ? 'ccc3333 feat(webgpu): cooperative attention'
              : 'ccc3333 feat(webgpu): cooperative attention\naaa1111 docs: update readme\nbbb2222 chore: tweak script'
          }
          return ''
        },
      },
    )
    expect(srcChanged.ok).toBe(true)
    expect(srcChanged.verdict).toBe('bump-needed')
    expect(srcChanged.srcCommitsSinceTag).toBe(1)
    expect(srcChanged.nonSrcCommitsSinceTag).toBe(2)
    expect(srcChanged.srcCommits).toEqual([
      'ccc3333 feat(webgpu): cooperative attention',
    ])
    expect(srcChanged.nonSrcCommits).toHaveLength(2)
    expect(srcChanged.remoteTagAhead).toBe(true)

    // Remote tag ahead of local package.json version -> version-drift.
    const remoteAhead = await collectReleaseStatus(
      { root: dir },
      {
        fetchRegistryVersion: async () => '0.2.2',
        runGit: args => {
          if (args[0] === 'describe') {
            return 'v0.2.2'
          }
          if (args[0] === 'ls-remote') {
            return 'ffff999\trefs/tags/v0.2.3\n'
          }
          if (args[0] === 'rev-list') {
            return '0'
          }
          return ''
        },
      },
    )
    expect(remoteAhead.ok).toBe(false)
    expect(remoteAhead.verdict).toBe('version-drift')
    expect(remoteAhead.driftErrors[0]).toContain('v0.2.3')

    // Annotated remote tag resolves peeled commit SHA (^{}) and avoids stale local tag false bump-needed.
    const tagMap = parseRemoteSemverTagMap(
      [
        'aaaa111\trefs/tags/v0.2.2',
        'bbbb222\trefs/tags/v0.2.2^{}',
        'cccc333\trefs/tags/metal-latest',
      ].join('\n'),
    )
    expect(tagMap.get('v0.2.2')).toBe('bbbb222')
    expect(tagMap.has('metal-latest')).toBe(false)

    const usedRanges: string[] = []
    const staleLocal = await collectReleaseStatus(
      { root: dir },
      {
        fetchRegistryVersion: async () => '0.2.2',
        runGit: args => {
          if (args[0] === 'describe') {
            return 'v0.2.1'
          }
          if (args[0] === 'ls-remote') {
            return 'aaaa111\trefs/tags/v0.2.2\nbbbb222\trefs/tags/v0.2.2^{}\n'
          }
          if (args[0] === 'cat-file') {
            return ''
          }
          if (args[0] === 'rev-list') {
            usedRanges.push(args[2] ?? '')
            return '0'
          }
          return ''
        },
      },
    )
    expect(staleLocal.verdict).toBe('up-to-date')
    expect(staleLocal.remoteTagAhead).toBe(true)
    expect(usedRanges).toContain('bbbb222..HEAD')
  })
})

describe('scripts/codify-new.mts', () => {
  it('validates ids and scaffolds a new check + test stub into a fixture repo', () => {
    expect(checkIdToFunctionName('manifest-fields')).toBe('checkManifestFields')
    expect(() => validateCodifyCheckId('BadCase')).toThrow()
    expect(() => validateCodifyCheckId('a--b')).toThrow()

    const dir = makeTempDir()
    writeFixture(
      dir,
      'scripts/check/codify.mts',
      readFileSync(path.join(REPO_ROOT, 'scripts/check/codify.mts'), 'utf8'),
    )
    writeFixture(
      dir,
      'scripts/check/codify/types.mts',
      readFileSync(
        path.join(REPO_ROOT, 'scripts/check/codify/types.mts'),
        'utf8',
      ),
    )
    writeFixture(
      dir,
      'test/unit/scripts/codify.test.mts',
      readFileSync(
        path.join(REPO_ROOT, 'test/unit/scripts/codify.test.mts'),
        'utf8',
      ),
    )

    const dry = scaffoldCodifyCheck({
      id: 'license-headers',
      root: dir,
      dryRun: true,
    })
    expect(dry.ok).toBe(true)
    expect(dry.functionName).toBe('checkLicenseHeaders')
    expect(dry.modulePath).toBe('scripts/check/codify/license-headers.mts')

    const applied = scaffoldCodifyCheck({
      id: 'license-headers',
      summary: 'All files have license headers.',
      root: dir,
    })
    expect(applied.ok).toBe(true)
    const typesSrc = readFileSync(
      path.join(dir, 'scripts/check/codify/types.mts'),
      'utf8',
    )
    expect(typesSrc).toContain("| 'license-headers'")
    const moduleSrc = readFileSync(
      path.join(dir, 'scripts/check/codify/license-headers.mts'),
      'utf8',
    )
    expect(moduleSrc).toContain('export function checkLicenseHeaders(')
    const codifySrc = readFileSync(
      path.join(dir, 'scripts/check/codify.mts'),
      'utf8',
    )
    expect(codifySrc).toContain(
      "import { checkLicenseHeaders } from './codify/license-headers.mts'",
    )
    expect(codifySrc).toContain(
      "'license-headers': root => checkLicenseHeaders(root),",
    )

    const testSrc = readFileSync(
      path.join(dir, 'test/unit/scripts/codify.test.mts'),
      'utf8',
    )
    expect(testSrc).toContain("describe('check:codify — license-headers'")

    // Duplicate id is rejected.
    expect(() =>
      scaffoldCodifyCheck({ id: 'license-headers', root: dir }),
    ).toThrow('already exists')
  })
})

describe('scripts/bot/e2e.mts', () => {
  it('executes full draft-PR lifecycle, asserts reply + proof badge, and cleans up in finally even on error', async () => {
    const calls: string[] = []
    let commentPosted = false
    const responses = new Map<string, string>([
      ['api repos/aiahpkg/aiah/git/ref/heads/main', 'a'.repeat(40)],
      [`api repos/aiahpkg/aiah/git/commits/${'a'.repeat(40)}`, 'b'.repeat(40)],
      ['api repos/aiahpkg/aiah/git/commits', 'c'.repeat(40)],
      ['pr create', 'https://github.com/aiahpkg/aiah/pull/999'],
      [
        'api repos/aiahpkg/aiah/issues/999/comments',
        JSON.stringify([
          { body: '/aiah run check:codify', user: { login: 'dev' } },
          {
            body: 'All checks passed.\n<!-- aiah-proof: abc123 -->',
            user: { login: 'github-actions[bot]' },
          },
        ]),
      ],
    ])
    const report = await runBotE2e(
      { repo: 'aiahpkg/aiah', command: '/aiah run check:codify' },
      {
        now: () => 1_700_000_000_000,
        sleep: async () => {},
        runCmd: (_cmd, args) => {
          calls.push(args.join(' '))
          if (args[0] === 'pr' && args[1] === 'comment') {
            commentPosted = true
            return ''
          }
          if (args[0] === 'run' && args[1] === 'list') {
            return JSON.stringify(
              commentPosted
                ? [
                    {
                      databaseId: 4242,
                      // Deliberately earlier than local clock to prove NTP clock-skew resilience.
                      createdAt: '2023-11-14T22:13:05.000Z',
                      event: 'issue_comment',
                    },
                    {
                      databaseId: 4111,
                      createdAt: '2023-11-14T22:13:20.000Z',
                      event: 'pull_request',
                    },
                    {
                      databaseId: 4000,
                      createdAt: '2023-11-14T22:13:20.000Z',
                      event: 'issue_comment',
                    },
                  ]
                : [
                    {
                      databaseId: 4000,
                      createdAt: '2023-11-14T22:13:20.000Z',
                      event: 'issue_comment',
                    },
                  ],
            )
          }
          return responses.get(`${args[0]} ${args[1]}`) ?? ''
        },
      },
    )
    expect(report.ok).toBe(true)
    expect(report.prNumber).toBe(999)
    expect(report.runId).toBe(4242)
    expect(report.proofBadgePresent).toBe(true)
    expect(report.cleanedUp).toBe(true)
    expect(
      calls.some(
        c => c.startsWith('run list') && c.includes('--event issue_comment'),
      ),
    ).toBe(true)
    expect(calls.some(c => c.startsWith('pr close 999'))).toBe(true)
    expect(calls.some(c => c.includes('--method DELETE'))).toBe(true)

    // Missing proof badge fails assertion cleanly (and plain English "proof:" prose must not satisfy it).
    const missingProof = assertBotReplyComments(
      [
        {
          body: 'Aiah says hello. As proof: all checks ran.',
          user: { login: 'github-actions[bot]' },
        },
      ],
      '/aiah run lint',
      true,
    )
    expect(missingProof.replyMatched).toBe(true)
    expect(missingProof.proofBadgePresent).toBe(false)
    expect(missingProof.errors).toHaveLength(1)

    // Failed, invalid, and stuck progress replies must fail assertion even when proof badge is not required.
    const failedReply = assertBotReplyComments(
      [
        {
          body: `<!-- aiah-bot-reply:run=12:sha=${'a'.repeat(40)}:mode=failed -->\n\n**The \`/aiah\` run did not complete:** timeout`,
          user: { login: 'github-actions[bot]' },
        },
      ],
      '/aiah run check:codify',
      false,
    )
    expect(failedReply.replyMatched).toBe(false)
    expect(failedReply.errors[0]).toContain('failed')

    const invalidReply = assertBotReplyComments(
      [
        {
          body: `<!-- aiah-bot-reply:run=12:sha=${'a'.repeat(40)}:mode=invalid -->\n\n**Could not run that \`/aiah\` command:** unknown`,
          user: { login: 'github-actions[bot]' },
        },
      ],
      '/aiah bogus',
      false,
    )
    expect(invalidReply.replyMatched).toBe(false)
    expect(invalidReply.errors[0]).toContain('invalid')

    const progressOnlyReply = assertBotReplyComments(
      [
        {
          body: `<!-- aiah-bot-reply:run=12:sha=${'a'.repeat(40)} -->\nWorking on \`/aiah run check:codify\` at \`aaaaaaaaaaaa\`...`,
          user: { login: 'github-actions[bot]' },
        },
      ],
      '/aiah run check:codify',
      false,
    )
    expect(progressOnlyReply.replyMatched).toBe(false)
    expect(progressOnlyReply.errors[0]).toContain('progress')

    // Error during run watch still closes PR and deletes branch in finally.
    const failCalls: string[] = []
    let failCommentPosted = false
    const failed = await runBotE2e(
      { repo: 'aiahpkg/aiah' },
      {
        now: () => 1_700_000_000_000,
        sleep: async () => {},
        runCmd: (_cmd, args) => {
          failCalls.push(args.join(' '))
          if (args[0] === 'pr' && args[1] === 'create') {
            return 'https://github.com/aiahpkg/aiah/pull/1001'
          }
          if (args[0] === 'pr' && args[1] === 'comment') {
            failCommentPosted = true
            return ''
          }
          if (args[0] === 'run' && args[1] === 'list') {
            return JSON.stringify(
              failCommentPosted
                ? [{ databaseId: 5555, createdAt: '2023-11-14T22:13:20.000Z' }]
                : [],
            )
          }
          if (args[0] === 'run' && args[1] === 'watch') {
            throw new Error('workflow failed')
          }
          return 'a'.repeat(40)
        },
      },
    )
    expect(failed.ok).toBe(false)
    expect(failed.cleanedUp).toBe(true)
    expect(failCalls.some(c => c.startsWith('pr close 1001'))).toBe(true)
    expect(failCalls.some(c => c.includes('--method DELETE'))).toBe(true)
  })
})

describe('scripts/boot/metal/check/elf-audit.mts & scripts/boot/metal/ci.mts', () => {
  it('audits ELF64 .bss sizes, cross-family symbols, and hot-loop YMM/ZMM spills', () => {
    expect(extractElfBssBytes(buildSyntheticElf64(12 * 1024 * 1024))).toBe(
      12 * 1024 * 1024,
    )
    expect(extractElfBssBytes(buildSyntheticElf64(MAX_BSS_BYTES + 1))).toBe(
      MAX_BSS_BYTES + 1,
    )

    const syms = parseNmSymbols(
      '0000000000001000 T qwen35_forward\n0000000000002000 T gemma4_ple_embed\n',
    )
    expect(findCrossFamilySymbols('qwen35', syms)).toEqual(['gemma4_ple_embed'])
    expect(findCrossFamilySymbols('gemma4', syms)).toEqual(['qwen35_forward'])

    const cleanDump = [
      '0000000000001000 <dot_q6k_avx512>:',
      '  1000: vpdpbusd %zmm1, %zmm2, %zmm0',
      '  1004: ret',
    ].join('\n')
    expect(detectHotLoopSimdSpills(cleanDump)).toEqual([])

    const spilledDump = [
      '0000000000001000 <dot_q6k_avx2>:',
      '  1000: vmovups %ymm0, 0x40(%rsp)',
      '  1004: ret',
    ].join('\n')
    const spills = detectHotLoopSimdSpills(spilledDump)
    expect(spills).toHaveLength(1)
    expect(spills[0]?.fnName).toBe('dot_q6k_avx2')
  })

  it('enforces same-ISA >3% regression ceiling in metal:ab and pin coupling in metal:publish', () => {
    const baseMetrics = parseMetalRunMetrics(
      '100',
      'ISA: AVX512_VNNI\n{"prefillTokS": 200, "decodeTokS": 50, "ttftMs": 100}',
    )
    const goodHead = parseMetalRunMetrics(
      '101',
      'ISA: AVX512_VNNI\n{"prefillTokS": 204, "decodeTokS": 49, "ttftMs": 102}',
    )
    expect(compareSameIsaMetrics(baseMetrics, goodHead, 3).ok).toBe(true)

    // >3% decode regression fails!
    const regressedHead = parseMetalRunMetrics(
      '102',
      'ISA: AVX512_VNNI\n{"prefillTokS": 200, "decodeTokS": 47, "ttftMs": 100}',
    )
    const regResult = compareSameIsaMetrics(baseMetrics, regressedHead, 3)
    expect(regResult.ok).toBe(false)
    expect(regResult.errors[0]).toContain('decodeTokS regressed')

    // Cross-ISA comparison is refused!
    const avx2Head = parseMetalRunMetrics(
      '103',
      'ISA: AVX2\n{"prefillTokS": 250, "decodeTokS": 60, "ttftMs": 80}',
    )
    const crossResult = compareSameIsaMetrics(baseMetrics, avx2Head, 3)
    expect(crossResult.ok).toBe(false)
    expect(crossResult.errors[0]).toContain('cross-ISA')

    // Cross-cloud comparison (Azure vs AWS) is also refused even on identical ISA!
    const azureBase = parseMetalRunMetrics(
      '104',
      'Cloud: Azure\nISA: AVX512_VNNI\n{"decodeTokS": 48}',
    )
    const awsHead = parseMetalRunMetrics(
      '105',
      'Cloud: AWS\nISA: AVX512_VNNI\n{"decodeTokS": 30}',
    )
    const crossCloud = compareSameIsaMetrics(azureBase, awsHead, 3)
    expect(crossCloud.ok).toBe(false)
    expect(crossCloud.errors.some(e => e.includes('cross-cloud'))).toBe(true)

    // Cross-quant comparison (q6_k vs q4_k_m) is refused even on identical ISA and cloud!
    const q6kBase = parseMetalRunMetrics(
      '106',
      'Cloud: AWS\nAIAH_METAL_QUANT_PROFILE: q6_k\nISA: AVX512_VNNI\n{"decodeTokS": 31}',
    )
    const q4kmHead = parseMetalRunMetrics(
      '107',
      'Cloud: AWS\nAIAH_METAL_QUANT_PROFILE: q4_k_m\nISA: AVX512_VNNI\n{"decodeTokS": 22}',
    )
    expect(q6kBase.quantProfile).toBe('q6_k')
    expect(q4kmHead.quantProfile).toBe('q4_k_m')
    const crossQuant = compareSameIsaMetrics(q6kBase, q4kmHead, 3)
    expect(crossQuant.ok).toBe(false)
    expect(crossQuant.errors.some(e => e.includes('cross-quant'))).toBe(true)

    // Default base selection skips q4_k_m quant-sweep runs (both by title and log) and
    // dispatch polling ignores pre-existing run IDs until the newly dispatched run appears.
    const headShaForQuant = 'c'.repeat(40)
    let dispatchedFresh = false
    const quantAb = runMetalAb(
      { dispatch: true },
      {
        runCmd: (cmd, args) => {
          const joined = `${cmd} ${args.join(' ')}`
          if (joined.startsWith('git rev-parse HEAD')) {
            return headShaForQuant
          }
          if (joined.startsWith('git rev-parse --abbrev-ref')) {
            return 'main'
          }
          if (joined.startsWith('gh workflow run')) {
            dispatchedFresh = true
            return ''
          }
          if (joined.startsWith('gh run list') && args.includes('--branch')) {
            return JSON.stringify([
              {
                databaseId: 902,
                conclusion: 'success',
                displayTitle: 'Boot Gemma on metal (review / q4_k_m)',
              },
              {
                databaseId: 901,
                conclusion: 'success',
                displayTitle: 'Boot Gemma on metal',
              },
              {
                databaseId: 900,
                conclusion: 'success',
                displayTitle: 'Boot Gemma on metal',
              },
            ])
          }
          if (
            joined.startsWith('gh run list') &&
            args.includes(headShaForQuant)
          ) {
            if (args.includes('--status')) {
              return JSON.stringify([
                {
                  databaseId: 902,
                  conclusion: 'success',
                  displayTitle: 'Boot Gemma on metal (review / q4_k_m)',
                },
              ])
            }
            return JSON.stringify(
              dispatchedFresh
                ? [{ databaseId: 903 }, { databaseId: 902 }]
                : [{ databaseId: 902 }],
            )
          }
          if (joined.includes('run view 901 --json jobs')) {
            return JSON.stringify({
              jobs: [{ name: 'review', conclusion: 'success' }],
            })
          }
          if (joined.includes('run view 900 --json jobs')) {
            return JSON.stringify({
              jobs: [{ name: 'review', conclusion: 'success' }],
            })
          }
          if (joined.includes('run view 901 --log')) {
            return 'Cloud: AWS\nAIAH_METAL_QUANT_PROFILE: q5_k_m\nISA: AVX512_VNNI\n{"decodeTokS": 19}'
          }
          if (joined.includes('run view 900 --log')) {
            return 'Cloud: AWS\nAIAH_METAL_QUANT_PROFILE: q6_k\nISA: AVX512_VNNI\n{"decodeTokS": 31}'
          }
          if (joined.includes('run view 903 --log')) {
            return 'Cloud: AWS\nAIAH_METAL_QUANT_PROFILE: q6_k\nISA: AVX512_VNNI\n{"decodeTokS": 31.2}'
          }
          return ''
        },
      },
    )
    expect(quantAb.ok).toBe(true)
    expect(quantAb.base.runId).toBe('900')
    expect(quantAb.head.runId).toBe('903')

    // Self-comparison is explicitly refused even when metrics are identical.
    const selfComp = compareSameIsaMetrics(q6kBase, q6kBase, 3)
    expect(selfComp.ok).toBe(false)
    expect(selfComp.errors.some(e => e.includes('self-comparison'))).toBe(true)

    // Commit titles containing "review" (like "enable automatic /aiah PR reviews") must NOT
    // bypass job/quant checks, and zero-flag metal:ab without --dispatch steps base back to
    // the previous q6_k review run instead of self-comparing HEAD's run.
    const headMainSha = 'd'.repeat(40)
    const noDispatchAb = runMetalAb(
      { dispatch: false },
      {
        runCmd: (cmd, args) => {
          const joined = `${cmd} ${args.join(' ')}`
          if (joined.startsWith('git rev-parse HEAD')) {
            return headMainSha
          }
          if (joined.startsWith('gh run list') && args.includes('--branch')) {
            return JSON.stringify([
              {
                databaseId: 920,
                conclusion: 'success',
                displayTitle: 'feat(bot): enable automatic /aiah PR reviews',
              },
              {
                databaseId: 919,
                conclusion: 'success',
                displayTitle: 'Boot Gemma on metal (review / q6_k)',
              },
              {
                databaseId: 918,
                conclusion: 'success',
                displayTitle: 'Boot Gemma on metal (review / q6_k)',
              },
            ])
          }
          if (joined.startsWith('gh run list') && args.includes(headMainSha)) {
            return JSON.stringify([
              {
                databaseId: 919,
                conclusion: 'success',
                displayTitle: 'Boot Gemma on metal (review / q6_k)',
              },
            ])
          }
          if (joined.includes('run view 920 --json jobs')) {
            return JSON.stringify({
              jobs: [{ name: 'publish-metal', conclusion: 'success' }],
            })
          }
          if (joined.includes('run view 918 --log')) {
            return 'Cloud: AWS\nAIAH_METAL_QUANT_PROFILE: q6_k\nISA: AVX512_VNNI\n{"decodeTokS": 30.0}'
          }
          if (joined.includes('run view 919 --log')) {
            return 'Cloud: AWS\nAIAH_METAL_QUANT_PROFILE: q6_k\nISA: AVX512_VNNI\n{"decodeTokS": 30.5}'
          }
          return ''
        },
      },
    )
    expect(noDispatchAb.ok).toBe(true)
    expect(noDispatchAb.base.runId).toBe('918')
    expect(noDispatchAb.head.runId).toBe('919')

    const pinLine = `ghcr.io/aiahpkg/aiah-llama@sha256:${'1'.repeat(64)} ${'2'.repeat(64)} ${'3'.repeat(64)} ${'4'.repeat(64)} ${'5'.repeat(64)} ${'6'.repeat(64)}`
    expect(extractGuestPinFromLogs(`log\n${pinLine}\ndone`)).toBe(pinLine)

    expect(runMetalPublish({ dryRun: true }).ok).toBe(true)
    expect(runMetalAb({ base: '1', head: '2', dryRun: true }).ok).toBe(true)
  })
})

describe('scripts/check/webgpu-smoke.mts & scripts/ci/* helpers', () => {
  it('generates and statically validates all 21 WGSL variants and harness HTML', () => {
    const variants = collectAllWgslVariants()
    expect(variants).toHaveLength(21)
    const staticReport = validateWgslVariantsStatically(variants)
    expect(staticReport.ok).toBe(true)
    expect(staticReport.compiledCount).toBe(21)
    expect(WEBGPU_UNAVAILABLE_EXIT_CODE).toBe(69)
    expect(findChromeExecutable('/nonexistent/chrome-bin', {})).toBeUndefined()
    const html = buildWebGpuHarnessHtml(variants)
    expect(html).toContain('navigator.gpu.requestAdapter')
    expect(html).toContain('residual_add_f64_parity')
  })

  it('validates snapshot files, CI helpers, roofline log parser, and workflow step resolver', () => {
    expect(findUnexpectedSnapshotFiles()).toEqual([])
    expect(resolveDistTag('0.2.2')).toBe('latest')
    expect(resolveDistTag('0.3.0-rc.1')).toBe('next')

    expect(
      resolveReleaseTarget({
        EVENT_NAME: 'push',
        REF_NAME: 'v0.2.2',
        GITHUB_SHA: 'a'.repeat(40),
      }),
    ).toEqual({ tag: 'v0.2.2', sha: 'a'.repeat(40), cutRelease: true })

    // normalizeCacheSymlinks removes escaping symlinks and rewrites internal absolute symlinks.
    const cacheRoot = makeTempDir()
    const insideTarget = path.join(cacheRoot, 'real.txt')
    writeFileSync(insideTarget, 'ok', 'utf8')
    const absLink = path.join(cacheRoot, 'abs-link')
    const escapeLink = path.join(cacheRoot, 'escape-link')
    symlinkSync(insideTarget, absLink)
    symlinkSync('/etc/hosts', escapeLink)
    const norm = normalizeCacheSymlinks(cacheRoot)
    expect(norm).toEqual({ removed: 1, rewritten: 1 })
    expect(readlinkSync(absLink)).toBe('real.txt')

    // Prebake workflow cache validation helpers.
    const prebakeDir = makeTempDir()
    writeFixture(prebakeDir, 'verified-prebake', 'key-123\n')
    expect(
      verifyCachedValidation(
        {
          CACHE_HIT: 'true',
          VERIFIED_KEY: 'key-123',
          CACHE_KEY: 'aiah-verified-v2-key-123',
        },
        prebakeDir,
      ),
    ).toEqual({ usable: true, key: 'aiah-verified-v2-key-123' })
    expect(
      verifyRestoredRuntime(
        { CACHE_HIT: 'false', CACHE_KEY: 'aiah-runtime-v2-abc' },
        prebakeDir,
      ),
    ).toEqual({ usable: false, key: 'aiah-runtime-v2-abc' })

    // Roofline parser + metal workflow step resolver.
    const parsedLog = parseMetalGenerationLog(
      'metal-generation {"isa":"AVX512_VNNI","input_tokens":128,"output_tokens":32,"total_ms":500,"decode_tok_s":64}\n',
    )
    expect(parsedLog.isa).toBe('AVX512_VNNI')
    expect(parsedLog.calls).toHaveLength(1)
    expect(resolveMetalWorkflowStepScript('prepare-metal')).toContain(
      'prepare-metal.sh',
    )
    expect(() => resolveMetalWorkflowStepScript('bogus-step')).toThrow()
  })

  it('guards against workflow sparse-checkout drift, registry failures, comment false positives, and real metal-generation logs', async () => {
    // 1. publish-npm.yml sparse-checkout includes .node-version for setup-node.
    const publishNpmYml = readFileSync(
      path.join(REPO_ROOT, '.github/workflows/publish-npm.yml'),
      'utf8',
    )
    expect(publishNpmYml).toContain('sparse-checkout:')
    expect(publishNpmYml).toContain('.node-version')

    // 2. release-status reports registry failure as offline (ok: false), never ready-to-publish.
    const relDir = makeTempDir()
    writeFixture(
      relDir,
      'package.json',
      JSON.stringify({ name: '@aiah/core', version: '0.2.2', private: false }),
    )
    const regFail = await collectReleaseStatus(
      { root: relDir },
      {
        fetchRegistryVersion: async () => {
          throw new Error('ECONNRESET')
        },
        runGit: () => '',
      },
    )
    expect(regFail.verdict).toBe('offline')
    expect(regFail.ok).toBe(false)
    expect(regFail.summary).toContain('ECONNRESET')

    // 3. extractIsaFunctionDefs ignores C line and block comments.
    const isaDefs = extractIsaFunctionDefs(
      [
        '// 4-accumulator reduction order of strip_avx2 (0-ULP exact).',
        '/* fake_avx512(int x) { return x; } */',
        'static void real_dot_avx2(int n) { (void)n; }',
        'static void real_dot_avx512(int n) { (void)n; }',
      ].join('\n'),
    )
    expect([...isaDefs.avx2]).toEqual(['real_dot'])
    expect([...isaDefs.avx512]).toEqual(['real_dot'])

    // 4. parseMetalRunMetrics parses real GHA timestamped metal-generation snake_case JSON lines.
    const realBaseLog = [
      '2026-12-17T01:00:00.000Z metal-generation {"isa":"avx512-vnni","input_tokens":544,"output_tokens":32,"first_token_ms":200,"total_ms":1500,"decode_tok_s":25.0}',
      '2026-12-17T01:00:02.000Z metal-generation {"isa":"avx512-vnni","input_tokens":128,"output_tokens":32,"first_token_ms":100,"total_ms":1000,"decode_tok_s":35.0}',
    ].join('\n')
    const realHeadLog = [
      '2026-12-17T02:00:00.000Z metal-generation {"isa":"avx512-vnni","input_tokens":544,"output_tokens":32,"first_token_ms":200,"total_ms":1700,"decode_tok_s":20.0}',
      '2026-12-17T02:00:02.000Z metal-generation {"isa":"avx512-vnni","input_tokens":128,"output_tokens":32,"first_token_ms":100,"total_ms":1100,"decode_tok_s":28.0}',
    ].join('\n')
    const baseM = parseMetalRunMetrics('100', realBaseLog)
    const headM = parseMetalRunMetrics('101', realHeadLog)
    expect(baseM.isa).toBe('avx512-vnni')
    expect(baseM.decodeTokS).toBe(30)
    expect(baseM.ttftMs).toBe(150)
    expect(baseM.totalMs).toBe(2500)
    const abComp = compareSameIsaMetrics(baseM, headM, 3)
    expect(abComp.ok).toBe(false)
    expect(abComp.errors.some(e => e.includes('decodeTokS'))).toBe(true)
    expect(abComp.errors.some(e => e.includes('totalMs'))).toBe(true)

    // 5. detectHotLoopSimdSpills skips AMX tile buffers and prologue spills outside loops,
    //    but catches spills inside backward-branch loops.
    const objdumpSample = [
      '0000000000100000 <dot_q8_0_tile_batch_amx_int8>:',
      '  100010: c5 fc 29 44 24 40   vmovaps %zmm0, 0x40(%rsp)',
      '0000000000101000 <dot_q6_k_4rows_avx2>:',
      '  101004: c5 fc 29 44 24 20   vmovaps %ymm0, 0x20(%rsp)',
      '  101010: c5 fc 28 07         vmovaps (%rdi), %ymm0',
      '  101014: c5 fc 29 44 24 40   vmovaps %ymm0, 0x40(%rsp)',
      '  10101a: 75 f4               jne 101010',
    ].join('\n')
    const spills = detectHotLoopSimdSpills(objdumpSample)
    expect(spills).toHaveLength(1)
    expect(spills[0]?.fnName).toBe('dot_q6_k_4rows_avx2')
    expect(spills[0]?.line).toContain('101014:')
    expect(filterUnexpectedHotLoopSpills(spills)).toHaveLength(1)

    // 6. codify:new allows "api" (distinct from "api-sync"), uses single quotes, and bumps count.
    const scaffoldDir = makeTempDir()
    writeFixture(
      scaffoldDir,
      'scripts/check/codify.mts',
      readFileSync(path.join(REPO_ROOT, 'scripts/check/codify.mts'), 'utf8'),
    )
    writeFixture(
      scaffoldDir,
      'scripts/check/codify/types.mts',
      readFileSync(
        path.join(REPO_ROOT, 'scripts/check/codify/types.mts'),
        'utf8',
      ),
    )
    writeFixture(
      scaffoldDir,
      'test/unit/scripts/codify.test.mts',
      readFileSync(
        path.join(REPO_ROOT, 'test/unit/scripts/codify.test.mts'),
        'utf8',
      ),
    )
    const scaffolded = scaffoldCodifyCheck({ id: 'api', root: scaffoldDir })
    expect(scaffolded.ok).toBe(true)
    const patchedModule = readFileSync(
      path.join(scaffoldDir, 'scripts/check/codify/api.mts'),
      'utf8',
    )
    const patchedTest = readFileSync(
      path.join(scaffoldDir, 'test/unit/scripts/codify.test.mts'),
      'utf8',
    )
    expect(patchedModule).toContain("? 'Verify api repository invariant.'")
    expect(patchedTest).toContain('expect(ALL_CODIFY_IDS).toHaveLength(18)')

    // 7. bot:e2e recognizes compact 0-ULP proof badges.
    const badgeCheck = assertBotReplyComments(
      [
        {
          body: 'Done.\n`0-ULP verified · sha256:abcdef012345 · avx512`',
          user: { login: 'aiah-bot[bot]' },
        },
      ],
      '/aiah run check:codify',
      true,
    )
    expect(badgeCheck.replyMatched).toBe(true)
    expect(badgeCheck.proofBadgePresent).toBe(true)
    expect(badgeCheck.errors).toEqual([])
  })

  it('verifies npm:approve, npm:staged, check:npm-smoke quarantine exit 69, metal:ab zero-flag defaults, and CI --dry-run --json', async () => {
    // 1. npm:approve handles empty journal, dry-run, and interactive approval.
    const emptyApprove = runNpmApprove(
      { root: '/tmp/no-journal' },
      { fileExists: () => false },
    )
    expect(emptyApprove.verdict).toBe('nothing-to-approve')

    const journalText = JSON.stringify({
      targetVersion: '0.2.4',
      staged: [
        {
          pkg: '@aiah/core',
          version: '0.2.4',
          stageId: '11111111-1111-1111-1111-111111111111',
        },
      ],
    })
    const interactiveCalls: string[] = []
    const dryApprove = runNpmApprove(
      { root: '/tmp/repo', dryRun: true },
      {
        fileExists: () => true,
        readText: () => journalText,
        runInteractive: (cmd, args) => {
          interactiveCalls.push(`${cmd} ${args.join(' ')}`)
          return 0
        },
      },
    )
    expect(dryApprove.verdict).toBe('dry-run')
    expect(interactiveCalls).toHaveLength(0)

    const liveApprove = runNpmApprove(
      { root: '/tmp/repo', dryRun: false },
      {
        fileExists: () => true,
        readText: () => journalText,
        runInteractive: (cmd, args) => {
          interactiveCalls.push(`${cmd} ${args.join(' ')}`)
          return 0
        },
      },
    )
    expect(liveApprove.verdict).toBe('approved')
    expect(interactiveCalls).toEqual([
      'pnpm stage approve 11111111-1111-1111-1111-111111111111',
    ])

    // 2. npm:staged merges local journal + live pnpm stage list and handles 401 cleanly.
    expect(
      parsePnpmStageList(
        '@aiah/core@0.2.4 11111111-1111-1111-1111-111111111111\n',
      ),
    ).toHaveLength(1)
    const unauthStaged = collectNpmStaged(
      { root: '/tmp/repo' },
      {
        fileExists: () => true,
        readText: () => journalText,
        run: () => {
          throw Object.assign(new Error('Command failed'), {
            stderr: 'ERR_PNPM_STAGE_REGISTRY_ERROR 401 Unauthorized',
          })
        },
      },
    )
    expect(unauthStaged.ok).toBe(true)
    expect(unauthStaged.registryStatus).toBe('unauthenticated')
    expect(unauthStaged.staged).toHaveLength(1)

    // 3. check:npm-smoke defaults to registry, supports --dry-run, detects 403 quarantine (exit 69),
    //    and rejects removed --source / --keep-temp flags.
    const drySmoke = await runNpmSmoke({ dryRun: true })
    expect(drySmoke.ok).toBe(true)
    expect(drySmoke.verdict).toBe('dry-run')
    expect(drySmoke.source).toBe('registry')

    expect(NPM_SMOKE_QUARANTINED_EXIT_CODE).toBe(69)
    expect(
      isRegistryQuarantineError(
        Object.assign(new Error('npm install failed'), {
          stderr: 'npm error code E403\n403 Forbidden',
        }),
        { VOWEN_PURL_GUARD_URL: 'http://127.0.0.1:9999' },
      ),
    ).toBe(true)

    const quarantined = await runNpmSmoke(
      { version: '0.2.4' },
      {
        env: { VOWEN_PURL_GUARD_URL: 'http://127.0.0.1:9999' },
        runCmd: () => {
          throw Object.assign(new Error('npm install failed'), {
            stderr: 'npm error 403 Forbidden - quarantined by purl-guard',
          })
        },
      },
    )
    expect(quarantined.verdict).toBe('quarantined')
    expect(quarantined.quarantined).toBe(true)

    const smokeScript = path.join(REPO_ROOT, 'scripts/check/npm-smoke.mts')
    expect(
      spawnSync(process.execPath, [smokeScript, '--source', 'tarball'], {
        cwd: REPO_ROOT,
        encoding: 'utf8',
      }).status,
    ).not.toBe(0)
    expect(
      spawnSync(process.execPath, [smokeScript, '--keep-temp'], {
        cwd: REPO_ROOT,
        encoding: 'utf8',
      }).status,
    ).not.toBe(0)

    // 4. metal:ab works with zero flags and rejects law-bypass --max-regression;
    //    metal:publish rejects --ref and --no-watch.
    const zeroFlagAb = runMetalAb({ dryRun: true })
    expect(zeroFlagAb.ok).toBe(true)
    expect(zeroFlagAb.base.runId).toBe('origin/main')
    expect(zeroFlagAb.head.runId).toBe('HEAD')
    expect(zeroFlagAb.maxRegressionPct).toBe(3)

    // Live zero-flag metal:ab falls back to guest.pin commit for base and dispatches head by branch name (never a 40-char SHA).
    const pinSha = 'a'.repeat(40)
    const headSha = 'b'.repeat(40)
    const abCmds: string[] = []
    let dispatchedHead = false
    const mockAbResponses: Record<string, string> = {
      'git log': pinSha,
      'git rev-parse HEAD': headSha,
      'git rev-parse --abbrev-ref': 'feat/fast-kernel',
      'gh run view': 'ISA: AVX512_VNNI\n{"decodeTokS": 50, "ttftMs": 100}',
    }
    const mockRunList = (args: readonly string[]): string => {
      if (args.includes(pinSha)) {
        return JSON.stringify([
          {
            databaseId: 700,
            conclusion: 'success',
            displayTitle: 'metal review',
          },
        ])
      }
      if (args.includes(headSha) && dispatchedHead) {
        return JSON.stringify([{ databaseId: 701 }])
      }
      return '[]'
    }
    const liveAb = runMetalAb(
      { dispatch: true },
      {
        runCmd: (cmd, args) => {
          const joined = `${cmd} ${args.join(' ')}`
          abCmds.push(joined)
          if (joined.startsWith('gh workflow run')) {
            dispatchedHead = true
            return ''
          }
          if (joined.startsWith('gh run list')) {
            return mockRunList(args)
          }
          const key = Object.keys(mockAbResponses).find(k =>
            joined.startsWith(k),
          )
          return key ? mockAbResponses[key]! : ''
        },
      },
    )
    expect(liveAb.ok).toBe(true)
    expect(liveAb.base.runId).toBe('700')
    expect(liveAb.head.runId).toBe('701')
    const dispatchCall = abCmds.find(c => c.startsWith('gh workflow run'))
    expect(dispatchCall).toContain('--ref feat/fast-kernel')
    expect(dispatchCall).not.toContain(headSha)

    const metalScript = path.join(REPO_ROOT, 'scripts/boot/metal/ci.mts')
    expect(
      spawnSync(
        process.execPath,
        [metalScript, 'ab', '--max-regression', '99'],
        { cwd: REPO_ROOT, encoding: 'utf8' },
      ).status,
    ).not.toBe(0)
    expect(
      spawnSync(process.execPath, [metalScript, 'publish', '--no-watch'], {
        cwd: REPO_ROOT,
        encoding: 'utf8',
      }).status,
    ).not.toBe(0)

    // 5. bot:e2e rejects removed --repo, --base, --timeout CLI flags.
    const botE2eScript = path.join(REPO_ROOT, 'scripts/bot/e2e.mts')
    for (const flag of ['--repo', '--base', '--timeout']) {
      expect(
        spawnSync(process.execPath, [botE2eScript, flag, 'x'], {
          cwd: REPO_ROOT,
          encoding: 'utf8',
        }).status,
      ).not.toBe(0)
    }

    // 6. CI scripts support --dry-run --json cleanly.
    const ciPub = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/ci/publish-npm.mts'),
        'publish',
        '--dry-run',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(ciPub.status, ciPub.stderr).toBe(0)
    expect(JSON.parse(ciPub.stdout).dryRun).toBe(true)

    const ciRel = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/ci/release-github.mts'),
        'create-release',
        '--dry-run',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(ciRel.status, ciRel.stderr).toBe(0)
    expect(JSON.parse(ciRel.stdout).dryRun).toBe(true)
  })

  it('runBotE2e falls back to createdAt >= startedAtIso when initial run snapshot throws', async () => {
    let runListCalls = 0
    const watchedRunIds: string[] = []
    const ghHandlers: Record<string, (args: readonly string[]) => string> = {
      pr: () => 'https://github.com/aiahpkg/aiah/pull/999\n',
      run: args => {
        if (args[1] === 'list') {
          runListCalls += 1
          if (runListCalls === 1) {
            throw new Error('transient gh run list failure')
          }
          return JSON.stringify([
            {
              databaseId: 100,
              createdAt: '2026-12-18T00:00:01.000Z',
              event: 'issue_comment',
            },
            {
              databaseId: 200,
              createdAt: '2026-12-18T00:00:09.000Z',
              event: 'issue_comment',
            },
          ])
        }
        if (args[1] === 'watch') {
          watchedRunIds.push(args[2] ?? '')
        }
        return ''
      },
      api: () =>
        JSON.stringify([
          {
            id: 1,
            body: '<!-- aiah-bot-reply:mode=comment -->\n<!-- aiah-proof:abc123 -->\nverified · sha256:0123456789ab',
            user: { login: 'aiah-bot[bot]' },
          },
        ]),
    }
    const result = await runBotE2e(
      {
        repo: 'aiahpkg/aiah',
        dryRun: false,
      },
      {
        sleep: async () => {},
        now: () => Date.parse('2026-12-18T00:00:10.000Z'),
        runCmd: (cmd, args) => {
          if (cmd === 'git' && args[0] === 'rev-parse') {
            return 'main'
          }
          return cmd === 'gh' ? (ghHandlers[args[0] ?? '']?.(args) ?? '') : ''
        },
      },
    )
    expect(result.errors).toEqual([])
    expect(result.ok).toBe(true)
    expect(result.runId).toBe(200)
    expect(watchedRunIds).toEqual(['200'])
  })
})
