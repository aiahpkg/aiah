import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, it, vi } from 'vitest'

import {
  pinReviewRefs,
  prepareNativeReviewImage,
  resolveReviewRefs,
  runNativeShadowReview,
  runReviewWorkflow,
} from '../../../../scripts/pullfrog/review-workflow.mts'
import { readChanges } from '../../../../scripts/pullfrog/review.mts'

const { execute, probe, spawn } = vi.hoisted(() => ({
  execute: vi.fn(),
  probe: vi.fn(),
  spawn: vi.fn(),
}))

vi.mock('node:child_process', () => ({
  execFileSync: execute,
  spawnSync: spawn,
}))
vi.mock('../../../../scripts/pullfrog/check/regression.mts', () => ({
  checkRegression: probe,
}))

it('fetches the exact base and head returned by GitHub for a PR', () => {
  const base = 'a'.repeat(40)
  const head = 'b'.repeat(40)
  const env = { GH_TOKEN: 'test-token' }
  execute.mockReturnValueOnce(
    JSON.stringify({ base: { sha: base }, head: { sha: head } }),
  )
  expect(resolveReviewRefs('42', env, '/fixture')).toEqual({ base, head })
  expect(execute).toHaveBeenCalledWith(
    'gh',
    ['api', 'repos/{owner}/{repo}/pulls/42'],
    { cwd: '/fixture', encoding: 'utf8', env },
  )
  expect(execute).toHaveBeenLastCalledWith(
    'git',
    expect.arrayContaining(['fetch', 'origin', base, head]),
    { cwd: '/fixture', env },
  )
})

it('rejects malformed API refs before passing them to Git', () => {
  execute.mockReturnValueOnce(
    JSON.stringify({
      base: { sha: '--option' },
      head: { sha: 'b'.repeat(40) },
    }),
  )
  expect(() => resolveReviewRefs('42', {}, '/fixture')).toThrow(
    'invalid commit IDs',
  )
  expect(execute).toHaveBeenCalledOnce()
})

it('pins one PR snapshot before running both review phases', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-review-refs-'))
  const base = 'a'.repeat(40)
  const head = 'b'.repeat(40)
  const output = join(cwd, 'output')
  const log = vi.spyOn(process.stdout, 'write').mockReturnValue(true)
  try {
    execute.mockReturnValueOnce(
      JSON.stringify({ base: { sha: base }, head: { sha: head } }),
    )
    pinReviewRefs(
      { GITHUB_OUTPUT: output, REVIEW_TARGET: '42', GH_TOKEN: 'fixture' },
      cwd,
    )
    expect(readFileSync(output, 'utf8')).toBe(`base=${base}\nhead=${head}\n`)
    const env = {
      GITHUB_STEP_SUMMARY: join(cwd, 'summary'),
      REVIEW_BASE_SHA: base,
      REVIEW_HEAD_SHA: head,
    }
    spawn.mockReturnValue({ status: 0, stdout: 'fixture' })
    runReviewWorkflow(env, cwd)
    runReviewWorkflow(
      {
        ...env,
        AIAH_CONTEXT: '8192',
        AIAH_REVIEW_BASE_URL: 'http://127.0.0.1:8402/v1',
        REVIEW_DIAGNOSTICS: 'true',
        REVIEW_DIAGNOSTICS_ONLY: 'true',
      },
      cwd,
    )

    expect(execute.mock.calls.map(([program]) => program)).toEqual([
      'gh',
      'git',
    ])
    const command = [
      'scripts/pullfrog/review.mts',
      '--base',
      base,
      '--head',
      head,
    ]
    expect(spawn.mock.calls.map(([, args]) => args)).toEqual([
      [...command, '--verify-only'],
      [...command, '--diagnostics-only'],
    ])
  } finally {
    log.mockRestore()
    rmSync(cwd, { force: true, recursive: true })
  }
})

it('surfaces malformed Git output and rethrows errors other than the patch size limit', async () => {
  const base = 'a'.repeat(40)
  const head = 'b'.repeat(40)
  const range = { base, head, verifyOnly: true }
  execute.mockReturnValueOnce(base).mockReturnValueOnce('unexpected')
  await expect(readChanges('/fixture', range)).rejects.toThrow(
    'Unexpected Git numstat',
  )
  execute
    .mockReturnValueOnce(base)
    .mockReturnValueOnce('1\t1\tsample.mts\0')
    .mockImplementationOnce(() => {
      throw new Error('Git read failed')
    })
  await expect(readChanges('/fixture', range)).rejects.toThrow(
    'Git read failed',
  )
})

it('pulls only a digest-pinned registry image and uses its local ID', () => {
  const id = 'sha256:' + '1'.repeat(64)
  expect(prepareNativeReviewImage(id, '/fixture')).toBe(id)
  expect(() => prepareNativeReviewImage('rust:latest', '/fixture')).toThrow(
    'pinned by digest',
  )
  expect(execute).not.toHaveBeenCalled()
  const reference = 'ghcr.io/maintainer/probe@sha256:' + '2'.repeat(64)
  execute.mockReturnValueOnce(Buffer.alloc(0)).mockReturnValueOnce(id + '\n')
  expect(prepareNativeReviewImage(reference, '/fixture')).toBe(id)
  expect(execute.mock.calls.map(([, args]) => args)).toEqual([
    ['pull', '--quiet', reference],
    ['image', 'inspect', '--format', '{{.Id}}', reference],
  ])
})

it('runs the maintainer probe on the review merge base and head and reports advisory evidence', () => {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-native-shadow-'))
  const base = 'a'.repeat(40)
  const ancestor = 'b'.repeat(40)
  const head = 'c'.repeat(40)
  const image = 'sha256:' + '1'.repeat(64)
  const summary = join(cwd, 'summary')
  const stderr = vi.spyOn(console, 'error').mockImplementation(() => {})
  const env = {
    GITHUB_STEP_SUMMARY: summary,
    REVIEW_BASE_SHA: base,
    REVIEW_HEAD_SHA: head,
    REVIEW_NATIVE_IMAGE: image,
    REVIEW_NATIVE_PROBE: 'probe.sh',
  }
  try {
    writeFileSync(join(cwd, 'probe.sh'), 'exit 0')
    execute.mockReturnValueOnce(ancestor + '\n')
    probe.mockReturnValueOnce({
      advisory: true,
      transition: 'regression',
      image,
      probeSha256: '2'.repeat(64),
      before: { sha: ancestor, outcome: 'pass', elapsedMs: 2500 },
      after: {
        sha: head,
        outcome: 'regression',
        elapsedMs: 13_400,
        stdout: '<raw probe output>',
      },
    })
    expect(runNativeShadowReview(env, cwd)?.advisory).toBe(true)
    expect(execute).toHaveBeenCalledWith(
      'git',
      ['merge-base', base, head],
      expect.objectContaining({ cwd }),
    )
    expect(probe).toHaveBeenCalledWith({
      base: ancestor,
      cwd,
      head,
      image,
      probe: Buffer.from('exit 0'),
    })
    const evidence = readFileSync(summary, 'utf8')
    expect(evidence).toContain('Native regression check (advisory)')
    expect(evidence).toContain('**regression**')
    expect(evidence).toContain(`Toolchain image \`${image}\``)
    expect(evidence).toContain(`Base \`${ancestor}\` · pass · 2.5s`)
    expect(evidence).toContain(`Head \`${head}\` · regression · 13.4s`)
    expect(evidence).not.toContain('<raw probe output>')

    expect(
      runNativeShadowReview({ ...env, REVIEW_NATIVE_PROBE: 'missing.sh' }, cwd),
    ).toBeUndefined()
    expect(readFileSync(summary, 'utf8')).toContain('Inconclusive.')
    expect(probe).toHaveBeenCalledOnce()
  } finally {
    stderr.mockRestore()
    rmSync(cwd, { force: true, recursive: true })
  }
})
