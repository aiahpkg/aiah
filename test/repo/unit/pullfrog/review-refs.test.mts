import { expect, it, vi } from 'vitest'

import { resolveReviewRefs } from '../../../../scripts/pullfrog/review-workflow.mts'
import { readChanges } from '../../../../scripts/pullfrog/review.mts'

const { execute } = vi.hoisted(() => ({ execute: vi.fn() }))

vi.mock('node:child_process', () => ({
  execFileSync: execute,
  spawnSync: vi.fn(),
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
