import { spawnSync } from 'node:child_process'
import {
  mkdirSync,
  readFileSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import {
  applyRepairPatch,
  assertReceipt,
  assertRepairSnapshot,
  fixedWitness,
  git,
  parseRepairOutput,
  planRepair,
  validateRepair,
  proposalDigest,
  publishRepair,
  replacementPatch,
  withRepairTree,
} from '../../../scripts/ship/repair/index.mts'
import type { RepairPlan } from '../../../scripts/ship/repair/index.mts'

const path = 'src/fallback.mts'
const testPath = 'fallback.test.mts'
const source = (expression: string) =>
  `export function fallback(value: number) {\n  return ${expression}\n}\n`

function fixture() {
  const cwd = mkdtempSync(join(tmpdir(), 'aiah-ship-test-'))
  git(cwd, ['init', '--quiet'])
  git(cwd, ['config', 'user.name', 'Fixture'])
  git(cwd, ['config', 'user.email', 'fixture@example.invalid'])
  return cwd
}

describe('supervised repair evidence', () => {
  it('turns a unique literal replacement into a Git patch', () => {
    const cwd = fixture()
    try {
      mkdirSync(join(cwd, 'src'))
      writeFileSync(join(cwd, path), source('value'))
      git(cwd, ['add', '.'])
      git(cwd, ['-c', 'commit.gpgsign=false', 'commit', '-m', 'source'])
      const head = git(cwd, ['rev-parse', 'HEAD']).trim()
      const plan = {
        repo: 'example/aiah',
        pr: '1',
        head,
        branch: 'main',
        path,
        base: head,
        sourceRef: 'test',
        finding: {} as RepairPlan['finding'],
      }
      const patch = replacementPatch(
        plan,
        { before: 'return value', after: 'return value + "$&" + "$$"' },
        cwd,
      )
      withRepairTree(cwd, head, checkout => {
        applyRepairPatch(checkout, path, patch)
        expect(readFileSync(join(checkout, path), 'utf8')).toContain(
          'return value + "$&" + "$$"',
        )
      })
      expect(() =>
        replacementPatch(plan, { before: 'value', after: 'other' }, cwd),
      ).toThrow('exactly once')
      expect(() =>
        replacementPatch(plan, { before: '', after: 'other' }, cwd),
      ).toThrow('nonempty before')
      expect(() =>
        replacementPatch(
          plan,
          { before: 'return value', after: 'return value' },
          cwd,
        ),
      ).toThrow('distinct after')
      expect(
        replacementPatch(plan, { before: 'return value', after: '' }, cwd),
      ).toContain('-  return value')
    } finally {
      rmSync(cwd, { recursive: true, force: true })
    }
  })

  it('replays the original assertion, accepts its correction, and rejects unrelated changes', () => {
    const cwd = fixture()
    try {
      git(cwd, [
        '-c',
        'commit.gpgsign=false',
        'commit',
        '--allow-empty',
        '-m',
        'base',
      ])
      const base = git(cwd, ['rev-parse', 'HEAD']).trim()
      // The ordinary reviewer supports one explicit test with a primitive witness.
      mkdirSync(join(cwd, 'src'))
      writeFileSync(join(cwd, path), source('value || 30'))
      writeFileSync(
        join(cwd, testPath),
        `import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fallback } from './src/fallback.mts'
test('retain zero', () => assert.equal(fallback(0), 0))
`,
      )
      git(cwd, ['add', '.'])
      git(cwd, ['-c', 'commit.gpgsign=false', 'commit', '-m', 'regressed'])
      const head = git(cwd, ['rev-parse', 'HEAD']).trim()
      const plan: RepairPlan = {
        repo: 'example/aiah',
        pr: '1',
        head,
        branch: 'main',
        path,
        base,
        sourceRef: 'test',
        finding: {
          path,
          changedLine: 2,
          test: testPath,
          line: 4,
          function: 'fallback',
          input: { value: 0 },
          expected: 0,
          actual: 30,
        },
      }
      writeFileSync(join(cwd, path), source('value ?? 30'))
      const patch = git(cwd, ['diff', '--', path])
      withRepairTree(cwd, head, checkout => {
        const tree = applyRepairPatch(checkout, path, patch)
        expect(fixedWitness(plan, checkout, tree)).toBe(true)
        expect(
          fixedWitness(
            { ...plan, finding: { ...plan.finding, expected: 1 } },
            checkout,
            tree,
          ),
        ).toBe(false)
        const stamp = { GITHUB_RUN_ID: '5', GITHUB_RUN_ATTEMPT: '1' }
        const receipt = {
          patch,
          digest: proposalDigest(patch),
          tree,
          run: '5',
          attempt: '1',
          plan,
        }
        expect(() => assertReceipt(receipt, plan, stamp)).not.toThrow()
        expect(() =>
          assertReceipt(receipt, plan, { ...stamp, GITHUB_RUN_ATTEMPT: '2' }),
        ).toThrow('different run')
        expect(() =>
          assertReceipt({ ...receipt, patch: patch + ' ' }, plan, stamp),
        ).toThrow('integrity')
      })
      writeFileSync(join(cwd, testPath), 'changed')
      const withTest = git(cwd, ['diff'])
      expect(() =>
        withRepairTree(cwd, head, checkout =>
          applyRepairPatch(checkout, path, withTest),
        ),
      ).toThrow('exactly the requested source file')
    } finally {
      rmSync(cwd, { recursive: true, force: true })
    }
  })

  it('rejects a stale head, draft, fork, or malformed model output', () => {
    const target = {
      repo: 'example/aiah',
      pr: '2',
      path,
      branch: 'main',
      head: 'a'.repeat(40),
    }
    const snapshot = {
      state: 'open',
      draft: false,
      base: {
        sha: 'b'.repeat(40),
        ref: 'main',
        repo: { full_name: target.repo },
      },
      head: { sha: target.head, ref: 'work', repo: { full_name: target.repo } },
    }
    expect(() => assertRepairSnapshot(target, snapshot)).not.toThrow()
    expect(() =>
      assertRepairSnapshot(target, { ...snapshot, draft: true }),
    ).toThrow('non-draft')
    expect(() =>
      assertRepairSnapshot(target, {
        ...snapshot,
        head: { ...snapshot.head, sha: 'c'.repeat(40) },
      }),
    ).toThrow('changed')
    expect(() =>
      assertRepairSnapshot(target, {
        ...snapshot,
        head: { ...snapshot.head, repo: { full_name: 'other/aiah' } },
      }),
    ).toThrow('same-repository')
    expect(() =>
      parseRepairOutput(JSON.stringify({ patch: '', command: 'unexpected' })),
    ).toThrow('structured')
  })
})

it('a stopped or unreadable live switch prevents any bot write', () => {
  const cwd = fixture()
  try {
    const bin = join(cwd, 'bin')
    const trace = join(cwd, 'trace')
    mkdirSync(bin)
    writeFileSync(
      join(bin, 'gh'),
      `#!/bin/sh
printf '%s\n' "$*" >> "${trace}"
if [ "$SHIP_TEST_STOP" = true ]; then
  echo '{"value":"false"}'
else
  exit 1
fi
`,
      { mode: 0o755 },
    )
    vi.stubEnv('PATH', `${bin}:${process.env.PATH}`)
    const env = {
      GH_TOKEN: 'read',
      SHIP_PR_APP_TOKEN: 'bot',
      SHIP_CONTROL_TOKEN: 'control',
      SHIP_ENABLED: 'true',
      SHIP_DEFAULT_BRANCH: 'main',
      GITHUB_REPOSITORY: 'example/aiah',
      GITHUB_RUN_ID: '5',
      GITHUB_RUN_ATTEMPT: '1',
    }
    const plan: RepairPlan = {
      repo: 'example/aiah',
      pr: '1',
      head: 'a'.repeat(40),
      branch: 'main',
      path,
      base: 'b'.repeat(40),
      sourceRef: 'test',
      finding: {
        path,
        changedLine: 2,
        test: testPath,
        line: 4,
        function: 'fallback',
        input: { value: 0 },
        expected: 0,
        actual: 30,
      },
    }
    const patch = 'unused'
    const receipt = {
      plan,
      patch,
      digest: proposalDigest(patch),
      tree: 'c'.repeat(40),
      run: '5',
      attempt: '1',
    }
    for (const value of ['true', 'false']) {
      vi.stubEnv('SHIP_TEST_STOP', value)
      expect(() => publishRepair(receipt, plan, cwd, env)).toThrow(
        'Repair writes are paused',
      )
    }
    expect(readFileSync(trace, 'utf8').trim().split('\n')).toEqual([
      'api repos/example/aiah/actions/variables/AIAH_SHIP_ENABLED',
      'api repos/example/aiah/actions/variables/AIAH_SHIP_ENABLED',
    ])
  } finally {
    vi.unstubAllEnvs()
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('fetches a pinned regression and validates an actual repair without write credentials', async () => {
  const cwd = fixture()
  try {
    mkdirSync(join(cwd, 'src'))
    writeFileSync(join(cwd, path), source('value ?? 30'))
    writeFileSync(
      join(cwd, testPath),
      `import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fallback } from './src/fallback.mts'
test('retain zero', () => assert.equal(fallback(0), 0))
`,
    )
    git(cwd, ['add', '.'])
    git(cwd, ['-c', 'commit.gpgsign=false', 'commit', '-m', 'baseline'])
    const base = git(cwd, ['rev-parse', 'HEAD']).trim()
    writeFileSync(join(cwd, path), source('value || 30'))
    git(cwd, ['-c', 'commit.gpgsign=false', 'commit', '-am', 'regression'])
    const head = git(cwd, ['rev-parse', 'HEAD']).trim()
    git(cwd, ['remote', 'add', 'origin', cwd])
    expect(
      spawnSync(process.execPath, ['--test', testPath], { cwd }).status,
    ).toBe(1)

    const repo = 'example/aiah'
    const bin = join(cwd, 'fixture-bin')
    mkdirSync(bin)
    const writeJson = (name: string, value: unknown) =>
      writeFileSync(join(bin, name), JSON.stringify(value))
    writeJson('pull', {
      state: 'open',
      draft: false,
      base: { sha: base, ref: 'main', repo: { full_name: repo } },
      head: { sha: head, ref: 'topic', repo: { full_name: repo } },
    })
    writeJson('runs', {
      workflow_runs: [
        {
          path: '.github/workflows/ci.yml',
          head_sha: head,
          event: 'pull_request',
          status: 'completed',
          conclusion: 'failure',
          id: 42,
          run_attempt: 1,
          pull_requests: [
            { number: 1, base: { sha: base }, head: { sha: head } },
          ],
        },
      ],
    })
    writeJson('compare', { files: [{ filename: path }] })
    writeJson('jobs', { jobs: [{ name: 'Check', conclusion: 'failure' }] })
    writeFileSync(
      join(bin, 'gh'),
      `#!/bin/sh
set -eu
test "$1" = api
root=$(dirname "$0")
case "$2" in
  */pulls/1) cat "$root/pull" ;;
  */actions/workflows/ci.yml/runs*) cat "$root/runs" ;;
  */compare/*) cat "$root/compare" ;;
  */actions/runs/42/attempts/1/jobs*) cat "$root/jobs" ;;
  *) exit 2 ;;
esac
`,
      { mode: 0o755 },
    )
    writeFileSync(
      join(bin, 'pnpm'),
      `#!/bin/sh
set -eu
test -z "\${GH_TOKEN:-}\${SHIP_PR_APP_TOKEN:-}\${SHIP_CONTROL_TOKEN:-}"
case "$*" in
  'install --frozen-lockfile --ignore-scripts') exit 0 ;;
  'run check') exec node --test fallback.test.mts ;;
  *) exit 2 ;;
esac
`,
      { mode: 0o755 },
    )

    const env = {
      ...process.env,
      PATH: `${bin}:${process.env.PATH}`,
      GH_TOKEN: 'fixture-read',
      SHIP_PR_APP_TOKEN: 'fixture-write',
      SHIP_CONTROL_TOKEN: 'fixture-control',
      GITHUB_RUN_ID: '7',
      GITHUB_RUN_ATTEMPT: '1',
    }
    vi.stubEnv('PATH', env.PATH)
    const target = { repo, pr: '1', head, path, branch: 'main' }
    const plan = await planRepair(target, env, cwd)
    expect(plan.finding).toMatchObject({
      expected: 0,
      actual: 30,
      test: testPath,
    })

    writeFileSync(join(cwd, path), source('value ?? 30'))
    const patch = git(cwd, ['diff', '--', path])
    const receipt = validateRepair(plan, patch, cwd, env)
    expect(() => assertReceipt(receipt, plan, env)).not.toThrow()
    expect(receipt.digest).toBe(proposalDigest(patch))
    expect(git(cwd, ['rev-parse', 'HEAD']).trim()).toBe(head)
    expect(git(cwd, ['branch', '--list', 'aiah/repair/*'])).toBe('')

    const checker = join(bin, 'pnpm')
    writeFileSync(
      checker,
      readFileSync(checker, 'utf8').replace(
        'exec node --test',
        'printf "\n" >> src/fallback.mts; exec node --test',
      ),
    )
    expect(() => validateRepair(plan, patch, cwd, env)).toThrow(
      'Candidate changed while repository checks ran',
    )

    writeJson('compare', {
      files: [{ filename: path }, { filename: '.github/workflows/ci.yml' }],
    })
    await expect(planRepair(target, env, cwd)).rejects.toThrow(
      'Expected a failed CI run',
    )
  } finally {
    vi.unstubAllEnvs()
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('resumes a paused draft write from a prior validation without pushing twice', () => {
  const cwd = fixture()
  try {
    mkdirSync(join(cwd, 'src'))
    writeFileSync(join(cwd, path), source('value || 30'))
    writeFileSync(
      join(cwd, testPath),
      `import { test } from 'node:test'
import assert from 'node:assert/strict'
import { fallback } from './src/fallback.mts'
test('retain zero', () => assert.equal(fallback(0), 0))
`,
    )
    git(cwd, ['add', '.'])
    git(cwd, ['-c', 'commit.gpgsign=false', 'commit', '-m', 'regressed'])
    const head = git(cwd, ['rev-parse', 'HEAD']).trim()
    const remote = join(cwd, 'remote.git')
    git(cwd, ['init', '--bare', '--quiet', remote])
    git(cwd, ['remote', 'add', 'origin', remote])
    git(cwd, ['push', '--quiet', 'origin', 'HEAD:refs/heads/topic'])
    const repo = 'example/aiah'
    const plan: RepairPlan = {
      repo,
      pr: '1',
      head,
      branch: 'main',
      path,
      base: head,
      sourceRef: 'topic',
      finding: {
        path,
        changedLine: 2,
        test: testPath,
        line: 4,
        function: 'fallback',
        input: { value: 0 },
        expected: 0,
        actual: 30,
      },
    }
    writeFileSync(join(cwd, path), source('value ?? 30'))
    const patch = git(cwd, ['diff', '--', path])
    const tree = withRepairTree(cwd, head, checkout =>
      applyRepairPatch(checkout, path, patch),
    )
    const receipt = {
      plan,
      patch,
      tree,
      digest: proposalDigest(patch),
      run: '5',
      attempt: '1',
    }
    const ref = `refs/heads/aiah/repair/${plan.pr}/${head}`
    const bin = join(cwd, 'bin')
    mkdirSync(bin)
    writeFileSync(
      join(bin, 'protection'),
      JSON.stringify({
        enforce_admins: { enabled: true },
        allow_force_pushes: { enabled: false },
        required_pull_request_reviews: {
          dismiss_stale_reviews: true,
          require_last_push_approval: true,
          require_code_owner_reviews: true,
          required_approving_review_count: 1,
        },
        required_status_checks: {
          strict: true,
          checks: [
            'Check',
            'Agent client compatibility',
            'llama.cpp server conformance',
          ].map(context => ({ context, app_id: 15_368 })),
        },
      }),
    )
    writeFileSync(
      join(bin, 'pull'),
      JSON.stringify({
        state: 'open',
        draft: false,
        base: { sha: head, ref: 'main', repo: { full_name: repo } },
        head: { sha: head, ref: 'topic', repo: { full_name: repo } },
      }),
    )
    writeFileSync(
      join(bin, 'gh'),
      `#!/bin/sh
set -eu
root=$(dirname "$0")
if [ "$1" = pr ]; then
  test "$2" = create
  test "$GH_TOKEN" = fixture-bot
  test ! -e "$root/draft"
  cat > "$root/draft"
  exit
fi
test "$1" = api
case "$2" in
  */actions/variables/AIAH_SHIP_ENABLED)
    test "$GH_TOKEN" = fixture-control
    if [ "$FIXTURE_STOP_AFTER_PUSH" = true ] && git --git-dir="$root/../remote.git" show-ref --quiet --verify "${ref}"; then
      printf '{"value":"false"}'
    else
      printf '{"value":"true"}'
    fi ;;
  */branches/main/protection)
    test "$GH_TOKEN" = fixture-control
    cat "$root/protection" ;;
  */pulls/1) test "$GH_TOKEN" = fixture-read; cat "$root/pull" ;;
  */actions/workflows/*/runs*) printf '{"workflow_runs":[],"total_count":0}' ;;
  */pulls\\?state=all*) if [ -e "$root/draft" ]; then printf '[{}]'; else printf '[]'; fi ;;
  */pulls\\?state=open*|*/issues\\?state=open*) printf '[]' ;;
  *) exit 2 ;;
esac
`,
      { mode: 0o755 },
    )
    vi.stubEnv('PATH', `${bin}:${process.env.PATH}`)
    vi.stubEnv('FIXTURE_STOP_AFTER_PUSH', 'true')
    const env = {
      ...process.env,
      GH_TOKEN: 'fixture-read',
      SHIP_PR_APP_TOKEN: 'fixture-bot',
      SHIP_CONTROL_TOKEN: 'fixture-control',
      SHIP_ENABLED: 'true',
      SHIP_DEFAULT_BRANCH: 'main',
      GITHUB_REPOSITORY: repo,
      SHIP_WEEKLY_MINUTES: '100',
      GITHUB_RUN_ID: '5',
      GITHUB_RUN_ATTEMPT: '1',
    }
    expect(() => publishRepair(receipt, plan, cwd, env)).toThrow(
      'Repair writes are paused',
    )
    const before = git(cwd, ['ls-remote', '--heads', 'origin', ref])
    expect(before).toMatch(/^[a-f0-9]{40}\trefs\/heads\/aiah\/repair\//)
    expect(() => readFileSync(join(bin, 'draft'))).toThrow()

    vi.stubEnv('FIXTURE_STOP_AFTER_PUSH', 'false')
    const retry = {
      ...env,
      GITHUB_RUN_ATTEMPT: '2',
      SHIP_VALIDATED_ATTEMPT: '1',
    }
    expect(() => publishRepair(receipt, plan, cwd, retry)).not.toThrow()
    expect(readFileSync(join(bin, 'draft'), 'utf8')).toContain(
      'Follow-up to #1',
    )
    expect(git(cwd, ['ls-remote', '--heads', 'origin', ref])).toBe(before)
    expect(() => publishRepair(receipt, plan, cwd, retry)).not.toThrow()
    expect(() =>
      assertReceipt(receipt, plan, { ...retry, SHIP_VALIDATED_ATTEMPT: '3' }),
    ).toThrow('different run or validation attempt')
  } finally {
    vi.unstubAllEnvs()
    rmSync(cwd, { recursive: true, force: true })
  }
})

it('uses the producer attempt to find artifacts on a partial workflow rerun', () => {
  const workflow = readFileSync(
    new URL('../../../.github/workflows/ship-repair.yml', import.meta.url),
    'utf8',
  )
  expect(workflow).toContain(
    'name: aiah-repair-proposal-${{ needs.propose.outputs.attempt }}',
  )
  expect(workflow).toContain(
    'name: aiah-repair-verified-${{ needs.validate.outputs.attempt }}',
  )
  expect(workflow).toContain(
    'SHIP_VALIDATED_ATTEMPT: ${{ needs.validate.outputs.attempt }}',
  )
})
