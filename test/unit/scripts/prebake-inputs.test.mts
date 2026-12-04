import { execFileSync } from 'node:child_process'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { afterEach, beforeEach, expect, it } from 'vitest'
import { parse } from 'yaml'
import {
  prebakePaths,
  prebakePlan,
  runtimeFingerprint,
  matchingRuntimeImage,
  shouldPrebake,
  writePrebakeDecision,
} from '../../../scripts/prebake/check/inputs.mts'
import { findReusableRuntime } from '../../../scripts/prebake/check/runtime-image.mts'

let cwd: string
let base: string

function git(...args: string[]): string {
  return execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
}

function write(path: string, content: string): void {
  const fullPath = join(cwd, path)
  mkdirSync(dirname(fullPath), { recursive: true })
  writeFileSync(fullPath, content)
}

function commit(): string {
  git('add', '--all')
  git(
    '-c',
    'user.name=Test',
    '-c',
    'user.email=prebake@example.invalid',
    '-c',
    'commit.gpgsign=false',
    'commit',
    '-qm',
    'fixture',
  )
  return git('rev-parse', 'HEAD')
}

function event(before: string, after: string): NodeJS.ProcessEnv {
  return {
    ...process.env,
    GITHUB_EVENT_NAME: 'push',
    GITHUB_SHA: after,
    PREBAKE_BEFORE: before,
  }
}

beforeEach(() => {
  cwd = mkdtempSync(join(tmpdir(), 'aiah-prebake-guard-'))
  git('init', '-q')
  write('scripts/smolmaxxing/model.pin', 'model-1\n')
  write('scripts/smolmaxxing/runtime.pin', 'runtime-1\n')
  write('scripts/prebake/runtime.Dockerfile', 'FROM example/base:1\n')
  write('patches/smolmaxxing/runtime.patch', 'patch-1\n')
  base = commit()
})

afterEach(() => rmSync(cwd, { recursive: true, force: true }))

it('skips a rewritten tip where image inputs are identical', () => {
  write('scripts/smolmaxxing/model.pin', 'model-2\n')
  const previous = commit()
  git('switch', '--detach', base)
  write('scripts/smolmaxxing/model.pin', 'model-2\n')
  write('README.md', 'Unrelated edit in the squashed commit\n')
  const rewritten = commit()

  expect(git('merge-base', previous, rewritten)).toBe(base)
  expect(shouldPrebake(event(base, rewritten), cwd)).toBe(true)
  expect(shouldPrebake(event(previous, rewritten), cwd)).toBe(false)
})

it.each([
  'LICENSE',
  'scripts/smolmaxxing/model.pin',
  'scripts/smolmaxxing/runtime.pin',
  'scripts/prebake/runtime.Dockerfile',
  'patches/smolmaxxing/runtime.patch',
])('allows a real change to %s', path => {
  write(path, 'changed\n')
  expect(shouldPrebake(event(base, commit()), cwd)).toBe(true)
})

it('ignores shared tooling, pinned consumer digests, and patch documentation', () => {
  write('.gitmodules', 'unrelated submodule metadata\n')
  write(
    '.github/workflows/smolmaxxing-prebake.yml',
    'name: Only workflow metadata changed\n',
  )
  write('scripts/smolmaxxing/images.pin', 'a new release digest\n')
  write('patches/smolmaxxing/README.md', 'documentation\n')
  write('patches/smolmaxxing/nested/guide.md', 'documentation\n')
  expect(shouldPrebake(event(base, commit()), cwd)).toBe(false)
})

it('fetches the exact old commit when the checkout is shallow', () => {
  write('scripts/smolmaxxing/model.pin', 'model-2\n')
  const previous = commit()
  git('switch', '--detach', base)
  write('scripts/smolmaxxing/model.pin', 'model-2\n')
  write('README.md', 'Unrelated edit\n')
  const rewritten = commit()
  git('branch', 'rewrite', rewritten)
  git('branch', 'previous', previous)
  const shallowParent = mkdtempSync(join(tmpdir(), 'aiah-prebake-shallow-'))
  try {
    const checkout = join(shallowParent, 'checkout')
    execFileSync('git', [
      'clone',
      '-q',
      '--depth=1',
      '--branch',
      'rewrite',
      'file://' + cwd,
      checkout,
    ])
    expect(shouldPrebake(event(previous, rewritten), checkout)).toBe(false)
  } finally {
    rmSync(shallowParent, { recursive: true, force: true })
  }
})

it('fails closed without exact tips and permits deliberate manual dispatch', () => {
  const output = join(cwd, 'decision')
  const env = { ...event('0'.repeat(40), base), GITHUB_OUTPUT: output }
  expect(() => writePrebakeDecision(env, cwd)).toThrow(
    'Both push tips must be known',
  )
  expect(() =>
    writePrebakeDecision({ ...env, PREBAKE_BEFORE: '1'.repeat(40) }, cwd),
  ).toThrow('Could not fetch the exact previous tip')
  expect(() =>
    writePrebakeDecision(
      { ...event(base, '1'.repeat(40)), GITHUB_OUTPUT: output },
      cwd,
    ),
  ).toThrow('Could not compare the exact push tips')
  expect(() => readFileSync(output)).toThrow()
  writePrebakeDecision(
    {
      GITHUB_EVENT_NAME: 'workflow_dispatch',
      GITHUB_SHA: base,
      GITHUB_OUTPUT: output,
    },
    cwd,
  )
  expect(readFileSync(output, 'utf8')).toBe(
    'prebake=true\ngemma-only=false\nruntime-key=' +
      runtimeFingerprint(cwd, base) +
      '\n',
  )
})

it('uses matching path filters and gates every expensive workflow job', () => {
  const workflow = parse(
    readFileSync(
      new URL(
        '../../../.github/workflows/smolmaxxing-prebake.yml',
        import.meta.url,
      ),
      'utf8',
    ),
  )
  expect(workflow.on.push.paths).toEqual(prebakePaths)
  expect(workflow.jobs['check-prebake-inputs'].steps.at(-1)).toMatchObject({
    id: 'reuse',
    if: "steps.inputs.outputs.gemma-only == 'true'",
  })
  expect(workflow.jobs['prebake-aiah-llama']).toMatchObject({
    needs: 'check-prebake-inputs',
    if: "needs.check-prebake-inputs.outputs.prebake == 'true' && needs.check-prebake-inputs.outputs.runtime == ''",
  })
  expect(workflow.jobs['publish-aiah-llama'].needs).toEqual([
    'check-prebake-inputs',
    'prebake-aiah-llama',
  ])
  expect(workflow.jobs['publish-aiah-llama'].if).toContain(
    "outputs.runtime != ''",
  )
  expect(workflow.jobs['smoke-image'].needs).toEqual([
    'check-prebake-inputs',
    'publish-aiah-llama',
  ])
  expect(workflow.jobs['smoke-image'].steps.at(-1)).toMatchObject({
    env: {
      BOTH_MODES: "${{ needs.check-prebake-inputs.outputs.runtime != '' }}",
      MODEL: '${{ steps.prepare.outputs.model }}',
    },
    run: 'bash test/scripts/gemma-image-conformance.sh "$IMAGE" "$MODEL" "$BOTH_MODES"',
  })
})

it('detects a real gitlink change independently of submodule ignore settings', () => {
  const writeLink = (object: string) => {
    git(
      'update-index',
      '--add',
      '--cacheinfo',
      '160000,' + object + ',upstream/smolmaxxing',
    )
    git(
      '-c',
      'user.name=Test',
      '-c',
      'user.email=prebake@example.invalid',
      '-c',
      'commit.gpgsign=false',
      'commit',
      '-qm',
      'gitlink',
    )
    return git('rev-parse', 'HEAD')
  }
  const previous = writeLink('1'.repeat(40))
  const updated = writeLink('2'.repeat(40))
  git('config', 'diff.ignoreSubmodules', 'all')
  expect(shouldPrebake(event(previous, updated), cwd)).toBe(true)
})

it('selects reuse only for a Gemma-only change to the exact tips', () => {
  expect(prebakePlan(event(base, base), cwd)).toEqual({
    prebake: false,
    gemmaOnly: false,
    runtimeKey: '',
  })
  write('scripts/smolmaxxing/model.pin', 'model-2\n')
  const gemma = commit()
  const runtimeKey = runtimeFingerprint(cwd, base)
  expect(prebakePlan(event(base, gemma), cwd)).toEqual({
    prebake: true,
    gemmaOnly: true,
    runtimeKey,
  })

  write('scripts/prebake/smolmaxxing.sh', 'different runtime recipe\n')
  const differentRuntime = commit()
  const plan = prebakePlan(event(base, differentRuntime), cwd)
  expect(plan).toMatchObject({ prebake: true, gemmaOnly: false })
  expect(plan.runtimeKey).not.toBe(runtimeKey)
})

it('confirms only a pinned Linux x64 runtime with matching provenance', () => {
  const digest = 'ghcr.io/example/aiah-llama@sha256:' + '1'.repeat(64)
  const key = runtimeFingerprint(cwd, base)
  const image = {
    Os: 'linux',
    Architecture: 'amd64',
    Config: { Labels: { 'io.aiah.runtime-inputs-sha256': key } },
  }
  const usable = (metadata: unknown) =>
    matchingRuntimeImage(digest, 'example/aiah', key, metadata)
  expect(usable(image)).toBe(true)
  expect(usable({ ...image, Architecture: 'arm64' })).toBe(false)
  expect(usable({ ...image, Config: { Labels: {} } })).toBe(false)
  expect(
    usable({
      ...image,
      Config: {
        Labels: {
          ...image.Config.Labels,
          'io.aiah.model-range-pin': 'old-model',
        },
      },
    }),
  ).toBe(false)
  expect(
    matchingRuntimeImage(
      digest.replace(digest.split('@')[1]!, 'latest'),
      'example/aiah',
      key,
      image,
    ),
  ).toBe(false)
  expect(matchingRuntimeImage(digest, 'other/aiah', key, image)).toBe(false)
})

it('probes only the pinned image and falls back when the registry is unavailable', () => {
  const key = runtimeFingerprint(cwd, base)
  const digest = 'ghcr.io/example/aiah-llama@sha256:' + '1'.repeat(64)
  const env = {
    ...process.env,
    GITHUB_REPOSITORY: 'example/aiah',
    GITHUB_ACTOR: 'example',
    GH_TOKEN: 'test-token',
    RUNTIME_KEY: key,
    PATH: join(cwd, 'bin'),
    TEST_RUNTIME_DIGEST: digest,
  }
  expect(findReusableRuntime(env, cwd)).toBeUndefined()

  write('scripts/smolmaxxing/images.pin', `runtime ${digest}\n`)
  const docker = join(cwd, 'bin/docker')
  mkdirSync(dirname(docker))
  writeFileSync(
    docker,
    `#!/bin/sh
case $1 in
  login) read -r token; [ "$token" = test-token ] && [ "$5" = --password-stdin ];;
  pull) [ "$2" = --platform ] && [ "$3" = linux/amd64 ] &&
    [ "$4" = "$TEST_RUNTIME_DIGEST" ] && [ -z "$FAIL_RUNTIME_PULL" ];;
  image) [ "$5" = "$TEST_RUNTIME_DIGEST" ] &&
    printf '{"Os":"linux","Architecture":"amd64","Config":{"Labels":{"io.aiah.runtime-inputs-sha256":"%s"}}}\n' "$RUNTIME_KEY";;
  *) exit 1;;
esac
`,
    { mode: 0o755 },
  )
  expect(findReusableRuntime(env, cwd)).toBe(digest)
  expect(
    findReusableRuntime({ ...env, FAIL_RUNTIME_PULL: '1' }, cwd),
  ).toBeUndefined()
  expect(findReusableRuntime({ ...env, GH_TOKEN: '' }, cwd)).toBeUndefined()
})
