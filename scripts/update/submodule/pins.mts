// Keep release discovery read-only. Only "init" materializes reference trees.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { isMainModule, runMain } from '../../_shared/cli.mts'
import type { ScriptMeta } from '../../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Check, update, or initialize pinned upstream reference submodules.',
  help: 'Usage: pnpm run update:pins -- [check|update|init] [name...] [--dry-run] [--json]',
  category: 'pulk',
  tags: ['update', 'submodule', 'pins', 'upstream'],
  npmScript: 'update:pins',
  json: 'native',
  mutates: true,
}

const specs = [
  [
    'openai-node',
    'openai/openai-node',
    'v',
    '',
    'package.json tests/api-resources/chat/completions/completions.test.ts src/resources/chat/completions/completions.ts src/lib/ChatCompletionStream.ts',
  ],
  [
    'anthropic-sdk-typescript',
    'anthropics/anthropic-sdk-typescript',
    'sdk-v',
    '',
    'package.json tests/api-resources/messages/messages.test.ts src/resources/messages/messages.ts src/lib/MessageStream.ts',
  ],
  [
    'opencode-v1',
    'anomalyco/opencode',
    'v',
    '1',
    'packages/llm/test/provider/openai-compatible-chat.test.ts',
  ],
  [
    'opencode-v2',
    'anomalyco/opencode',
    'v',
    '2',
    'packages/ai/test/provider/openai-compatible-chat.test.ts',
  ],
  ['claude-code', 'anthropics/claude-code', 'v', '', 'CHANGELOG.md README.md'],
  [
    'kev',
    'jaredpalmer/kev',
    'kev-',
    '',
    'LICENSE README.md pyproject.toml kev/api.py kev/anchors.py kev/model.py kev/train.py kev/calibrate.py kev/serve.py tests/test_api.py tests/test_model.py',
  ],
  [
    'pullfrog',
    'pullfrog/pullfrog',
    'v',
    '',
    'LICENSE action.yml entry.ts entryPost.ts package.json',
  ],
]
function git(...args: string[]) {
  return execFileSync('git', args, {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    maxBuffer: 32 * 1024 * 1024,
  }).trim()
}
// oxlint-disable-next-line complexity -- top-level submodule pin updater wrapped for --describe support.
function runSubmodulePins(argv: readonly string[]): void {
  process.chdir(fileURLToPath(new URL('../../../', import.meta.url)))
  const normalized = argv.filter(arg => arg !== '--')
  const dryRun = normalized.includes('--dry-run')
  const json = normalized.includes('--json')
  const positionals = normalized.filter(
    arg => arg !== '--dry-run' && arg !== '--json',
  )
  const [mode = 'check', ...names] = positionals
  assert(
    ['check', 'update', 'init'].includes(mode),
    'Use check, update or init, optionally followed by reference names',
  )
  assert(
    names.every(name => specs.some(([id]) => id === name)),
    'Unknown reference name',
  )
  if (dryRun) {
    const selected = specs
      .filter(([id]) => !names.length || names.includes(id!))
      .map(([id, repo]) => ({ name: id, repo }))
    const payload = {
      ok: true,
      dryRun: true,
      mode,
      selected,
    }
    process.stdout.write(
      json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would run submodule pins mode=${mode} for ${selected.map(s => s.name).join(', ')}\n`,
    )
    return
  }
  for (const [name, repo, prefix, major, files] of specs) {
    if (!name || !repo || prefix === undefined || !files) {
      continue
    }
    if (names.length && !names.includes(name)) {
      continue
    }
    const dir = 'upstream/' + name
    const key = 'submodule.' + dir + '.'
    const url = 'https://github.com/' + repo + '.git'
    const pin = git('ls-files', '--stage', '--', dir).split(/\s+/)[1]
    if (mode === 'init') {
      assert.match(pin ?? '', /^[0-9a-f]{40}$/)
      const paths = files.split(' ').map(file => '/' + file)
      git(
        '-c',
        key +
          'update=!git sparse-checkout set --no-cone ' +
          paths.join(' ') +
          ' && git checkout --detach',
        'submodule',
        'update',
        '--init',
        '--depth=1',
        '--filter=blob:none',
        '--',
        dir,
      )
      git('-C', dir, 'sparse-checkout', 'set', '--no-cone', ...paths)
      assert.equal(git('-C', dir, 'rev-parse', 'HEAD'), pin)
      assert.equal(git('-C', dir, 'rev-list', '--count', 'HEAD'), '1')
      for (const file of files.split(' ')) {
        readFileSync(dir + '/' + file)
      }
      continue
    }
    const refs = new Map(
      git('ls-remote', '--tags', '--sort=-v:refname', url, prefix + '*')
        .split('\n')
        .map(line => {
          const [sha, ref = ''] = line.split(/\s+/)
          return [ref.slice(10), sha] as const
        }),
    )
    const tag = [...refs.keys()].find(
      candidate =>
        candidate.startsWith(prefix) &&
        (name === 'kev'
          ? /^\d+\.\d+(?:\.\d+)?$/.test(candidate.slice(prefix.length))
          : /^\d+\.\d+\.\d+$/.test(candidate.slice(prefix.length))) &&
        (!major || candidate.slice(prefix.length).startsWith(major + '.')),
    )
    assert(tag)
    const sha = refs.get(tag + '^{}') ?? refs.get(tag)
    assert(sha && /^[0-9a-f]{40}$/.test(sha))
    console.log(name, tag, sha, pin === sha ? 'current' : 'update available')
    if (mode === 'check') {
      if (pin !== sha) {
        process.exitCode = 1
      }
      continue
    }
    for (const [field, value] of Object.entries({
      path: dir,
      url,
      shallow: 'true',
      'sparse-checkout': files,
      ref: sha,
      tag,
    })) {
      git('config', '-f', '.gitmodules', key + field, value)
    }
    git('update-index', '--add', '--cacheinfo', '160000', sha, dir)
    for (const file of [
      'src/shim/openai.mts',
      'src/shim/anthropic.mts',
      'src/shim/sse.mts',
      'test/integration/agent-clients.test.mts',
      '.github/workflows/ci.yml',
      '.github/workflows/ship-repair.yml',
      'scripts/ci/check-step.mts',
    ]) {
      const before = readFileSync(file, 'utf8')
      let after = before
      for (const source of files.split(' ')) {
        const base = 'https://github.com/' + repo + '/blob/'
        after = after.replaceAll(/https:\/\/github\.com\/[\w./-]+/g, link =>
          link.startsWith(base) &&
          link.slice(base.length).split('/').slice(1).join('/') === source
            ? base + sha + '/' + source
            : link,
        )
      }
      const version = tag.slice(prefix.length)
      const pkg = (
        {
          'opencode-v1': 'opencode-linux-x64',
          'opencode-v2': '@opencode/cli-linux-x64',
          'claude-code': '@anthropic-ai/claude-code-linux-x64',
        } as Record<string, string>
      )[name]
      if (
        pkg &&
        (file.endsWith('.yml') || file === 'scripts/ci/check-step.mts')
      ) {
        after = after.replaceAll(
          new RegExp(pkg + '@[0-9.]+', 'g'),
          pkg + '@' + version,
        )
        const cachePrefix = (
          {
            'opencode-v1': 'aiah-agent-v1-claude-v1-opencode-',
            'opencode-v2': 'aiah-agent-opencode-v1-',
            'claude-code': '-claude-',
          } as Record<string, string>
        )[name]
        if (cachePrefix) {
          after = after.replaceAll(
            new RegExp(cachePrefix + '[0-9.]+', 'g'),
            cachePrefix + version,
          )
        }
      }
      if (after !== before) {
        writeFileSync(file, after)
      }
    }
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(() => runSubmodulePins(process.argv.slice(2)), SCRIPT_META)
}
