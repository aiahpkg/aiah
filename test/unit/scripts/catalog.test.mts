import { spawnSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import packageJson from '../../../package.json' with { type: 'json' }
import {
  buildDescribePayload,
  formatHelpText,
  hasBareDoubleDash,
  helpRequest,
  isJsonRequested,
  isMainModule,
  runMainAsync,
} from '../../../scripts/_shared/cli.mts'
import {
  AGENTS_CATALOG_END,
  AGENTS_CATALOG_START,
  buildScriptCatalog,
  extractNodeScriptTarget,
  extractStaticScriptMeta,
  findCatalogEntries,
  findScriptRecipes,
  isMutatingContractEntry,
  loadScriptRecipes,
  renderAgentsCatalogTable,
  SCRIPT_RECIPES_PATH,
  spliceAgentsCatalog,
  syncCatalogDocs,
  verifyCatalogIntegrity,
} from '../../../scripts/catalog.mts'
import { REPO_ROOT } from '../../../scripts/paths/root.mts'

const tempDirs: string[] = []

function makeTempRepo(): string {
  const dir = mkdtempSync(path.join(tmpdir(), 'aiah-catalog-test-'))
  tempDirs.push(dir)
  return dir
}

function writeFixtureFile(root: string, rel: string, content: string): void {
  const full = path.join(root, rel)
  mkdirSync(path.dirname(full), { recursive: true })
  writeFileSync(full, content, 'utf8')
}

afterEach(() => {
  vi.restoreAllMocks()
  process.exitCode = undefined
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true })
  }
})

describe('scripts/_shared/cli.mts self-describing CLI runner', () => {
  it('parses help, describe, json, and bare double-dash predicates', () => {
    expect(helpRequest(['--describe', '--help'])).toBe('describe')
    expect(helpRequest(['-h'])).toBe('help')
    expect(helpRequest(['--help'])).toBe('help')
    expect(helpRequest(['--json'])).toBeUndefined()
    expect(isJsonRequested(['--find', 'codify', '--json'])).toBe(true)
    expect(isJsonRequested(['--find', 'codify'])).toBe(false)
    expect(hasBareDoubleDash(['--flag', '--', '--other'])).toBe(true)
    expect(hasBareDoubleDash(['--flag'])).toBe(false)
    expect(isMainModule(import.meta.url, '')).toBe(false)
  })

  it('builds structured describe payload and formatted help text', () => {
    const meta = {
      describe: 'Check repository codify rules.',
      help: 'Usage: pnpm run check:codify [--json]',
      category: 'check' as const,
      tags: ['codify', 'check'],
      examples: ['pnpm run check:codify', 'pnpm run check:codify --json'],
      npmScript: 'check:codify',
      json: 'native' as const,
    }
    expect(
      buildDescribePayload(meta, '/repo/scripts/check/codify.mts'),
    ).toEqual({
      name: 'codify.mts',
      version: packageJson.version,
      description: 'Check repository codify rules.',
      category: 'check',
      tags: ['codify', 'check'],
      npmScript: 'check:codify',
      help: 'Usage: pnpm run check:codify [--json]',
      examples: ['pnpm run check:codify', 'pnpm run check:codify --json'],
      json: 'native',
    })
    const help = formatHelpText(meta)
    expect(help).toContain('Check repository codify rules.')
    expect(help).toContain('Usage: pnpm run check:codify [--json]')
    expect(help).toContain('Examples:\n  pnpm run check:codify')
  })

  it('answers --describe, --help, passthroughArgs, and --json result/error modes without leaking exceptions', async () => {
    const writes: string[] = []
    const errWrites: string[] = []
    vi.spyOn(process.stdout, 'write').mockImplementation(chunk => {
      writes.push(String(chunk))
      return true
    })
    vi.spyOn(process.stderr, 'write').mockImplementation(chunk => {
      errWrites.push(String(chunk))
      return true
    })

    const invoked = vi.fn(() => ({ ok: true, count: 3 }))
    const meta = {
      describe: 'Sample script.',
      help: 'Usage: node sample.mts [--json]',
      json: 'result' as const,
    }

    await runMainAsync(
      invoked,
      meta,
      ['--describe', '--json'],
      '/tmp/sample.mts',
    )
    expect(invoked).not.toHaveBeenCalled()
    expect(JSON.parse(writes.pop()!)).toMatchObject({
      name: 'sample.mts',
      version: packageJson.version,
      description: 'Sample script.',
    })

    await runMainAsync(invoked, meta, ['--help'], '/tmp/sample.mts')
    expect(invoked).not.toHaveBeenCalled()
    expect(writes.pop()).toContain('Usage: node sample.mts [--json]')

    await runMainAsync(invoked, meta, ['--json'], '/tmp/sample.mts')
    expect(invoked).toHaveBeenCalledOnce()
    expect(JSON.parse(writes.pop()!)).toEqual({ ok: true, count: 3 })

    // Passthrough scripts forward --help to main, answering only standalone --describe.
    const passMain = vi.fn(() => 0)
    await runMainAsync(
      passMain,
      { describe: 'Passthrough.', passthroughArgs: true },
      ['plan', '--help'],
      '/tmp/pass.mts',
    )
    expect(passMain).toHaveBeenCalledOnce()

    // POSIX -- boundary stops control-flag parsing for --help, --describe, and --json.
    const afterDashMain = vi.fn(() => ({ forwarded: true }))
    const writesBeforeDash = writes.length
    await runMainAsync(
      afterDashMain,
      meta,
      ['--', '--help', '--describe', '--json'],
      '/tmp/sample.mts',
    )
    expect(afterDashMain).toHaveBeenCalledOnce()
    expect(writes.length).toBe(writesBeforeDash)

    // Failing result-json script writes structured JSON error and sets exitCode = 1.
    await runMainAsync(
      () => {
        throw new Error('boom')
      },
      meta,
      ['--json'],
      '/tmp/sample.mts',
    )
    expect(JSON.parse(writes.pop()!)).toEqual({ ok: false, error: 'boom' })
    expect(process.exitCode).toBe(1)

    // Failing plain script writes to stderr.
    process.exitCode = undefined
    await runMainAsync(
      () => {
        throw new Error('plain boom')
      },
      { describe: 'Plain' },
      [],
      '/tmp/plain.mts',
    )
    expect(errWrites.pop()).toBe('plain boom\n')
    expect(process.exitCode).toBe(1)
  })
})

describe('scripts/catalog.mts repository script catalog and completeness', () => {
  it('catalogs every package.json script and standalone self-describing script cleanly', () => {
    const report = buildScriptCatalog(REPO_ROOT)
    const pkgScriptNames = Object.keys(packageJson.scripts).toSorted()
    const catalogPkgNames = report.entries
      .filter(e => e.source === 'package.json')
      .map(e => e.id)
      .toSorted()

    expect(catalogPkgNames).toEqual(pkgScriptNames)
    expect(report.packageScriptCount).toBe(pkgScriptNames.length)
    expect(report.standaloneScriptCount).toBeGreaterThan(0)
    expect(report.entries.some(e => e.id === 'scripts/bot/gate.mts')).toBe(true)

    // Verify all newly wired Wave A + Wave B scripts are present.
    for (const expected of [
      'check:codify',
      'scripts',
      'vowen:plan',
      'vowen:sync',
      'npm:approve',
      'npm:staged',
      'publish:npm:minor',
      'publish:npm:major',
      'release:github',
      'setup:hooks',
    ]) {
      expect(catalogPkgNames).toContain(expected)
    }

    // Shared multi-subcommand scripts retain per-script category, description, and JSON support.
    const byId = new Map(report.entries.map(e => [e.id, e]))
    expect(byId.get('lint')?.category).toBe('check')
    expect(byId.get('lint')?.description).toContain('oxlint')
    expect(byId.get('test')?.category).toBe('test')
    expect(byId.get('check:publish')?.category).toBe('release')
    expect(byId.get('check:release')?.category).toBe('release')
    expect(byId.get('publish:npm:minor')?.description).toContain('minor')
    expect(byId.get('publish:npm:major')?.description).toContain('major')
    expect(byId.get('metal:ab')?.description).toContain('review')
    expect(byId.get('metal:publish')?.description).toContain('guest.pin')
    for (const jsonId of [
      'lint',
      'format:check',
      'check',
      'check:publish',
      'check:release',
      'typecheck',
      'typecheck:scripts',
      'vowen:plan',
      'vowen:sync',
      'setup:hooks',
      'update',
    ]) {
      expect(byId.get(jsonId)?.supportsJson, `${jsonId} supportsJson`).toBe(
        true,
      )
    }
  })

  it('classifies mutating vs read-only scripts strictly via explicit SCRIPT_META.mutates', () => {
    const report = buildScriptCatalog(REPO_ROOT)
    const byId = new Map(report.entries.map(e => [e.id, e]))

    for (const mutatingId of [
      'update',
      'vowen:sync',
      'codify:new',
      'build:sea',
      'coverage:badge',
      'fix',
      'format',
      'lint:fix',
      'setup:hooks',
      'publish:npm',
      'publish:brew',
      'release:github',
      'metal:publish',
      'bot:e2e',
    ]) {
      expect(
        isMutatingContractEntry(byId.get(mutatingId)!),
        `${mutatingId} should be mutating`,
      ).toBe(true)
    }
    for (const readOnlyId of [
      'check',
      'check:codify',
      'lint',
      'format:check',
      'vowen:plan',
      'release:status',
      'npm:staged',
      'metal:audit',
    ]) {
      expect(
        isMutatingContractEntry(byId.get(readOnlyId)!),
        `${readOnlyId} should be read-only`,
      ).toBe(false)
    }
  })

  it('passes full catalog integrity verification on the live repository', () => {
    expect(verifyCatalogIntegrity(REPO_ROOT)).toEqual([])
    const agentsMd = readFileSync(path.join(REPO_ROOT, 'AGENTS.md'), 'utf8')
    expect(agentsMd).toContain(AGENTS_CATALOG_START)
    expect(agentsMd).toContain(AGENTS_CATALOG_END)
    expect(agentsMd).toContain('`pnpm run check:codify`')
    expect(agentsMd).toContain('`pnpm run scripts`')
    expect(agentsMd).toContain('### Intent → Recipe')
  })

  it('routes high-level intents deterministically to validated recipes and rejects stale recipes', () => {
    const recipes = loadScriptRecipes(REPO_ROOT)
    expect(recipes.length).toBeGreaterThanOrEqual(8)

    const cases: ReadonlyArray<readonly [string, string]> = [
      ['cut release', 'cut-release'],
      ['finish release after 2fa', 'finish-release-after-2fa'],
      ['push and watch ci', 'push-and-watch-ci'],
      ['verify bot live', 'verify-bot-live'],
      ['update metal weights', 'update-metal-weights'],
      ['sync vowen', 'sync-vowen'],
    ]
    for (const [intent, expectedId] of cases) {
      const matched = findScriptRecipes(recipes, intent)
      expect(matched[0]?.recipe.id, `intent "${intent}"`).toBe(expectedId)
      expect(matched[0]!.recipe.steps.length).toBeGreaterThan(0)
    }

    // CLI --find --json surfaces both recipes and matches.
    const cliFind = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/catalog.mts'),
        '--find',
        'finish release after 2fa',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(cliFind.status).toBe(0)
    const cliPayload = JSON.parse(cliFind.stdout) as {
      recipeCount: number
      recipes: Array<{ id: string; steps: Array<{ command: string }> }>
    }
    expect(cliPayload.recipeCount).toBeGreaterThan(0)
    expect(cliPayload.recipes[0]?.id).toBe('finish-release-after-2fa')
    expect(cliPayload.recipes[0]?.steps.map(s => s.command)).toContain(
      'pnpm run npm:approve',
    )

    // Invalid recipe scriptId or mismatched command is rejected by catalog-sync.
    const dir = makeTempRepo()
    writeFixtureFile(
      dir,
      'package.json',
      JSON.stringify({
        name: 'fixture',
        version: '1.0.0',
        scripts: { ok: 'node scripts/ok.mts' },
      }),
    )
    writeFixtureFile(
      dir,
      'scripts/ok.mts',
      "export const SCRIPT_META = { describe: 'Works.', mutates: false }\n",
    )
    writeFixtureFile(dir, 'AGENTS.md', '# Fixture\n')
    writeFixtureFile(
      dir,
      SCRIPT_RECIPES_PATH,
      JSON.stringify({
        schemaVersion: 1,
        recipes: [
          {
            id: 'broken',
            title: 'Broken',
            description: 'Bad step',
            intents: ['broken'],
            steps: [
              {
                scriptId: 'nonexistent',
                command: 'pnpm run nonexistent',
                note: 'bad',
              },
              { scriptId: 'ok', command: 'pnpm run wrong', note: 'mismatch' },
            ],
          },
        ],
      }),
    )
    const errs = verifyCatalogIntegrity(dir)
    expect(errs.some(e => e.includes('unknown scriptId "nonexistent"'))).toBe(
      true,
    )
    expect(
      errs.some(e => e.includes('does not start with "pnpm run ok"')),
    ).toBe(true)
  })

  it('enforces first-class --json and --dry-run --json contracts across commands.mts, vowen.mts, setup-hooks.mts, and brew.mts', () => {
    const commandsScript = path.join(
      REPO_ROOT,
      '.vowen/scripts/repository/commands.mts',
    )
    for (const [task, extraArgs, expectedVerdict] of [
      ['check:publish', ['--json'], 'pass'],
      ['check:release', ['--json'], 'pass'],
      ['format:check', ['--json', 'scripts/setup-hooks.mts'], 'pass'],
      ['lint', ['--json', 'scripts/setup-hooks.mts'], 'pass'],
      ['fix', ['--dry-run', '--json'], 'dry-run'],
      ['format', ['--dry-run', '--json'], 'dry-run'],
      ['lint:fix', ['--dry-run', '--json'], 'dry-run'],
    ] as const) {
      const res = spawnSync(
        process.execPath,
        [commandsScript, task, ...extraArgs],
        { cwd: REPO_ROOT, encoding: 'utf8' },
      )
      expect(res.status, `${task} stderr: ${res.stderr}`).toBe(0)
      const parsed = JSON.parse(res.stdout) as {
        ok: boolean
        task: string
        verdict: string
        errors: unknown[]
      }
      expect(parsed.ok).toBe(true)
      expect(parsed.task).toBe(task)
      expect(parsed.verdict).toBe(expectedVerdict)
      expect(parsed.errors).toEqual([])
    }

    // vowen:sync --dry-run --json returns structured dry-run payload.
    const vowenRes = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/vowen.mts'),
        'inline',
        'repository/commands',
        '--apply',
        '--dry-run',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(vowenRes.status).toBe(0)
    expect(JSON.parse(vowenRes.stdout)).toMatchObject({
      ok: true,
      verdict: 'dry-run',
      dryRun: true,
    })

    // setup-hooks.mts configures a temp git repo and emits structured JSON.
    const hookDir = makeTempRepo()
    spawnSync('git', ['init', '-q'], { cwd: hookDir })
    writeFixtureFile(hookDir, '.git-hooks/pre-commit', '#!/usr/bin/env bash\n')
    const hookRes = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/setup-hooks.mts'),
        '--root',
        hookDir,
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(hookRes.status).toBe(0)
    expect(JSON.parse(hookRes.stdout)).toMatchObject({
      ok: true,
      verdict: 'configured',
      hooksPath: '.git-hooks',
      errors: [],
    })

    // brew.mts setup subcommand delegates to the installed ./setup-brew.mts helper and fails gracefully with structured JSON on invalid args.
    expect(
      existsSync(path.join(REPO_ROOT, '.vowen/scripts/publish/setup-brew.mts')),
    ).toBe(true)
    const brewSetup = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, '.vowen/scripts/publish/brew.mts'),
        'setup',
        '--mode',
        'invalid',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(brewSetup.status).toBe(1)
    const brewErr = JSON.parse(brewSetup.stdout) as {
      ok: boolean
      error: string
    }
    expect(brewErr.ok).toBe(false)
    expect(brewErr.error).toContain('--mode')
  }, 15_000)

  it('ranks intent queries accurately and handles empty/unmatched queries', () => {
    const { entries } = buildScriptCatalog(REPO_ROOT)
    expect(findCatalogEntries(entries, '')).toEqual([])
    expect(findCatalogEntries(entries, '   ')).toEqual([])
    expect(findCatalogEntries(entries, 'zzzz-nonexistent-intent')).toEqual([])

    const codifyMatches = findCatalogEntries(entries, 'weight pin codify')
    expect(codifyMatches[0]?.entry.id).toBe('check:codify')

    const lawAliasMatches = findCatalogEntries(entries, 'weight pin law')
    expect(lawAliasMatches[0]?.entry.id).toBe('check:codify')

    const vowenMatches = findCatalogEntries(entries, 'vowen sync')
    expect(vowenMatches[0]?.entry.id).toBe('vowen:sync')

    const stagedMatches = findCatalogEntries(entries, 'staged npm')
    expect(stagedMatches[0]?.entry.id).toBe('npm:staged')

    const botMatches = findCatalogEntries(entries, 'bot gate rate limit')
    expect(botMatches[0]?.entry.id).toBe('scripts/bot/gate.mts')
  })

  it('extracts static SCRIPT_META and node script targets cleanly', () => {
    expect(
      extractNodeScriptTarget('node scripts/check/codify.mts --json'),
    ).toBe('scripts/check/codify.mts')
    expect(extractNodeScriptTarget('pnpm exec tsc --noEmit')).toBeUndefined()

    const parsed = extractStaticScriptMeta(`
      export const SCRIPT_META: ScriptMeta = {
        describe: 'Check all {codify} and } braces.',
        // comment with } brace
        help: [
          'Usage: pnpm run check:codify',
          '  --json  Emit JSON',
        ].join('\\n'),
        category: 'check',
        tags: ['codify', 'pins'],
        json: 'native',
      }
    `)
    expect(parsed).toEqual({
      describe: 'Check all {codify} and } braces.',
      help: 'Usage: pnpm run check:codify\n  --json  Emit JSON',
      category: 'check',
      tags: ['codify', 'pins'],
      npmScript: undefined,
      json: 'native',
    })

    // Live scripts using [...].join('\n') help blocks expose usage in the catalog.
    const live = buildScriptCatalog(REPO_ROOT)
    const codifyEntry = live.entries.find(e => e.id === 'check:codify')
    const catalogEntry = live.entries.find(e => e.id === 'scripts')
    expect(codifyEntry?.usage).toContain('Usage: pnpm run check:codify')
    expect(catalogEntry?.usage).toContain('Usage: pnpm run scripts')
  })

  it('detects missing targets, forwarding aliases, missing SCRIPT_META, and stale AGENTS.md on fixture repos', () => {
    const dir = makeTempRepo()
    writeFixtureFile(
      dir,
      'package.json',
      JSON.stringify({
        name: 'fixture',
        version: '1.0.0',
        scripts: {
          ok: 'node scripts/ok.mts',
          missing: 'node scripts/does-not-exist.mts',
          undocumented: 'node scripts/undocumented.mts',
          aliasBad: 'pnpm run ok',
        },
      }),
    )
    writeFixtureFile(
      dir,
      'scripts/ok.mts',
      "export const SCRIPT_META = { describe: 'Works fine.', help: 'Usage: ok' }\n",
    )
    writeFixtureFile(dir, 'scripts/undocumented.mts', 'console.log(1)\n')
    writeFixtureFile(dir, 'AGENTS.md', '# Fixture\n')

    const initialErrors = verifyCatalogIntegrity(dir)
    expect(initialErrors.some(e => e.includes('aliasBad'))).toBe(true)
    expect(initialErrors.some(e => e.includes('does-not-exist.mts'))).toBe(true)
    expect(
      initialErrors.some(e => e.includes('missing SCRIPT_META.describe')),
    ).toBe(true)
    expect(
      initialErrors.some(e => e.includes('missing generated scripts catalog')),
    ).toBe(true)
    expect(
      initialErrors.some(e => e.includes('.config/scripts-catalog.md')),
    ).toBe(true)

    // Fix package.json and sync docs -> zero errors.
    writeFixtureFile(
      dir,
      'package.json',
      JSON.stringify({
        name: 'fixture',
        version: '1.0.0',
        scripts: { ok: 'node scripts/ok.mts' },
      }),
    )
    syncCatalogDocs(dir)
    expect(verifyCatalogIntegrity(dir)).toEqual([])

    // Corrupt AGENTS.md lookup block -> drift detected.
    const agents = readFileSync(path.join(dir, 'AGENTS.md'), 'utf8')
    const stale = spliceAgentsCatalog(agents, renderAgentsCatalogTable([]))
    writeFileSync(path.join(dir, 'AGENTS.md'), stale, 'utf8')
    expect(
      verifyCatalogIntegrity(dir).some(e =>
        e.includes('AGENTS.md scripts lookup table is out of sync'),
      ),
    ).toBe(true)
  })

  it('spawns catalog.mts, codify.mts, vowen.mts, and setup-actions.mts CLI entrypoints cleanly', () => {
    for (const rel of [
      'scripts/catalog.mts',
      'scripts/check/codify.mts',
      'scripts/vowen.mts',
      'scripts/setup-actions.mts',
    ]) {
      const res = spawnSync(
        process.execPath,
        [path.join(REPO_ROOT, rel), '--describe', '--json'],
        { cwd: REPO_ROOT, encoding: 'utf8' },
      )
      expect(res.status, `${rel} stderr: ${res.stderr}`).toBe(0)
      const parsed = JSON.parse(res.stdout) as {
        name: string
        version: string
        description: string
      }
      expect(parsed.name).toBe(path.basename(rel))
      expect(parsed.version).toBe(packageJson.version)
      expect(parsed.description.length).toBeGreaterThan(10)
    }

    const findRes = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/catalog.mts'),
        '--find',
        'codify',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(findRes.status).toBe(0)
    const found = JSON.parse(findRes.stdout) as {
      count: number
      matches: Array<{ id: string }>
    }
    expect(found.count).toBeGreaterThan(0)
    expect(found.matches[0]?.id).toBe('check:codify')

    const checkDocsRes = spawnSync(
      process.execPath,
      [path.join(REPO_ROOT, 'scripts/catalog.mts'), '--check-docs', '--json'],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(checkDocsRes.status).toBe(0)
    expect(JSON.parse(checkDocsRes.stdout)).toEqual({ ok: true, errors: [] })

    const jsonAllRes = spawnSync(
      process.execPath,
      [path.join(REPO_ROOT, 'scripts/catalog.mts'), '--all', '--json'],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(jsonAllRes.status).toBe(0)
    const allPayload = JSON.parse(jsonAllRes.stdout) as {
      schemaVersion: number
      packageScriptCount: number
      standaloneScriptCount: number
      entries: Array<{ source: string }>
    }
    expect(allPayload.schemaVersion).toBe(2)
    expect(allPayload.standaloneScriptCount).toBeGreaterThan(30)
    expect(allPayload.entries.some(e => e.source === 'standalone')).toBe(true)

    const jsonNpmRes = spawnSync(
      process.execPath,
      [path.join(REPO_ROOT, 'scripts/catalog.mts'), '--json'],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(jsonNpmRes.status).toBe(0)
    const npmPayload = JSON.parse(jsonNpmRes.stdout) as {
      schemaVersion: number
      entries: Array<{ source: string }>
    }
    expect(npmPayload.schemaVersion).toBe(2)
    expect(npmPayload.entries.every(e => e.source === 'package.json')).toBe(
      true,
    )
  })

  it('handles pnpm "--" separators and structured --json error envelopes across setup, vowen, badge, and commands wrappers', () => {
    // 1. setup-hooks.mts invoked the exact way `pnpm run setup:hooks -- --dry-run --json` calls it.
    const hooksRes = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/setup-hooks.mts'),
        '--hooks-path',
        '.git-hooks',
        '--',
        '--dry-run',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(hooksRes.status, hooksRes.stderr).toBe(0)
    const hooksJson = JSON.parse(hooksRes.stdout) as {
      ok: boolean
      verdict: string
      hooksPath: string
    }
    expect(hooksJson.ok).toBe(true)
    expect(hooksJson.verdict).toBe('dry-run')
    expect(hooksJson.hooksPath).toBe('.git-hooks')

    // 2. vowen.mts invoked the exact way `pnpm run vowen:sync -- --dry-run --json` calls it -> no stray '--'.
    const vowenRes = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, 'scripts/vowen.mts'),
        'inline',
        'repository/commands',
        '--apply',
        '--',
        '--dry-run',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(vowenRes.status, vowenRes.stderr).toBe(0)
    const vowenJson = JSON.parse(vowenRes.stdout) as {
      ok: boolean
      plannedCommand: string[]
    }
    expect(vowenJson.ok).toBe(true)
    expect(vowenJson.plannedCommand).not.toContain('--')

    // 3. coverage/badge.mts --json failure emits valid JSON instead of uncaught stack trace.
    const badgeFail = spawnSync(
      process.execPath,
      [
        path.join(REPO_ROOT, '.vowen/scripts/coverage/badge.mts'),
        '--',
        '/nonexistent-coverage-summary.json',
        '--json',
      ],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(badgeFail.status).toBe(1)
    const badgeJson = JSON.parse(badgeFail.stdout) as {
      ok: boolean
      verdict: string
      errors: string[]
    }
    expect(badgeJson.ok).toBe(false)
    expect(badgeJson.verdict).toBe('fail')
    expect(badgeJson.errors.length).toBeGreaterThan(0)

    // 4. setup-actions.mts -- --json failure emits valid JSON error envelope.
    const actionsFail = spawnSync(
      process.execPath,
      [path.join(REPO_ROOT, 'scripts/setup-actions.mts'), '--', '--json'],
      { cwd: REPO_ROOT, encoding: 'utf8' },
    )
    expect(actionsFail.status).toBe(1)
    const actionsJson = JSON.parse(actionsFail.stdout) as {
      ok: boolean
      verdict: string
      errors: string[]
    }
    expect(actionsJson.ok).toBe(false)
    expect(actionsJson.verdict).toBe('error')
    expect(actionsJson.errors.length).toBeGreaterThan(0)

    // 5. commands.mts update --json captures child stdio (pure JSON) and core tasks strip pnpm '--'.
    const dir = makeTempRepo()
    writeFixtureFile(
      dir,
      'package.json',
      JSON.stringify({ name: 'cmd-fixture', version: '1.0.0' }),
    )
    writeFixtureFile(
      dir,
      'check-args.mjs',
      'const a = process.argv.slice(2); if (a.includes("--") || !a.includes("--pretty")) process.exit(1)\n',
    )
    writeFixtureFile(
      dir,
      '.config/repository-commands.json',
      JSON.stringify({
        tasks: {
          typecheck: [['node', 'check-args.mjs']],
        },
        updateStages: [
          {
            name: 'stage1',
            gate: [['node', '-e', 'console.log("GATE_CHILD_STDOUT")']],
            apply: [['node', '-e', 'console.log("APPLY_CHILD_STDOUT")']],
            verify: [['node', '-e', 'console.log("VERIFY_CHILD_STDOUT")']],
          },
        ],
      }),
    )
    const commandsScript = path.join(
      REPO_ROOT,
      '.vowen/scripts/repository/commands.mts',
    )
    const updateRes = spawnSync(
      process.execPath,
      [commandsScript, 'update', '--json'],
      { cwd: dir, encoding: 'utf8' },
    )
    expect(updateRes.status, updateRes.stderr).toBe(0)
    const updateJson = JSON.parse(updateRes.stdout) as {
      ok: boolean
      task: string
      verdict: string
      stages: string[]
      errors: string[]
    }
    expect(updateJson.ok).toBe(true)
    expect(updateJson.task).toBe('update')
    expect(updateJson.verdict).toBe('pass')
    expect(updateJson.stages).toEqual(['stage1'])
    expect(updateJson.errors).toEqual([])

    const typecheckRes = spawnSync(
      process.execPath,
      [commandsScript, 'typecheck', '--', '--pretty', 'false'],
      { cwd: dir, encoding: 'utf8' },
    )
    expect(typecheckRes.status, typecheckRes.stderr).toBe(0)

    for (const readOnlyTask of [
      'check:publish',
      'check:release',
      'coverage',
      'typecheck',
    ] as const) {
      const dryReject = spawnSync(
        process.execPath,
        [commandsScript, readOnlyTask, '--dry-run', '--json'],
        { cwd: dir, encoding: 'utf8' },
      )
      expect(dryReject.status, `${readOnlyTask} should reject --dry-run`).toBe(
        1,
      )
      const parsedReject = JSON.parse(dryReject.stdout) as {
        ok: boolean
        verdict: string
        errors: string[]
      }
      expect(parsedReject.ok).toBe(false)
      expect(parsedReject.verdict).toBe('error')
      expect(parsedReject.errors[0]).toContain('read-only')
    }
  })
})
