import { spawnSync } from 'node:child_process'
import {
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
  renderAgentsCatalogTable,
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
    expect(byId.get('lint')?.supportsJson).toBe(false)
    expect(byId.get('lint')?.description).toContain('oxlint')
    expect(byId.get('test')?.category).toBe('test')
    expect(byId.get('check:publish')?.category).toBe('release')
    expect(byId.get('check:release')?.category).toBe('release')
    expect(byId.get('update')?.supportsJson).toBe(true)
    expect(byId.get('publish:npm:minor')?.description).toContain('minor')
    expect(byId.get('publish:npm:major')?.description).toContain('major')
    expect(byId.get('metal:ab')?.description).toContain('review')
    expect(byId.get('metal:publish')?.description).toContain('guest.pin')
  })

  it('passes full catalog integrity verification on the live repository', () => {
    expect(verifyCatalogIntegrity(REPO_ROOT)).toEqual([])
    const agentsMd = readFileSync(path.join(REPO_ROOT, 'AGENTS.md'), 'utf8')
    expect(agentsMd).toContain(AGENTS_CATALOG_START)
    expect(agentsMd).toContain(AGENTS_CATALOG_END)
    expect(agentsMd).toContain('`pnpm run check:codify`')
    expect(agentsMd).toContain('`pnpm run scripts`')
  })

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
})
