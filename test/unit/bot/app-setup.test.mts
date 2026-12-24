import { execFileSync } from 'node:child_process'
import { generateKeyPairSync } from 'node:crypto'
import path from 'node:path'

import { describe, expect, it, vi } from 'vitest'

import {
  buildAppRegistrationUrl,
  buildAppSettingsBaseUrl,
  buildBotSetupPlan,
  isGitHubAuthPromptUrl,
  parseBotCliArgs,
  parseEnvPrefix,
  parseRepoSlug,
  provisionBotApp,
  resolveBrowseBin,
  signAppJwt,
  slugifyAppName,
  verifyAppInstallationAndPermissions,
  verifyInstallationFormData,
  verifyMintedInstallationPermissions,
  verifyRegistrationFormData,
} from '../../../scripts/bot/app-setup.mts'
import type { BotSetupDeps } from '../../../scripts/bot/app-setup.mts'
import { main as checkMain } from '../../../scripts/bot/check.mts'
import { main as prMain } from '../../../scripts/bot/pr.mts'
import { main as releaseMain } from '../../../scripts/bot/release.mts'

const { privateKey: TEST_PEM } = generateKeyPairSync('rsa', {
  modulusLength: 2048,
  privateKeyEncoding: { type: 'pkcs1', format: 'pem' },
  publicKeyEncoding: { type: 'pkcs1', format: 'pem' },
})

describe('bot app setup pure helpers', () => {
  it('builds least-privilege registration URLs for check, pr, and release roles', () => {
    const checkUrl = new URL(
      buildAppRegistrationUrl({
        owner: 'aiahpkg',
        repo: 'aiahpkg/aiah',
        role: 'check',
        organization: true,
      }),
    )
    expect(checkUrl.origin + checkUrl.pathname).toBe(
      'https://github.com/organizations/aiahpkg/settings/apps/new',
    )
    expect(checkUrl.searchParams.get('name')).toBe('aiahpkg-check-bot')
    expect(checkUrl.searchParams.get('url')).toBe(
      'https://github.com/aiahpkg/aiah',
    )
    expect(checkUrl.searchParams.get('public')).toBe('false')
    expect(checkUrl.searchParams.get('webhook_active')).toBe('false')
    expect(checkUrl.searchParams.get('administration')).toBe('read')
    expect(checkUrl.searchParams.get('actions_variables')).toBe('read')
    expect(checkUrl.searchParams.get('contents')).toBeNull()
    expect(checkUrl.searchParams.get('pull_requests')).toBeNull()

    const prUrl = new URL(
      buildAppRegistrationUrl({
        owner: 'sample',
        repo: 'sample/tools',
        role: 'pr',
        organization: false,
      }),
    )
    expect(prUrl.origin + prUrl.pathname).toBe(
      'https://github.com/settings/apps/new',
    )
    expect(prUrl.searchParams.get('contents')).toBe('write')
    expect(prUrl.searchParams.get('pull_requests')).toBe('write')
    expect(prUrl.searchParams.get('administration')).toBeNull()

    const releaseUrl = new URL(
      buildAppRegistrationUrl({
        owner: 'sample',
        repo: 'sample/tools',
        role: 'release',
        organization: false,
      }),
    )
    expect(releaseUrl.searchParams.get('contents')).toBe('write')
    expect(releaseUrl.searchParams.get('pull_requests')).toBeNull()
  })

  it('validates repo slugs, env prefixes, app name length, and CLI flags', () => {
    expect(parseRepoSlug('aiahpkg/aiah')).toEqual({
      owner: 'aiahpkg',
      repoName: 'aiah',
    })
    expect(() => parseRepoSlug('bad-repo')).toThrow('Invalid repository slug')
    expect(parseEnvPrefix('AIAH')).toBe('AIAH')
    expect(() => parseEnvPrefix('aiah')).toThrow('Invalid env prefix')
    expect(() =>
      buildAppRegistrationUrl({
        owner: 'aiahpkg',
        repo: 'aiahpkg/aiah',
        role: 'check',
        organization: true,
        appName: 'x'.repeat(35),
      }),
    ).toThrow('1–34 characters')
    expect(() =>
      parseBotCliArgs('check', ['--organization', '--personal'], {
        defaultRepo: 'aiahpkg/aiah',
        defaultPrefix: 'AIAH',
        defaultOrganization: true,
        groupName: 'Aiah Check Bot',
      }),
    ).toThrow('Cannot pass both')
    expect(() =>
      parseBotCliArgs('check', ['--tab', 'abc'], {
        defaultRepo: 'aiahpkg/aiah',
        defaultPrefix: 'AIAH',
        defaultOrganization: true,
        groupName: 'Aiah Check Bot',
      }),
    ).toThrow('Invalid --tab ID')
    expect(() => signAppJwt('not-a-number', TEST_PEM)).toThrow(
      'Expected numeric GitHub App ID',
    )
  })

  it('detects GitHub auth/sudo URLs and resolves browse binary precedence', () => {
    expect(isGitHubAuthPromptUrl('https://github.com/login')).toBe(true)
    expect(
      isGitHubAuthPromptUrl('https://github.com/sessions/two-factor'),
    ).toBe(true)
    expect(isGitHubAuthPromptUrl('https://github.com/settings/sudo')).toBe(true)
    expect(isGitHubAuthPromptUrl('https://github.com/sudo')).toBe(true)
    expect(
      isGitHubAuthPromptUrl(
        'https://github.com/organizations/aiahpkg/settings/apps/new',
      ),
    ).toBe(false)

    expect(resolveBrowseBin('/custom/browse', () => false, '/home/u', {})).toBe(
      '/custom/browse',
    )
    expect(
      resolveBrowseBin(undefined, () => false, '/home/u', {
        OPENCODE_BROWSE_BIN: '/env/browse',
      }),
    ).toBe('/env/browse')
    expect(
      resolveBrowseBin(
        undefined,
        p => p === '/home/u/.local/bin/browse',
        '/home/u',
        {},
      ),
    ).toBe('/home/u/.local/bin/browse')
    expect(resolveBrowseBin(undefined, () => false, '/home/u', {})).toBe(
      'browse',
    )
    expect(buildAppSettingsBaseUrl('aiahpkg', true)).toBe(
      'https://github.com/organizations/aiahpkg/settings/apps',
    )
    expect(buildAppSettingsBaseUrl('jdalton', false)).toBe(
      'https://github.com/settings/apps',
    )
  })

  it('verifies Create GitHub App FormData and blocks extra write permissions on check-bot', () => {
    const validCheckEntries: Array<[string, string]> = [
      ['integration[name]', 'aiahpkg-check-bot'],
      ['integration[url]', 'https://github.com/aiahpkg/aiah'],
      ['integration[hook_attributes][active]', '0'],
      ['integration[visibility]', 'private_visibility'],
      ['integration[default_permissions][administration]', 'read'],
      ['integration[default_permissions][actions_variables]', 'read'],
      ['integration[default_permissions][metadata]', 'read'],
    ]
    expect(
      verifyRegistrationFormData(validCheckEntries, {
        appName: 'aiahpkg-check-bot',
        repo: 'aiahpkg/aiah',
        role: 'check',
      }),
    ).toEqual({ ok: true, errors: [] })

    const escalatedCheckEntries: Array<[string, string]> = [
      ...validCheckEntries,
      ['integration[default_permissions][contents]', 'write'],
    ]
    const bad = verifyRegistrationFormData(escalatedCheckEntries, {
      appName: 'aiahpkg-check-bot',
      repo: 'aiahpkg/aiah',
      role: 'check',
    })
    expect(bad.ok).toBe(false)
    expect(bad.errors.join(' ')).toContain('Permission mismatch')

    // GitHub's disabled metadata select may be omitted from FormData; accept
    // when omitted while still rejecting metadata=write.
    const withoutDisabledMetadata = validCheckEntries.filter(
      ([k]) => k !== 'integration[default_permissions][metadata]',
    )
    expect(
      verifyRegistrationFormData(withoutDisabledMetadata, {
        appName: 'aiahpkg-check-bot',
        repo: 'aiahpkg/aiah',
        role: 'check',
      }),
    ).toEqual({ ok: true, errors: [] })

    expect(
      verifyRegistrationFormData(
        [
          ...withoutDisabledMetadata,
          ['integration[default_permissions][metadata]', 'write'],
        ],
        {
          appName: 'aiahpkg-check-bot',
          repo: 'aiahpkg/aiah',
          role: 'check',
        },
      ).ok,
    ).toBe(false)
  })

  it('verifies installation FormData and minted token permissions strictly', () => {
    expect(
      verifyInstallationFormData(
        [
          ['install_target', 'selected'],
          ['repository_ids[]', '1463264974'],
        ],
        1_463_264_974,
      ),
    ).toEqual({ ok: true, errors: [] })

    expect(
      verifyInstallationFormData(
        [
          ['install_target', 'all'],
          ['repository_ids[]', '1463264974'],
        ],
        1_463_264_974,
      ).ok,
    ).toBe(false)

    expect(
      verifyMintedInstallationPermissions(
        {
          actions_variables: 'read',
          administration: 'read',
          metadata: 'read',
        },
        'check',
      ).ok,
    ).toBe(true)

    expect(
      verifyMintedInstallationPermissions(
        {
          actions_variables: 'read',
          administration: 'write',
          metadata: 'read',
        },
        'check',
      ).ok,
    ).toBe(false)
  })
})

describe('provisionBotApp end-to-end orchestration', () => {
  it('returns deterministic dry-run plan without invoking browse or gh', async () => {
    const runCommand = vi.fn()
    const result = await provisionBotApp(
      {
        role: 'check',
        repo: 'aiahpkg/aiah',
        prefix: 'AIAH',
        organization: true,
        dryRun: true,
      },
      { runCommand },
    )
    expect(result.ok).toBe(true)
    expect(result.status).toBe('dry-run')
    expect(result.appIdVariable).toBe('AIAH_CHECK_BOT_APP_ID')
    expect(result.privateKeySecret).toBe('AIAH_CHECK_BOT_PRIVATE_KEY')
    expect(result.plan.zeroWritePermissions).toBe(true)
    expect(runCommand).not.toHaveBeenCalled()
  })

  it('pauses cleanly and keeps tab open when Chrome redirects to GitHub sudo', async () => {
    const closedTabs: number[] = []
    const runCommand: NonNullable<BotSetupDeps['runCommand']> = (bin, args) => {
      if (bin === 'gh' && args[0] === 'api') {
        return JSON.stringify({
          id: 1_463_264_974,
          full_name: 'aiahpkg/aiah',
          owner: { login: 'aiahpkg', type: 'Organization', id: 363_295_828 },
        })
      }
      if (args[0] === 'status') {
        return JSON.stringify({ connected: true })
      }
      const payload = JSON.parse(args[2] ?? '{}') as Record<string, unknown>
      if (args[0] === 'navigate') {
        return JSON.stringify({ tab: 99 })
      }
      if (args[0] === 'eval' && payload.expression === 'location.href') {
        return JSON.stringify('https://github.com/settings/sudo')
      }
      if (args[0] === 'tabs') {
        closedTabs.push(...((payload.tabs as number[]) ?? []))
        return JSON.stringify({ closed: closedTabs })
      }
      return 'null'
    }

    const result = await provisionBotApp(
      {
        role: 'check',
        repo: 'aiahpkg/aiah',
        prefix: 'AIAH',
        apply: true,
        browseBin: '/Users/jdalton/.local/bin/browse',
      },
      { runCommand },
    )
    expect(result.ok).toBe(false)
    expect(result.status).toBe('auth-required')
    expect(result.tab).toBe(99)
    expect(result.url).toBe('https://github.com/settings/sudo')
    expect(result.nextStep).toContain('--apply --tab 99')
    expect(closedTabs).toEqual([])
  })

  it('registers, installs, generates PEM, verifies JWT/permissions, wires secrets, and cleans up', async () => {
    let currentUrl = 'about:blank'
    let registered = false
    let keyGenerated = false
    const ghWrites: Array<{ args: readonly string[]; hasPem: boolean }> = []
    const removedFiles: string[] = []
    const closedTabs: number[] = []
    const revokedTokens: string[] = []
    const browseCalls: Array<{
      tool: string
      payload: Record<string, unknown>
    }> = []

    function handleGh(
      args: readonly string[],
      opts?: { input?: Buffer | string | undefined },
    ): string {
      if (args[0] === 'api' && args[1] === 'repos/aiahpkg/aiah') {
        return JSON.stringify({
          id: 1_463_264_974,
          full_name: 'aiahpkg/aiah',
          owner: { login: 'aiahpkg', type: 'Organization', id: 363_295_828 },
        })
      }
      if (args[1] === 'list') {
        return '[]'
      }
      if (args[1] === 'set') {
        ghWrites.push({
          args,
          hasPem: Buffer.isBuffer(opts?.input) && opts.input.length > 0,
        })
        return ''
      }
      throw new Error(`Unexpected gh command: ${args.join(' ')}`)
    }

    function handleEval(expr: string): string {
      if (expr === 'location.href') {
        return JSON.stringify(currentUrl)
      }
      if (expr.includes('App ID:')) {
        return JSON.stringify(registered ? '6370570' : null)
      }
      if (expr.includes('new FormData(form)')) {
        return JSON.stringify([
          ['integration[name]', 'aiahpkg-check-bot'],
          ['integration[url]', 'https://github.com/aiahpkg/aiah'],
          ['integration[hook_attributes][active]', '0'],
          ['integration[visibility]', 'private_visibility'],
          ['integration[default_permissions][administration]', 'read'],
          ['integration[default_permissions][actions_variables]', 'read'],
          ['integration[default_permissions][metadata]', 'read'],
        ])
      }
      if (expr.includes('target_id')) {
        return JSON.stringify(
          'https://github.com/apps/aiahpkg-check-bot/installations/new/permissions?target_id=363295828',
        )
      }
      if (expr.includes('/apps/aiahpkg-check-bot/installations/')) {
        return 'null'
      }
      if (expr.includes('new FormData(btn.form)')) {
        return JSON.stringify([
          ['install_target', 'selected'],
          ['repository_ids[]', '1463264974'],
        ])
      }
      throw new Error(`Unexpected eval: ${expr}`)
    }

    const runCommand: NonNullable<BotSetupDeps['runCommand']> = (
      bin,
      args,
      opts,
    ) => {
      if (bin === 'gh') {
        return handleGh(args, opts)
      }
      if (args[0] === 'status') {
        return JSON.stringify({ connected: true })
      }
      const payload = JSON.parse(args[2] ?? '{}') as Record<string, unknown>
      browseCalls.push({ tool: args[0]!, payload })
      if (args[0] === 'navigate') {
        currentUrl = String(payload.url)
        return JSON.stringify({ tab: payload.tab ?? 77 })
      }
      if (args[0] === 'click') {
        if (String(payload.selector).includes('Create GitHub App')) {
          registered = true
          currentUrl =
            'https://github.com/organizations/aiahpkg/settings/apps/aiahpkg-check-bot'
        }
        if (String(payload.selector).includes('New key')) {
          keyGenerated = true
        }
        return JSON.stringify({ ok: true })
      }
      if (args[0] === 'fill' || args[0] === 'wait_for') {
        return JSON.stringify({ ok: true })
      }
      if (args[0] === 'tabs') {
        closedTabs.push(...((payload.tabs as number[]) ?? []))
        return JSON.stringify({ closed: closedTabs })
      }
      if (args[0] === 'eval') {
        return handleEval(String(payload.expression))
      }
      throw new Error(`Unexpected command: ${bin} ${args.join(' ')}`)
    }

    const fetchApi: NonNullable<BotSetupDeps['fetchApi']> = async (
      url,
      init,
    ) => {
      const apiPath = new URL(url).pathname
      if (apiPath === '/app') {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            slug: 'aiahpkg-check-bot',
            id: 6_370_570,
            owner: { login: 'aiahpkg' },
          }),
        }
      }
      if (apiPath === '/repos/aiahpkg/aiah/installation') {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            id: 196_755_694,
            repository_selection: 'selected',
          }),
        }
      }
      if (
        apiPath === '/app/installations/196755694/access_tokens' &&
        init.method === 'POST'
      ) {
        return {
          ok: true,
          status: 201,
          json: async () => ({
            token: 'ghs_ephemeral_token',
            permissions: {
              actions_variables: 'read',
              administration: 'read',
              metadata: 'read',
            },
          }),
        }
      }
      if (apiPath === '/installation/repositories') {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            total_count: 1,
            repositories: [{ full_name: 'aiahpkg/aiah' }],
          }),
        }
      }
      if (apiPath === '/installation/token' && init.method === 'DELETE') {
        revokedTokens.push(
          String((init.headers as Record<string, string>).Authorization),
        )
        return { ok: true, status: 204, json: async () => undefined }
      }
      throw new Error(`Unexpected fetch: ${init.method} ${url}`)
    }

    const result = await provisionBotApp(
      {
        role: 'check',
        repo: 'aiahpkg/aiah',
        prefix: 'AIAH',
        apply: true,
        downloadsDir: '/tmp/downloads',
        browseBin: '/Users/jdalton/.local/bin/browse',
      },
      {
        runCommand,
        fetchApi,
        sleep: async () => {},
        realpath: p => p,
        listDir: () =>
          keyGenerated ? ['aiahpkg-check-bot.2026-12-23.private-key.pem'] : [],
        isRegularFile: () => true,
        chmod: () => {},
        readFile: () => Buffer.from(TEST_PEM, 'utf8'),
        removeFile: p => {
          removedFiles.push(p)
        },
      },
    )

    expect(result.ok).toBe(true)
    expect(result.status).toBe('configured')
    expect(result.appId).toBe('6370570')
    expect(result.installationId).toBe(196_755_694)
    expect(ghWrites).toEqual([
      {
        args: [
          'secret',
          'set',
          'AIAH_CHECK_BOT_PRIVATE_KEY',
          '--repo',
          'aiahpkg/aiah',
        ],
        hasPem: true,
      },
      {
        args: [
          'variable',
          'set',
          'AIAH_CHECK_BOT_APP_ID',
          '--repo',
          'aiahpkg/aiah',
          '--body',
          '6370570',
        ],
        hasPem: false,
      },
    ])
    expect(revokedTokens).toEqual(['Bearer ghs_ephemeral_token'])
    expect(removedFiles).toEqual([
      '/tmp/downloads/aiahpkg-check-bot.2026-12-23.private-key.pem',
    ])
    expect(closedTabs).toEqual([77])
    // Ensure fresh tab avoids redundant double navigation to appSettingsUrl
    const appSettingsNavs = browseCalls.filter(
      c =>
        c.tool === 'navigate' &&
        c.payload.url ===
          'https://github.com/organizations/aiahpkg/settings/apps/aiahpkg-check-bot',
    )
    expect(appSettingsNavs).toHaveLength(1)
    // Ensure install waits for filtered repository menuitem before clicking
    const waitForRepoIdx = browseCalls.findIndex(
      c =>
        c.tool === 'wait_for' &&
        String(c.payload.selector ?? '').includes('menuitem'),
    )
    const clickRepoIdx = browseCalls.findIndex(
      c =>
        c.tool === 'click' &&
        String(c.payload.selector ?? '').includes('menuitem'),
    )
    expect(waitForRepoIdx).toBeGreaterThan(-1)
    expect(clickRepoIdx).toBeGreaterThan(waitForRepoIdx)
  })

  it('pauses with auth-required if clicking New key redirects to GitHub sudo', async () => {
    let currentUrl = 'about:blank'
    const closedTabs: number[] = []
    const handleSudoEval = (expr: string): string => {
      if (expr === 'location.href') {
        return JSON.stringify(currentUrl)
      }
      if (expr.includes('App ID:')) {
        return JSON.stringify('6370570')
      }
      if (expr.includes('/apps/aiahpkg-check-bot/installations/')) {
        return JSON.stringify(
          'https://github.com/apps/aiahpkg-check-bot/installations/196755694',
        )
      }
      return 'null'
    }
    const runCommand: NonNullable<BotSetupDeps['runCommand']> = (bin, args) => {
      if (bin === 'gh') {
        return args[0] === 'api'
          ? JSON.stringify({
              id: 1_463_264_974,
              full_name: 'aiahpkg/aiah',
              owner: {
                login: 'aiahpkg',
                type: 'Organization',
                id: 363_295_828,
              },
            })
          : '[]'
      }
      if (args[0] === 'status') {
        return JSON.stringify({ connected: true })
      }
      const payload = JSON.parse(args[2] ?? '{}') as Record<string, unknown>
      if (args[0] === 'navigate') {
        currentUrl = String(payload.url)
        return JSON.stringify({ tab: payload.tab ?? 88 })
      }
      if (args[0] === 'click' && String(payload.selector).includes('New key')) {
        currentUrl = 'https://github.com/sudo'
        return JSON.stringify({ ok: true })
      }
      if (args[0] === 'eval') {
        return handleSudoEval(String(payload.expression))
      }
      if (args[0] === 'tabs') {
        closedTabs.push(...((payload.tabs as number[]) ?? []))
      }
      return 'null'
    }

    const result = await provisionBotApp(
      {
        role: 'check',
        repo: 'aiahpkg/aiah',
        prefix: 'AIAH',
        apply: true,
        downloadsDir: '/tmp/downloads',
        browseBin: '/Users/jdalton/.local/bin/browse',
      },
      {
        runCommand,
        realpath: p => p,
        listDir: () => [],
        sleep: async () => {
          throw new Error('Should not sleep after sudo redirect')
        },
      },
    )
    expect(result.ok).toBe(false)
    expect(result.status).toBe('auth-required')
    expect(result.url).toBe('https://github.com/sudo')
    expect(closedTabs).toEqual([])
  })

  it('records skipped credential wiring when --apply --skip-key runs on an unconfigured repo', async () => {
    let currentUrl = 'about:blank'
    const runCommand: NonNullable<BotSetupDeps['runCommand']> = (bin, args) => {
      if (bin === 'gh' && args[0] === 'api') {
        return JSON.stringify({
          id: 1_463_264_974,
          full_name: 'aiahpkg/aiah',
          owner: { login: 'aiahpkg', type: 'Organization', id: 363_295_828 },
        })
      }
      if (bin === 'gh' && args[1] === 'list') {
        return '[]'
      }
      if (args[0] === 'status') {
        return JSON.stringify({ connected: true })
      }
      const payload = JSON.parse(args[2] ?? '{}') as Record<string, unknown>
      if (args[0] === 'navigate') {
        currentUrl = String(payload.url)
        return JSON.stringify({ tab: payload.tab ?? 55 })
      }
      if (args[0] === 'eval') {
        const expr = String(payload.expression)
        if (expr === 'location.href') {
          return JSON.stringify(currentUrl)
        }
        if (expr.includes('App ID:')) {
          return JSON.stringify('6370570')
        }
      }
      return JSON.stringify({ ok: true })
    }

    const result = await provisionBotApp(
      {
        role: 'check',
        repo: 'aiahpkg/aiah',
        prefix: 'AIAH',
        apply: true,
        skipInstall: true,
        skipKey: true,
        browseBin: '/Users/jdalton/.local/bin/browse',
      },
      { runCommand },
    )
    expect(result.ok).toBe(true)
    expect(
      result.actions.some(a =>
        a.includes('Skipped key generation and credential wiring (--skip-key)'),
      ),
    ).toBe(true)
  })

  it('always revokes minted installation token even when permission verification fails', async () => {
    let revoked = false
    await expect(
      verifyAppInstallationAndPermissions(
        {
          repo: 'aiahpkg/aiah',
          role: 'check',
          appSlug: 'aiahpkg-check-bot',
          appId: '6370570',
          pem: TEST_PEM,
        },
        {
          fetchApi: async (url, init) => {
            const apiPath = new URL(url).pathname
            if (apiPath === '/app') {
              return {
                ok: true,
                status: 200,
                json: async () => ({
                  slug: 'aiahpkg-check-bot',
                  id: 6_370_570,
                  owner: { login: 'aiahpkg' },
                }),
              }
            }
            if (apiPath === '/repos/aiahpkg/aiah/installation') {
              return {
                ok: true,
                status: 200,
                json: async () => ({
                  id: 196_755_694,
                  repository_selection: 'selected',
                }),
              }
            }
            if (apiPath === '/app/installations/196755694/access_tokens') {
              return {
                ok: true,
                status: 201,
                json: async () => ({
                  token: 'ghs_bad',
                  permissions: { contents: 'write', metadata: 'read' },
                }),
              }
            }
            if (apiPath === '/installation/repositories') {
              return {
                ok: true,
                status: 200,
                json: async () => ({
                  total_count: 1,
                  repositories: [{ full_name: 'aiahpkg/aiah' }],
                }),
              }
            }
            if (apiPath === '/installation/token' && init.method === 'DELETE') {
              revoked = true
              return { ok: true, status: 204, json: async () => undefined }
            }
            throw new Error(`Unexpected ${url}`)
          },
        },
      ),
    ).rejects.toThrow('do not match expected check-bot permissions')
    expect(revoked).toBe(true)
  })
})

describe('per-role bot CLI entrypoints (check, pr, release)', () => {
  it('supports in-process main() dry-run JSON for all three roles', async () => {
    const log = vi.spyOn(console, 'log').mockImplementation(() => {})
    try {
      expect(await checkMain(['--dry-run', '--json'])).toBe(0)
      expect(await prMain(['--dry-run', '--json'])).toBe(0)
      expect(await releaseMain(['--dry-run', '--json'])).toBe(0)

      const outputs = log.mock.calls.map(([line]) => JSON.parse(String(line)))
      expect(outputs[0].appIdVariable).toBe('AIAH_CHECK_BOT_APP_ID')
      expect(outputs[0].plan.zeroWritePermissions).toBe(true)
      expect(outputs[1].appIdVariable).toBe('AIAH_PR_BOT_APP_ID')
      expect(outputs[1].plan.installationPermissions).toEqual({
        contents: 'write',
        metadata: 'read',
        pull_requests: 'write',
      })
      expect(outputs[2].appIdVariable).toBe('AIAH_RELEASE_BOT_APP_ID')
      expect(outputs[2].plan.installationPermissions).toEqual({
        contents: 'write',
        metadata: 'read',
      })
    } finally {
      log.mockRestore()
    }
  })

  it.each([
    ['scripts/bot/check.mts', 'AIAH_CHECK_BOT_APP_ID', 'check'],
    ['scripts/bot/pr.mts', 'AIAH_PR_BOT_APP_ID', 'pr'],
    ['scripts/bot/release.mts', 'AIAH_RELEASE_BOT_APP_ID', 'release'],
  ])(
    '%s supports --describe --json and --dry-run --json via node subprocess',
    (scriptRel, expectedVar, expectedRole) => {
      const fullPath = path.resolve(scriptRel)
      const describeOut = JSON.parse(
        execFileSync(process.execPath, [fullPath, '--describe', '--json'], {
          encoding: 'utf8',
        }),
      ) as { description: string; mutates: boolean; json: string }
      expect(describeOut.description.length).toBeGreaterThan(10)
      expect(describeOut.mutates).toBe(true)
      expect(describeOut.json).toBe('native')

      const dryRunOut = JSON.parse(
        execFileSync(process.execPath, [fullPath, '--dry-run', '--json'], {
          encoding: 'utf8',
        }),
      ) as {
        ok: boolean
        dryRun: boolean
        role: string
        appIdVariable: string
      }
      expect(dryRunOut.ok).toBe(true)
      expect(dryRunOut.dryRun).toBe(true)
      expect(dryRunOut.role).toBe(expectedRole)
      expect(dryRunOut.appIdVariable).toBe(expectedVar)
    },
  )

  it('buildBotSetupPlan produces distinct env bindings per role, derives slug from custom appName, and preserves personal default on --apply --dry-run', () => {
    const plan = buildBotSetupPlan({
      role: 'check',
      repo: 'pulkpkg/pulk',
      prefix: 'PULK',
      organization: true,
    })
    expect(plan.appSlug).toBe('pulkpkg-check-bot')
    expect(plan.appIdVariable).toBe('PULK_CHECK_BOT_APP_ID')
    expect(plan.privateKeySecret).toBe('PULK_CHECK_BOT_PRIVATE_KEY')

    expect(slugifyAppName('@aiahpkg/check-bot')).toBe('aiahpkg-check-bot')
    const customPlan = buildBotSetupPlan({
      role: 'check',
      repo: 'aiahpkg/aiah',
      prefix: 'AIAH',
      organization: true,
      appName: 'My Custom Check Bot',
    })
    expect(customPlan.appSlug).toBe('my-custom-check-bot')
    expect(customPlan.appSettingsUrl).toBe(
      'https://github.com/organizations/aiahpkg/settings/apps/my-custom-check-bot',
    )

    const parsed = parseBotCliArgs('check', ['--apply', '--dry-run'], {
      defaultRepo: 'jdalton/sample',
      defaultPrefix: 'SAMPLE',
      defaultOrganization: false,
      groupName: 'Sample Check Bot',
    })
    expect(parsed.options.organization).toBe(false)
  })
})
