import { execFileSync } from 'node:child_process'
import { sign } from 'node:crypto'
import {
  chmodSync,
  existsSync,
  lstatSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
} from 'node:fs'
import { homedir } from 'node:os'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { parseArgs } from 'node:util'

export type BotRole = 'check' | 'pr' | 'release'

export interface BotRoleSpec {
  readonly role: BotRole
  readonly slugSuffix: string
  readonly label: string
  readonly description: string
  readonly queryPermissions: Readonly<Record<string, 'read' | 'write'>>
  readonly installationPermissions: Readonly<Record<string, 'read' | 'write'>>
  readonly zeroWritePermissions: boolean
}

export const BOT_ROLE_SPECS: Readonly<Record<BotRole, BotRoleSpec>> = {
  check: {
    role: 'check',
    slugSuffix: 'check-bot',
    label: 'Check bot',
    description:
      'Read-only pre-flight check GitHub App (Administration: Read-only, Variables: Read-only, zero write permissions).',
    queryPermissions: {
      administration: 'read',
      actions_variables: 'read',
    },
    installationPermissions: {
      actions_variables: 'read',
      administration: 'read',
      metadata: 'read',
    },
    zeroWritePermissions: true,
  },
  pr: {
    role: 'pr',
    slugSuffix: 'pr-bot',
    label: 'PR bot',
    description:
      'Least-privilege PR automation GitHub App (Contents: Read and write, Pull requests: Read and write).',
    queryPermissions: {
      contents: 'write',
      pull_requests: 'write',
    },
    installationPermissions: {
      contents: 'write',
      metadata: 'read',
      pull_requests: 'write',
    },
    zeroWritePermissions: false,
  },
  release: {
    role: 'release',
    slugSuffix: 'release-bot',
    label: 'Release bot',
    description:
      'Least-privilege release publishing GitHub App (Contents: Read and write).',
    queryPermissions: {
      contents: 'write',
    },
    installationPermissions: {
      contents: 'write',
      metadata: 'read',
    },
    zeroWritePermissions: false,
  },
}

export interface BotSetupOptions {
  readonly role: BotRole
  readonly repo: string
  readonly prefix: string
  readonly organization?: boolean | undefined
  readonly appName?: string | undefined
  readonly appSlug?: string | undefined
  readonly pemPath?: string | undefined
  readonly downloadsDir?: string | undefined
  readonly browseBin?: string | undefined
  readonly tab?: number | undefined
  readonly apply?: boolean | undefined
  readonly dryRun?: boolean | undefined
  readonly preview?: boolean | undefined
  readonly keepPem?: boolean | undefined
  readonly rotateKey?: boolean | undefined
  readonly skipInstall?: boolean | undefined
  readonly skipKey?: boolean | undefined
  readonly groupName?: string | undefined
}

export interface BotSetupPlan {
  readonly role: BotRole
  readonly repo: string
  readonly owner: string
  readonly repoName: string
  readonly organization: boolean
  readonly prefix: string
  readonly appName: string
  readonly appSlug: string
  readonly appIdVariable: string
  readonly privateKeySecret: string
  readonly settingsBaseUrl: string
  readonly registrationUrl: string
  readonly appSettingsUrl: string
  readonly keyPairsUrl: string
  readonly installationsUrl: string
  readonly queryPermissions: Readonly<Record<string, 'read' | 'write'>>
  readonly installationPermissions: Readonly<Record<string, 'read' | 'write'>>
  readonly zeroWritePermissions: boolean
  readonly steps: readonly string[]
}

export interface BotSetupResult {
  readonly ok: boolean
  readonly status: 'dry-run' | 'preview' | 'auth-required' | 'configured'
  readonly dryRun: boolean
  readonly role: BotRole
  readonly repo: string
  readonly appSlug: string
  readonly appId?: string | undefined
  readonly installationId?: number | undefined
  readonly appIdVariable: string
  readonly privateKeySecret: string
  readonly tab?: number | undefined
  readonly url?: string | undefined
  readonly nextStep?: string | undefined
  readonly plan: BotSetupPlan
  readonly actions: readonly string[]
}

export interface RepoMetadata {
  readonly id: number
  readonly full_name: string
  readonly owner: {
    readonly login: string
    readonly type: string
    readonly id?: number | undefined
  }
}

export interface BotSetupDeps {
  readonly runCommand?: (
    bin: string,
    args: readonly string[],
    options?: { input?: Buffer | string | undefined },
  ) => string
  readonly fetchApi?: (
    url: string,
    init: RequestInit,
  ) => Promise<{
    ok: boolean
    status: number
    json: () => Promise<unknown>
  }>
  readonly sleep?: (ms: number) => Promise<void>
  readonly nowSec?: () => number
  readonly exists?: (filePath: string) => boolean
  readonly readFile?: (filePath: string) => Buffer
  readonly listDir?: (dirPath: string) => string[]
  readonly realpath?: (dirPath: string) => string
  readonly isRegularFile?: (filePath: string) => boolean
  readonly chmod?: (filePath: string, mode: number) => void
  readonly removeFile?: (filePath: string) => void
  readonly env?: NodeJS.ProcessEnv | undefined
  readonly homeDir?: string | undefined
}

const REPO_RE = /^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\/[a-z0-9_.-]+$/i
const PREFIX_RE = /^[A-Z][A-Z0-9_]*$/
const APP_SLUG_RE = /^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$/i
const AUTH_URL_RE =
  /^https:\/\/github\.com\/(?:login|sessions|sudo|settings\/sudo|two-factor)(?:[/?#]|$)/i

export function parseRepoSlug(repo: string): {
  owner: string
  repoName: string
} {
  if (!REPO_RE.test(repo)) {
    throw new Error(`Invalid repository slug "${repo}". Expected OWNER/REPO.`)
  }
  const [owner, repoName] = repo.split('/')
  return { owner: owner!, repoName: repoName! }
}

export function parseEnvPrefix(prefix: string): string {
  if (!PREFIX_RE.test(prefix)) {
    throw new Error(
      `Invalid env prefix "${prefix}". Expected uppercase identifier like AIAH or PULK.`,
    )
  }
  return prefix
}

export function defaultAppSlug(owner: string, role: BotRole): string {
  return `${owner.toLowerCase()}-${BOT_ROLE_SPECS[role].slugSuffix}`
}

export function defaultAppName(owner: string, role: BotRole): string {
  return defaultAppSlug(owner, role)
}

export function slugifyAppName(appName: string): string {
  return appName
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
}

export function buildAppSettingsBaseUrl(
  owner: string,
  organization: boolean,
): string {
  return organization
    ? `https://github.com/organizations/${owner}/settings/apps`
    : 'https://github.com/settings/apps'
}

export function buildAppRegistrationUrl(params: {
  owner: string
  repo: string
  role: BotRole
  organization: boolean
  appName?: string | undefined
}): string {
  const appName = params.appName ?? defaultAppName(params.owner, params.role)
  if (!appName.trim() || appName.length > 34) {
    throw new Error(
      `GitHub App name "${appName}" must be 1–34 characters long.`,
    )
  }
  const base = buildAppSettingsBaseUrl(params.owner, params.organization)
  const url = new URL(`${base}/new`)
  url.search = new URLSearchParams({
    name: appName,
    url: `https://github.com/${params.repo}`,
    public: 'false',
    webhook_active: 'false',
    ...BOT_ROLE_SPECS[params.role].queryPermissions,
  }).toString()
  return url.href
}

export function isGitHubAuthPromptUrl(url: string): boolean {
  return AUTH_URL_RE.test(url)
}

export function resolveBrowseBin(
  explicitBin?: string,
  exists: (filePath: string) => boolean = existsSync,
  homeDir = homedir(),
  env: NodeJS.ProcessEnv = process.env,
): string {
  if (explicitBin) {
    return explicitBin
  }
  const envBin = env.OPENCODE_BROWSE_BIN?.trim()
  if (envBin) {
    return envBin
  }
  const localBin = path.join(homeDir, '.local', 'bin', 'browse')
  if (exists(localBin)) {
    return localBin
  }
  return 'browse'
}

export function verifyRegistrationFormData(
  entries: ReadonlyArray<readonly [string, string]>,
  expected: {
    appName: string
    repo: string
    role: BotRole
  },
): { ok: boolean; errors: string[] } {
  const errors: string[] = []
  const values = new Map<string, string>()
  const perms = new Map<string, string>()
  for (const [key, val] of entries) {
    values.set(key, val)
    const permMatch = /^integration\[default_permissions\]\[([^\]]+)\]$/.exec(
      key,
    )
    if (permMatch && val && val !== 'none') {
      perms.set(permMatch[1]!, val)
    }
  }
  if (values.get('integration[name]') !== expected.appName) {
    errors.push(
      `Expected integration[name]="${expected.appName}", got ${JSON.stringify(values.get('integration[name]'))}.`,
    )
  }
  const expectedUrl = `https://github.com/${expected.repo}`
  if (values.get('integration[url]') !== expectedUrl) {
    errors.push(
      `Expected integration[url]="${expectedUrl}", got ${JSON.stringify(values.get('integration[url]'))}.`,
    )
  }
  if (values.get('integration[hook_attributes][active]') !== '0') {
    errors.push('Expected webhooks to be disabled (active="0").')
  }
  if (values.get('integration[visibility]') !== 'private_visibility') {
    errors.push(
      `Expected private visibility ("private_visibility"), got ${JSON.stringify(values.get('integration[visibility]'))}.`,
    )
  }
  const spec = BOT_ROLE_SPECS[expected.role]
  const expectedPerms = perms.has('metadata')
    ? spec.installationPermissions
    : spec.queryPermissions
  const expectedKeys = Object.keys(expectedPerms).toSorted()
  const actualKeys = [...perms.keys()].toSorted()
  if (
    expectedKeys.length !== actualKeys.length ||
    expectedKeys.some(
      (key, idx) =>
        key !== actualKeys[idx] || perms.get(key) !== expectedPerms[key],
    )
  ) {
    errors.push(
      `Permission mismatch: expected ${JSON.stringify(expectedPerms)}, got ${JSON.stringify(Object.fromEntries(perms))}.`,
    )
  }
  return { ok: errors.length === 0, errors }
}

export function verifyInstallationFormData(
  entries: ReadonlyArray<readonly [string, string]>,
  expectedRepoId: number | string,
): { ok: boolean; errors: string[] } {
  const errors: string[] = []
  const ids = entries
    .filter(([key]) => /repository_ids/.test(key))
    .map(([, val]) => String(val))
  const hasSelected = entries.some(([, val]) => val === 'selected')
  if (!hasSelected) {
    errors.push('Expected "Only select repositories" (selected) mode.')
  }
  if (ids.length !== 1 || ids[0] !== String(expectedRepoId)) {
    errors.push(
      `Expected exactly repository ID ${expectedRepoId}, got ${JSON.stringify(ids)}.`,
    )
  }
  return { ok: errors.length === 0, errors }
}

export function verifyMintedInstallationPermissions(
  actual: Readonly<Record<string, string>>,
  role: BotRole,
): { ok: boolean; errors: string[] } {
  const expected = BOT_ROLE_SPECS[role].installationPermissions
  const expectedKeys = Object.keys(expected).toSorted()
  const actualKeys = Object.keys(actual).toSorted()
  const mismatch =
    expectedKeys.length !== actualKeys.length ||
    expectedKeys.some(
      (key, idx) => key !== actualKeys[idx] || actual[key] !== expected[key],
    )
  return mismatch
    ? {
        ok: false,
        errors: [
          `Minted token permissions ${JSON.stringify(actual)} do not match expected ${role}-bot permissions ${JSON.stringify(expected)}.`,
        ],
      }
    : { ok: true, errors: [] }
}

export function buildBotSetupPlan(options: BotSetupOptions): BotSetupPlan {
  const { owner, repoName } = parseRepoSlug(options.repo)
  const prefix = parseEnvPrefix(options.prefix)
  const organization = options.organization ?? true
  const spec = BOT_ROLE_SPECS[options.role]
  const appName = options.appName ?? defaultAppName(owner, options.role)
  const appSlug = options.appSlug ?? slugifyAppName(appName)
  if (!APP_SLUG_RE.test(appSlug)) {
    throw new Error(`Invalid GitHub App slug "${appSlug}".`)
  }
  const settingsBaseUrl = buildAppSettingsBaseUrl(owner, organization)
  const registrationUrl = buildAppRegistrationUrl({
    owner,
    repo: options.repo,
    role: options.role,
    organization,
    appName,
  })
  const appSettingsUrl = `${settingsBaseUrl}/${appSlug}`
  const keyPairsUrl = `${appSettingsUrl}/key_pairs`
  const installationsUrl = `${appSettingsUrl}/installations`
  const envBase = `${prefix}_${options.role.toUpperCase()}_BOT`
  const appIdVariable = `${envBase}_APP_ID`
  const privateKeySecret = `${envBase}_PRIVATE_KEY`
  const steps = [
    `Register private GitHub App "${appName}" (${spec.description}) via OpenCode browse at ${registrationUrl}`,
    `Verify FormData permissions (${JSON.stringify(spec.installationPermissions)}), private visibility, and disabled webhooks before clicking "Create GitHub App"`,
    `Record numeric App ID from ${appSettingsUrl}`,
    `Install "${appSlug}" on Only select repositories: ${options.repo} at ${installationsUrl}`,
    `Generate private key PEM under ${keyPairsUrl} (or use supplied --pem) and verify JWT + installation scope`,
    `Set repository secret ${privateKeySecret} and repository variable ${appIdVariable} on ${options.repo} via gh CLI and delete temporary PEM`,
  ]
  return {
    role: options.role,
    repo: options.repo,
    owner,
    repoName,
    organization,
    prefix,
    appName,
    appSlug,
    appIdVariable,
    privateKeySecret,
    settingsBaseUrl,
    registrationUrl,
    appSettingsUrl,
    keyPairsUrl,
    installationsUrl,
    queryPermissions: spec.queryPermissions,
    installationPermissions: spec.installationPermissions,
    zeroWritePermissions: spec.zeroWritePermissions,
    steps,
  }
}

export function signAppJwt(
  appId: string,
  pem: Buffer | string,
  nowSec = Math.floor(Date.now() / 1000),
): string {
  if (!/^\d+$/.test(appId)) {
    throw new Error(`Expected numeric GitHub App ID, got "${appId}".`)
  }
  const encode = (obj: unknown) =>
    Buffer.from(JSON.stringify(obj)).toString('base64url')
  const payload = `${encode({ alg: 'RS256', typ: 'JWT' })}.${encode({
    iat: nowSec - 60,
    exp: nowSec + 300,
    iss: appId,
  })}`
  const signature = sign('RSA-SHA256', Buffer.from(payload), pem).toString(
    'base64url',
  )
  return `${payload}.${signature}`
}

async function githubApi(
  apiPath: string,
  token: string,
  method: 'GET' | 'POST' | 'DELETE',
  fetchApi: NonNullable<BotSetupDeps['fetchApi']>,
): Promise<unknown> {
  const response = await fetchApi(`https://api.github.com${apiPath}`, {
    method,
    headers: {
      Authorization: `Bearer ${token}`,
      'User-Agent': 'aiah-bot-app-setup',
    },
    signal: AbortSignal.timeout(20_000),
  })
  if (!response.ok) {
    throw new Error(`${method} ${apiPath} returned HTTP ${response.status}`)
  }
  return response.status === 204 ? undefined : response.json()
}

export async function verifyAppInstallationAndPermissions(
  params: {
    repo: string
    role: BotRole
    appSlug: string
    appId: string
    pem: Buffer | string
  },
  deps: Pick<BotSetupDeps, 'fetchApi' | 'nowSec'> = {},
): Promise<{
  installationId: number
  permissions: Record<string, string>
}> {
  const fetchApi = deps.fetchApi ?? ((url, init) => fetch(url, init))
  const jwt = signAppJwt(params.appId, params.pem, deps.nowSec?.())
  const app = (await githubApi('/app', jwt, 'GET', fetchApi)) as {
    slug: string
    id: number
    owner: { login: string }
  }
  const { owner } = parseRepoSlug(params.repo)
  if (
    app.slug !== params.appSlug ||
    String(app.id) !== params.appId ||
    app.owner.login.toLowerCase() !== owner.toLowerCase()
  ) {
    throw new Error(
      `Key, App, or owner mismatch: expected ${params.appSlug}#${params.appId} under ${owner}.`,
    )
  }
  const installation = (await githubApi(
    `/repos/${params.repo}/installation`,
    jwt,
    'GET',
    fetchApi,
  )) as { id: number; repository_selection: string }
  const minted = (await githubApi(
    `/app/installations/${installation.id}/access_tokens`,
    jwt,
    'POST',
    fetchApi,
  )) as { token: string; permissions: Record<string, string> }
  try {
    const repos = (await githubApi(
      '/installation/repositories',
      minted.token,
      'GET',
      fetchApi,
    )) as { total_count: number; repositories: Array<{ full_name: string }> }
    if (
      installation.repository_selection !== 'selected' ||
      repos.total_count !== 1 ||
      repos.repositories[0]?.full_name.toLowerCase() !==
        params.repo.toLowerCase()
    ) {
      throw new Error(
        `Installation ${installation.id} must be scoped exclusively to ${params.repo}.`,
      )
    }
    const permCheck = verifyMintedInstallationPermissions(
      minted.permissions,
      params.role,
    )
    if (!permCheck.ok) {
      throw new Error(permCheck.errors.join(' '))
    }
    return {
      installationId: installation.id,
      permissions: minted.permissions,
    }
  } finally {
    await githubApi('/installation/token', minted.token, 'DELETE', fetchApi)
  }
}

interface BrowseClient {
  call(tool: string, args: Record<string, unknown>): unknown
  openTab(url: string, group: string): number
  currentUrl(tab: number): string
  closeTabs(tabs: readonly number[]): void
}

function defaultRunCommand(
  bin: string,
  args: readonly string[],
  options?: { input?: Buffer | string | undefined },
): string {
  return execFileSync(bin, [...args], {
    encoding: 'utf8',
    input: options?.input,
    stdio: [options?.input !== undefined ? 'pipe' : 'ignore', 'pipe', 'pipe'],
  }).trim()
}

function createBrowseClient(
  browseBin: string,
  runCommand: NonNullable<BotSetupDeps['runCommand']>,
): BrowseClient {
  const call = (tool: string, args: Record<string, unknown>): unknown => {
    const raw = runCommand(browseBin, [tool, '--json', JSON.stringify(args)])
    return raw ? JSON.parse(raw) : undefined
  }
  return {
    call,
    openTab(url: string, group: string): number {
      const result = call('navigate', {
        url,
        group,
        keepOpen: true,
      }) as { tab?: unknown }
      if (
        typeof result?.tab !== 'number' ||
        !Number.isSafeInteger(result.tab)
      ) {
        throw new Error('OpenCode browse did not return a valid tab ID.')
      }
      return result.tab
    },
    currentUrl(tab: number): string {
      const result = call('eval', { tab, expression: 'location.href' })
      return typeof result === 'string' ? result : ''
    },
    closeTabs(tabs: readonly number[]): void {
      if (tabs.length === 0) {
        return
      }
      call('tabs', { action: 'close', tabs: [...tabs] })
    },
  }
}

function assertBrowseConnected(
  browseBin: string,
  runCommand: NonNullable<BotSetupDeps['runCommand']>,
): void {
  const status = JSON.parse(runCommand(browseBin, ['status', '--json'])) as {
    connected?: boolean
  }
  if (!status.connected) {
    throw new Error(
      'OpenCode browse extension is not connected to Chrome. Run `browse status` and connect the extension first.',
    )
  }
}

function readRegistrationFormEntries(
  client: BrowseClient,
  tab: number,
): Array<[string, string]> {
  const expression = `(() => {
    const form = document.querySelector('form[action*="/settings/apps"]') || document.querySelector('main form')
    if (!form) return null
    const entries = []
    for (const [k, v] of new FormData(form).entries()) {
      if (k !== 'authenticity_token' && typeof v === 'string' && v !== '' && v !== 'none') {
        entries.push([k, v])
      }
    }
    return entries
  })()`
  const raw = client.call('eval', { tab, expression })
  if (!Array.isArray(raw)) {
    throw new Error('Could not locate GitHub App registration form on page.')
  }
  return raw as Array<[string, string]>
}

function ensureAppRegistered(
  client: BrowseClient,
  tab: number,
  plan: BotSetupPlan,
  actions: string[],
): { authUrl?: string } {
  const initial = client.currentUrl(tab)
  if (isGitHubAuthPromptUrl(initial)) {
    return { authUrl: initial }
  }
  if (initial !== plan.appSettingsUrl) {
    client.call('navigate', { tab, url: plan.appSettingsUrl })
    const landed = client.currentUrl(tab)
    if (isGitHubAuthPromptUrl(landed)) {
      return { authUrl: landed }
    }
  }
  const existingAppId = client.call('eval', {
    tab,
    expression:
      'document.body.innerText.match(/App ID:\\s*(\\d+)/)?.[1] ?? null',
  })
  if (typeof existingAppId === 'string' && /^\d+$/.test(existingAppId)) {
    actions.push(`App ${plan.appSlug} already exists (App ID ${existingAppId})`)
    return {}
  }
  client.call('navigate', { tab, url: plan.registrationUrl })
  const regUrl = client.currentUrl(tab)
  if (isGitHubAuthPromptUrl(regUrl)) {
    return { authUrl: regUrl }
  }
  const entries = readRegistrationFormEntries(client, tab)
  const check = verifyRegistrationFormData(entries, {
    appName: plan.appName,
    repo: plan.repo,
    role: plan.role,
  })
  if (!check.ok) {
    throw new Error(
      `Refusing to submit Create GitHub App form: ${check.errors.join(' ')}`,
    )
  }
  client.call('click', {
    tab,
    selector: 'role=button[name="Create GitHub App"]',
  })
  client.call('wait_for', { tab, text: 'App ID:' })
  actions.push(`Registered private GitHub App ${plan.appSlug}`)
  return {}
}

function extractAppId(
  client: BrowseClient,
  tab: number,
  plan: BotSetupPlan,
): string {
  const id = client.call('eval', {
    tab,
    expression:
      'document.body.innerText.match(/App ID:\\s*(\\d+)/)?.[1] ?? null',
  })
  if (typeof id !== 'string' || !/^\d+$/.test(id)) {
    throw new Error(`Could not read numeric App ID for ${plan.appSlug}.`)
  }
  return id
}

function ensureAppInstalled(
  client: BrowseClient,
  tab: number,
  plan: BotSetupPlan,
  metadata: RepoMetadata,
  runCommand: NonNullable<BotSetupDeps['runCommand']>,
  actions: string[],
): { authUrl?: string } {
  client.call('navigate', { tab, url: plan.installationsUrl })
  const landed = client.currentUrl(tab)
  if (isGitHubAuthPromptUrl(landed)) {
    return { authUrl: landed }
  }
  const existing = client.call('eval', {
    tab,
    expression: `Array.from(document.links).find(a => /^\\d+$/.test(a.pathname.split('/').pop() ?? '') && a.pathname.startsWith(${JSON.stringify(`/apps/${plan.appSlug}/installations/`)}))?.href ?? null`,
  })
  if (typeof existing === 'string') {
    actions.push(`App ${plan.appSlug} already installed (${existing})`)
    return {}
  }
  const ownerId =
    metadata.owner.id !== undefined
      ? String(metadata.owner.id)
      : runCommand('gh', ['api', `users/${plan.owner}`, '--jq', '.id'])
  const formPath = `/apps/${plan.appSlug}/installations/new/permissions`
  const installHref = client.call('eval', {
    tab,
    expression: `Array.from(document.links).find(a => a.pathname === ${JSON.stringify(formPath)} && new URL(a.href).searchParams.get('target_id') === ${JSON.stringify(ownerId)})?.href ?? null`,
  })
  if (typeof installHref !== 'string') {
    throw new Error(`No installation link found for ${plan.appSlug}.`)
  }
  const parsedInstall = new URL(installHref)
  if (
    parsedInstall.origin !== 'https://github.com' ||
    parsedInstall.pathname !== formPath
  ) {
    throw new Error(`Unexpected installation link for ${plan.appSlug}.`)
  }
  client.call('navigate', { tab, url: installHref })
  const formUrl = client.currentUrl(tab)
  if (isGitHubAuthPromptUrl(formUrl)) {
    return { authUrl: formUrl }
  }
  client.call('click', {
    tab,
    selector: 'role=radio[name="Only select repositories"]',
  })
  client.call('click', {
    tab,
    selector: 'role=button[name="Select repositories"]',
  })
  client.call('fill', {
    tab,
    selector: 'role=textbox[name="Search for a repository"]',
    value: plan.repoName,
  })
  const escaped = plan.repo.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const optionSelector = `role=menuitem[name=/^${escaped.replaceAll('/', '\\/')}(?:\\s|$)/i]`
  client.call('wait_for', {
    tab,
    selector: optionSelector,
    state: 'visible',
  })
  client.call('click', {
    tab,
    selector: optionSelector,
  })
  const entries = client.call('eval', {
    tab,
    expression: `(() => {
      const btn = [...document.querySelectorAll('button,input[type=submit]')].find(b => (b.textContent || b.value || '').trim() === 'Install')
      if (!btn?.form) return null
      return [...new FormData(btn.form)].map(([k, v]) => [k, String(v)])
    })()`,
  })
  if (!Array.isArray(entries)) {
    throw new Error('Could not read GitHub App installation form.')
  }
  const verified = verifyInstallationFormData(
    entries as Array<[string, string]>,
    metadata.id,
  )
  if (!verified.ok) {
    throw new Error(
      `Refusing to click Install for ${plan.appSlug}: ${verified.errors.join(' ')}`,
    )
  }
  client.call('click', { tab, selector: 'role=button[name="Install"]' })
  client.call('wait_for', {
    tab,
    urlRegex:
      '^https://github\\.com/(organizations/[^/]+/)?settings/installations/[0-9]+',
  })
  actions.push(`Installed ${plan.appSlug} exclusively on ${plan.repo}`)
  return {}
}

async function generatePrivateKeyViaBrowse(
  client: BrowseClient,
  tab: number,
  plan: BotSetupPlan,
  downloadsDir: string,
  deps: {
    sleep: (ms: number) => Promise<void>
    listDir: (dirPath: string) => string[]
    realpath: (dirPath: string) => string
    isRegularFile: (filePath: string) => boolean
    chmod: (filePath: string, mode: number) => void
    readFile: (filePath: string) => Buffer
  },
): Promise<{ authUrl?: string; pemPath?: string }> {
  const dir = deps.realpath(downloadsDir)
  const before = new Set(deps.listDir(dir))
  client.call('navigate', { tab, url: plan.keyPairsUrl })
  const landed = client.currentUrl(tab)
  if (isGitHubAuthPromptUrl(landed)) {
    return { authUrl: landed }
  }
  client.call('click', { tab, selector: 'role=button[name="New key"]' })
  for (let attempt = 0; attempt < 60; attempt += 1) {
    const current = client.currentUrl(tab)
    if (isGitHubAuthPromptUrl(current)) {
      return { authUrl: current }
    }
    const matches = deps
      .listDir(dir)
      .filter(
        name =>
          !before.has(name) &&
          name.startsWith(`${plan.appSlug}.`) &&
          name.endsWith('.pem'),
      )
    if (matches.length > 1) {
      throw new Error(
        'Multiple PEM downloads detected. Rerun with --pem pointing to the intended file.',
      )
    }
    if (matches.length === 1) {
      const candidate = path.join(dir, matches[0]!)
      if (!deps.isRegularFile(candidate)) {
        throw new Error('Expected downloaded PEM to be a regular file.')
      }
      deps.chmod(candidate, 0o600)
      if (
        deps.readFile(candidate).toString('utf8').includes('PRIVATE KEY-----')
      ) {
        return { pemPath: candidate }
      }
    }
    await deps.sleep(1000)
  }
  throw new Error(
    `Timed out waiting for downloaded PEM in ${dir}. Resume with --pem <file>.`,
  )
}

function wireRepositoryCredentials(
  plan: BotSetupPlan,
  appId: string,
  pem: Buffer,
  runCommand: NonNullable<BotSetupDeps['runCommand']>,
): void {
  runCommand(
    'gh',
    ['secret', 'set', plan.privateKeySecret, '--repo', plan.repo],
    { input: pem },
  )
  runCommand('gh', [
    'variable',
    'set',
    plan.appIdVariable,
    '--repo',
    plan.repo,
    '--body',
    appId,
  ])
}

function authRequiredResult(
  plan: BotSetupPlan,
  tab: number,
  url: string,
  actions: string[],
): BotSetupResult {
  return {
    ok: false,
    status: 'auth-required',
    dryRun: false,
    role: plan.role,
    repo: plan.repo,
    appSlug: plan.appSlug,
    appIdVariable: plan.appIdVariable,
    privateKeySecret: plan.privateKeySecret,
    tab,
    url,
    nextStep: `Complete GitHub authentication / sudo confirmation in Chrome tab ${tab} (${url}), then rerun with --apply --tab ${tab}.`,
    plan,
    actions,
  }
}

interface ResolvedDeps {
  readonly runCommand: NonNullable<BotSetupDeps['runCommand']>
  readonly exists: NonNullable<BotSetupDeps['exists']>
  readonly readFile: NonNullable<BotSetupDeps['readFile']>
  readonly listDir: NonNullable<BotSetupDeps['listDir']>
  readonly realpath: NonNullable<BotSetupDeps['realpath']>
  readonly isRegularFile: NonNullable<BotSetupDeps['isRegularFile']>
  readonly chmod: NonNullable<BotSetupDeps['chmod']>
  readonly removeFile: NonNullable<BotSetupDeps['removeFile']>
  readonly sleep: NonNullable<BotSetupDeps['sleep']>
  readonly home: string
}

function resolveSetupDeps(deps: BotSetupDeps): ResolvedDeps {
  return {
    runCommand: deps.runCommand ?? defaultRunCommand,
    exists: deps.exists ?? existsSync,
    readFile: deps.readFile ?? (filePath => readFileSync(filePath)),
    listDir: deps.listDir ?? (dirPath => readdirSync(dirPath)),
    realpath: deps.realpath ?? (dirPath => realpathSync(dirPath)),
    isRegularFile:
      deps.isRegularFile ?? (filePath => lstatSync(filePath).isFile()),
    chmod: deps.chmod ?? ((filePath, mode) => chmodSync(filePath, mode)),
    removeFile:
      deps.removeFile ?? (filePath => rmSync(filePath, { force: true })),
    sleep: deps.sleep ?? (ms => delay(ms)),
    home: deps.homeDir ?? homedir(),
  }
}

function areCredentialsAlreadyConfigured(
  plan: BotSetupPlan,
  appId: string,
  runCommand: NonNullable<BotSetupDeps['runCommand']>,
): boolean {
  const existingVars = JSON.parse(
    runCommand('gh', [
      'variable',
      'list',
      '-R',
      plan.repo,
      '--json',
      'name,value',
    ]),
  ) as Array<{ name: string; value: string }>
  const existingSecrets = JSON.parse(
    runCommand('gh', ['secret', 'list', '-R', plan.repo, '--json', 'name']),
  ) as Array<{ name: string }>
  return (
    existingVars.some(
      item => item.name === plan.appIdVariable && item.value === appId,
    ) && existingSecrets.some(item => item.name === plan.privateKeySecret)
  )
}

async function resolvePrivateKeyPath(
  options: BotSetupOptions,
  client: BrowseClient,
  tab: number,
  plan: BotSetupPlan,
  alreadyConfigured: boolean,
  resolved: ResolvedDeps,
  actions: string[],
): Promise<{
  authUrl?: string
  pemPath?: string
  downloadedPemPath?: string
}> {
  if (options.pemPath) {
    return { pemPath: options.pemPath }
  }
  const shouldGenerate =
    !options.skipKey && (!alreadyConfigured || Boolean(options.rotateKey))
  if (!shouldGenerate) {
    return {}
  }
  const downloadsDir =
    options.downloadsDir ?? path.join(resolved.home, 'Downloads')
  const keyResult = await generatePrivateKeyViaBrowse(
    client,
    tab,
    plan,
    downloadsDir,
    resolved,
  )
  if (keyResult.authUrl) {
    return { authUrl: keyResult.authUrl }
  }
  actions.push(`Generated private key for ${plan.appSlug}`)
  return {
    pemPath: keyResult.pemPath,
    downloadedPemPath: keyResult.pemPath,
  }
}

async function verifyAndWireIfPemPresent(params: {
  plan: BotSetupPlan
  appId: string
  pemPath?: string | undefined
  alreadyConfigured: boolean
  resolved: ResolvedDeps
  deps: BotSetupDeps
  actions: string[]
}): Promise<number | undefined> {
  if (!params.pemPath) {
    if (params.alreadyConfigured) {
      params.actions.push(
        `Credentials ${params.plan.privateKeySecret} and ${params.plan.appIdVariable}=${params.appId} already configured on ${params.plan.repo}`,
      )
    } else {
      params.actions.push(
        `Skipped key generation and credential wiring (--skip-key); configure ${params.plan.privateKeySecret} and ${params.plan.appIdVariable}=${params.appId} on ${params.plan.repo} with --pem or without --skip-key`,
      )
    }
    return undefined
  }
  const pem = params.resolved.readFile(params.pemPath)
  const verified = await verifyAppInstallationAndPermissions(
    {
      repo: params.plan.repo,
      role: params.plan.role,
      appSlug: params.plan.appSlug,
      appId: params.appId,
      pem,
    },
    params.deps,
  )
  params.actions.push(
    `Verified installation ${verified.installationId} permissions ${JSON.stringify(verified.permissions)}`,
  )
  wireRepositoryCredentials(
    params.plan,
    params.appId,
    pem,
    params.resolved.runCommand,
  )
  params.actions.push(
    `Configured ${params.plan.privateKeySecret} and ${params.plan.appIdVariable}=${params.appId} on ${params.plan.repo}`,
  )
  return verified.installationId
}

function cleanupBrowseSession(
  client: BrowseClient,
  ownedTabs: readonly number[],
  keepOwnedTabs: boolean,
  downloadedPemPath: string | undefined,
  keepPem: boolean,
  removeFile: (filePath: string) => void,
): void {
  if (downloadedPemPath && !keepPem) {
    removeFile(downloadedPemPath)
  }
  if (keepOwnedTabs || ownedTabs.length === 0) {
    return
  }
  try {
    client.closeTabs(ownedTabs)
  } catch {
    // Ignore cleanup errors when Chrome already closed the tab.
  }
}

function acquireTab(
  client: BrowseClient,
  options: BotSetupOptions,
  plan: BotSetupPlan,
  ownedTabs: number[],
): number {
  if (options.tab !== undefined) {
    return options.tab
  }
  const group = options.groupName ?? `Aiah ${BOT_ROLE_SPECS[plan.role].label}`
  const created = client.openTab(plan.appSettingsUrl, group)
  ownedTabs.push(created)
  return created
}

export async function provisionBotApp(
  options: BotSetupOptions,
  deps: BotSetupDeps = {},
): Promise<BotSetupResult> {
  if (options.dryRun || options.preview || !options.apply) {
    const plan = buildBotSetupPlan(options)
    return {
      ok: true,
      status: options.preview && !options.dryRun ? 'preview' : 'dry-run',
      dryRun: true,
      role: plan.role,
      repo: plan.repo,
      appSlug: plan.appSlug,
      appIdVariable: plan.appIdVariable,
      privateKeySecret: plan.privateKeySecret,
      plan,
      actions: [],
    }
  }

  const resolved = resolveSetupDeps(deps)
  const metadata = JSON.parse(
    resolved.runCommand('gh', ['api', `repos/${options.repo}`]),
  ) as RepoMetadata
  const organization =
    options.organization ?? metadata.owner.type === 'Organization'
  const plan = buildBotSetupPlan({ ...options, organization })
  const browseBin = resolveBrowseBin(
    options.browseBin,
    resolved.exists,
    resolved.home,
    deps.env,
  )
  assertBrowseConnected(browseBin, resolved.runCommand)

  const client = createBrowseClient(browseBin, resolved.runCommand)
  const ownedTabs: number[] = []
  let keepOwnedTabs = false
  let downloadedPemPath: string | undefined
  const actions: string[] = []

  try {
    const tab = acquireTab(client, options, plan, ownedTabs)
    const reg = ensureAppRegistered(client, tab, plan, actions)
    if (reg.authUrl) {
      keepOwnedTabs = true
      return authRequiredResult(plan, tab, reg.authUrl, actions)
    }

    const appId = extractAppId(client, tab, plan)
    actions.push(`Resolved App ID ${appId}`)

    if (!options.skipInstall) {
      const inst = ensureAppInstalled(
        client,
        tab,
        plan,
        metadata,
        resolved.runCommand,
        actions,
      )
      if (inst.authUrl) {
        keepOwnedTabs = true
        return authRequiredResult(plan, tab, inst.authUrl, actions)
      }
    }

    const alreadyConfigured = areCredentialsAlreadyConfigured(
      plan,
      appId,
      resolved.runCommand,
    )
    const keyResult = await resolvePrivateKeyPath(
      options,
      client,
      tab,
      plan,
      alreadyConfigured,
      resolved,
      actions,
    )
    if (keyResult.authUrl) {
      keepOwnedTabs = true
      return authRequiredResult(plan, tab, keyResult.authUrl, actions)
    }
    downloadedPemPath = keyResult.downloadedPemPath

    const installationId = await verifyAndWireIfPemPresent({
      plan,
      appId,
      pemPath: keyResult.pemPath,
      alreadyConfigured,
      resolved,
      deps,
      actions,
    })

    return {
      ok: true,
      status: 'configured',
      dryRun: false,
      role: plan.role,
      repo: plan.repo,
      appSlug: plan.appSlug,
      appId,
      installationId,
      appIdVariable: plan.appIdVariable,
      privateKeySecret: plan.privateKeySecret,
      tab,
      plan,
      actions,
    }
  } finally {
    cleanupBrowseSession(
      client,
      ownedTabs,
      keepOwnedTabs,
      downloadedPemPath,
      Boolean(options.keepPem),
      resolved.removeFile,
    )
  }
}

export interface BotRoleCliDefaults {
  readonly defaultRepo: string
  readonly defaultPrefix: string
  readonly defaultOrganization: boolean
  readonly groupName: string
}

export interface ParsedBotCliArgs {
  readonly options: BotSetupOptions
  readonly json: boolean
}

export function parseBotCliArgs(
  role: BotRole,
  argv: readonly string[],
  defaults: BotRoleCliDefaults,
): ParsedBotCliArgs {
  const { values } = parseArgs({
    args: argv.filter(arg => arg !== '--'),
    options: {
      repo: { type: 'string' },
      prefix: { type: 'string' },
      organization: { type: 'boolean' },
      personal: { type: 'boolean' },
      'app-name': { type: 'string' },
      'app-slug': { type: 'string' },
      pem: { type: 'string' },
      downloads: { type: 'string' },
      'browse-bin': { type: 'string' },
      tab: { type: 'string' },
      apply: { type: 'boolean', default: false },
      'dry-run': { type: 'boolean', default: false },
      preview: { type: 'boolean', default: false },
      'keep-pem': { type: 'boolean', default: false },
      'rotate-key': { type: 'boolean', default: false },
      'skip-install': { type: 'boolean', default: false },
      'skip-key': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
  })
  if (values.organization && values.personal) {
    throw new Error('Cannot pass both --organization and --personal.')
  }
  let tab: number | undefined
  if (values.tab !== undefined) {
    if (!/^\d+$/.test(values.tab)) {
      throw new Error(`Invalid --tab ID "${values.tab}". Expected integer.`)
    }
    tab = Number(values.tab)
  }
  const effectiveApply =
    Boolean(values.apply) && !values['dry-run'] && !values.preview
  const organization = values.personal
    ? false
    : values.organization
      ? true
      : effectiveApply
        ? undefined
        : defaults.defaultOrganization
  return {
    json: Boolean(values.json),
    options: {
      role,
      repo: values.repo ?? defaults.defaultRepo,
      prefix: values.prefix ?? defaults.defaultPrefix,
      organization,
      appName: values['app-name'],
      appSlug: values['app-slug'],
      pemPath: values.pem,
      downloadsDir: values.downloads,
      browseBin: values['browse-bin'],
      tab,
      apply: Boolean(values.apply),
      dryRun: Boolean(values['dry-run']),
      preview: Boolean(values.preview),
      keepPem: Boolean(values['keep-pem']),
      rotateKey: Boolean(values['rotate-key']),
      skipInstall: Boolean(values['skip-install']),
      skipKey: Boolean(values['skip-key']),
      groupName: defaults.groupName,
    },
  }
}

export function formatBotSetupResult(result: BotSetupResult): string {
  const lines = [
    `[${result.status}] ${BOT_ROLE_SPECS[result.role].label} (${result.appSlug}) for ${result.repo}`,
    `  App ID variable:    ${result.appIdVariable}${result.appId ? `=${result.appId}` : ''}`,
    `  Private key secret: ${result.privateKeySecret}`,
    `  Permissions:        ${JSON.stringify(result.plan.installationPermissions)}`,
    `  Registration URL:   ${result.plan.registrationUrl}`,
  ]
  if (result.nextStep) {
    lines.push(`  Next step:          ${result.nextStep}`)
  }
  for (const action of result.actions) {
    lines.push(`  - ${action}`)
  }
  if (result.dryRun) {
    lines.push('  Planned steps:')
    for (const [index, step] of result.plan.steps.entries()) {
      lines.push(`    ${index + 1}. ${step}`)
    }
  }
  return lines.join('\n')
}

export async function runBotRoleCli(
  role: BotRole,
  argv: readonly string[],
  defaults: BotRoleCliDefaults,
  deps: BotSetupDeps = {},
): Promise<number> {
  const { options, json } = parseBotCliArgs(role, argv, defaults)
  const result = await provisionBotApp(options, deps)
  if (json) {
    console.log(JSON.stringify(result, null, 2))
  } else {
    console.log(formatBotSetupResult(result))
  }
  return result.ok ? 0 : 1
}
