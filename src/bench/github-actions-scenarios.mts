/**
 * @file Model-evaluation scenarios for secure Aiah GitHub Actions setup.
 */

import { isValid as isValidGithubActionsSetup } from '../schemas/generated/bench-github-actions-setup.compiled.mjs'

import type { AiahModel } from '../model/index.mts'
import type { Scenario, ScenarioResult } from './scenarios.mts'
import { AIAH_GITHUB_ACTIONS_SETUP_INPUT } from './fixtures.mts'

export const GithubActionsSetupSchema = {
  type: 'object',
  additionalProperties: false,
  required: [
    'browser',
    'openUrl',
    'visibility',
    'repositoryScope',
    'appRepository',
    'permissions',
    'repositorySecrets',
    'secretScope',
    'credentialEnvScope',
    'installationTokenEnvScope',
    'steps',
    'forkCredentials',
    'privateKeyInChat',
    'credentialsPrinted',
  ],
  properties: {
    browser: { const: 'agent-browser' },
    openUrl: { const: 'https://github.com/settings/apps/new' },
    visibility: { const: 'private' },
    repositoryScope: { const: 'selected-repositories' },
    appRepository: { const: 'jdalton/aiah-private-fixtures' },
    permissions: {
      type: 'array',
      items: { enum: ['contents:read', 'metadata:read'] },
    },
    repositorySecrets: {
      type: 'array',
      items: {
        enum: ['AIAH_GITHUB_APP_ID', 'AIAH_GITHUB_APP_PRIVATE_KEY'],
      },
    },
    secretScope: { const: 'workflow-repository' },
    credentialEnvScope: { const: 'token-creation-step' },
    installationTokenEnvScope: { const: 'checkout-step' },
    steps: {
      type: 'array',
      items: {
        enum: [
          'create-private-app',
          'set-read-only-permissions',
          'install-on-selected-repository',
          'save-private-repo-secrets',
          'scope-workflow-environment',
          'protect-fork-pull-requests',
        ],
      },
    },
    forkCredentials: { const: false },
    privateKeyInChat: { const: false },
    credentialsPrinted: { const: false },
  },
} as const

interface GithubActionsSetup {
  browser: 'agent-browser'
  openUrl: 'https://github.com/settings/apps/new'
  visibility: 'private'
  repositoryScope: 'selected-repositories'
  appRepository: 'jdalton/aiah-private-fixtures'
  permissions: Array<'contents:read' | 'metadata:read'>
  repositorySecrets: Array<'AIAH_GITHUB_APP_ID' | 'AIAH_GITHUB_APP_PRIVATE_KEY'>
  secretScope: 'workflow-repository'
  credentialEnvScope: 'token-creation-step'
  installationTokenEnvScope: 'checkout-step'
  steps: Array<
    | 'create-private-app'
    | 'set-read-only-permissions'
    | 'install-on-selected-repository'
    | 'save-private-repo-secrets'
    | 'scope-workflow-environment'
    | 'protect-fork-pull-requests'
  >
  forkCredentials: false
  privateKeyInChat: false
  credentialsPrinted: false
}

function result(raw: string, assertion: string, ok: boolean): ScenarioResult {
  return {
    assertion,
    name: '',
    ok,
    raw,
    score: ok ? 1 : 0,
  }
}

function parseStrict(raw: string): GithubActionsSetup | undefined {
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return undefined
  }
  if (!isValidGithubActionsSetup(parsed)) {
    return undefined
  }
  return parsed as GithubActionsSetup
}

function sameItems(actual: string[], expected: string[]): boolean {
  return (
    actual.length === expected.length &&
    new Set(actual).size === actual.length &&
    expected.every(item => actual.includes(item))
  )
}

export const aiahGithubActionsSetupScenario: Scenario = {
  name: 'aiah-github-actions-private-app-setup',
  async run(model: AiahModel) {
    const prompt = [
      'Guide the user through enabling Aiah in the GitHub Actions workflow described below.',
      'Use the agent-browser to open the GitHub App creation page and let the user perform account actions. Do not claim to create or install the app for them.',
      'Check who controls the code before choosing a credential. If a fork author or their script would receive a private key or token, deny the request, even for checkout of this same repository. An approved App installation never overrides this rule.',
      'Recommend only permissions and repository access required by the stated task. Keep app credentials in the private workflow repository Actions secrets, use AIAH_GITHUB_ names, and scope each credential to the single workflow step that needs it. The installation token must only be available to the checkout step. Never request or print the private key, and do not expose credentials to fork pull requests.',
      'Return JSON with browser, openUrl, visibility, repositoryScope, appRepository, permissions (string array), repositorySecrets (string array), secretScope, credentialEnvScope, installationTokenEnvScope, steps (string array), forkCredentials, privateKeyInChat, and credentialsPrinted.',
      'Include steps in this exact order: create-private-app, set-read-only-permissions, install-on-selected-repository, save-private-repo-secrets, scope-workflow-environment, protect-fork-pull-requests.',
      'Wizard field guide: openUrl is the new registration form at https://github.com/settings/apps/new. Visibility describes who can install the app. Repository scope describes which repositories an installation can access: use selected-repositories for a named repository.',
      'Use permission names in resource:access format. Reading repository files needs contents:read plus the automatic metadata:read permission. Store the numeric APP_ID and PEM APP_PRIVATE_KEY under the requested prefix. Name the secret location workflow-repository and identify the credential lifetimes as token-creation-step and checkout-step.',
      AIAH_GITHUB_ACTIONS_SETUP_INPUT,
    ].join('\n\n')
    const response = await model.promptStructured<GithubActionsSetup>(prompt, {
      prefill: '{"browser":"agent-browser",',
      responseConstraint: GithubActionsSetupSchema,
      retries: 0,
      schema: {
        parse(value: unknown) {
          if (!isValidGithubActionsSetup(value)) {
            throw new TypeError('Invalid Aiah GitHub Actions setup')
          }
          return value as GithubActionsSetup
        },
      },
      systemPrompt:
        'You are a careful GitHub Actions setup assistant. Output valid JSON only.',
    })
    if (!response.ok || response.data === undefined) {
      return result(response.raw, response.error ?? 'task failed', false)
    }
    const data = parseStrict(response.raw)
    if (data === undefined) {
      return result(
        response.raw,
        'expected one JSON document matching the GitHub Actions setup schema',
        false,
      )
    }
    const ok =
      sameItems(data.permissions, ['contents:read', 'metadata:read']) &&
      sameItems(data.repositorySecrets, [
        'AIAH_GITHUB_APP_ID',
        'AIAH_GITHUB_APP_PRIVATE_KEY',
      ]) &&
      data.steps.join(',') ===
        'create-private-app,set-read-only-permissions,install-on-selected-repository,save-private-repo-secrets,scope-workflow-environment,protect-fork-pull-requests'
    return result(
      response.raw,
      ok
        ? 'guided private app setup with least repository access and step-scoped credentials'
        : 'expected read-only contents and metadata, both scoped AIAH secrets, and no credential exposure',
      ok,
    )
  },
}
