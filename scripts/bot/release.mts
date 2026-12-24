import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { runBotRoleCli } from './app-setup.mts'
import type { BotRoleCliDefaults, BotSetupDeps } from './app-setup.mts'

export const RELEASE_BOT_DEFAULTS: BotRoleCliDefaults = {
  defaultRepo: 'aiahpkg/aiah',
  defaultPrefix: 'AIAH',
  defaultOrganization: true,
  groupName: 'Aiah Release Bot',
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Register, install, key-generate, and wire the least-privilege release-bot GitHub App (Contents: Read/write) via OpenCode browse and gh.',
  help: [
    'Usage: node scripts/bot/release.mts [--repo OWNER/REPO] [--prefix ENV_PREFIX] [--organization | --personal] [--app-name NAME] [--app-slug SLUG] [--pem FILE] [--downloads DIR] [--browse-bin PATH] [--tab ID] [--apply | --dry-run | --preview] [--keep-pem] [--rotate-key] [--skip-install] [--skip-key] [--json]',
    '',
    'Defaults to dry-run/preview unless --apply is passed.',
  ].join('\n'),
  category: 'setup',
  tags: ['bot', 'release-bot', 'github-app', 'browse', 'setup', 'secrets'],
  examples: [
    'node scripts/bot/release.mts --dry-run --json',
    'node scripts/bot/release.mts --repo aiahpkg/aiah --prefix AIAH --apply',
  ],
  json: 'native',
  mutates: true,
}

export function main(
  argv = process.argv.slice(2),
  deps?: BotSetupDeps,
): Promise<number> {
  return runBotRoleCli('release', argv, RELEASE_BOT_DEFAULTS, deps)
}

if (isMainModule(import.meta.url)) {
  void runMain(() => main(), SCRIPT_META)
}
