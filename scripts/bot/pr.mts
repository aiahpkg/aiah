import process from 'node:process'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { runBotRoleCli } from './app-setup.mts'
import type { BotRoleCliDefaults, BotSetupDeps } from './app-setup.mts'

export const PR_BOT_DEFAULTS: BotRoleCliDefaults = {
  defaultRepo: 'aiahpkg/aiah',
  defaultPrefix: 'AIAH',
  defaultOrganization: true,
  groupName: 'Aiah PR Bot',
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Register, install, key-generate, and wire the least-privilege pr-bot GitHub App (Contents: Read/write, Pull requests: Read/write) via OpenCode browse and gh.',
  help: [
    'Usage: node scripts/bot/pr.mts [--repo OWNER/REPO] [--prefix ENV_PREFIX] [--organization | --personal] [--app-name NAME] [--app-slug SLUG] [--pem FILE] [--downloads DIR] [--browse-bin PATH] [--tab ID] [--apply | --dry-run | --preview] [--keep-pem] [--rotate-key] [--skip-install] [--skip-key] [--json]',
    '',
    'Defaults to dry-run/preview unless --apply is passed.',
  ].join('\n'),
  category: 'setup',
  tags: ['bot', 'pr-bot', 'github-app', 'browse', 'setup', 'secrets'],
  examples: [
    'node scripts/bot/pr.mts --dry-run --json',
    'node scripts/bot/pr.mts --repo aiahpkg/aiah --prefix AIAH --apply',
  ],
  json: 'native',
  mutates: true,
}

export function main(
  argv = process.argv.slice(2),
  deps?: BotSetupDeps,
): Promise<number> {
  return runBotRoleCli('pr', argv, PR_BOT_DEFAULTS, deps)
}

if (isMainModule(import.meta.url)) {
  void runMain(() => main(), SCRIPT_META)
}
