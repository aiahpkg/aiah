import { execFileSync } from 'node:child_process'
import { createInterface } from 'node:readline/promises'
import { parseArgs } from 'node:util'

import { buildDescribePayload } from './_shared/cli.mts'
import type { ScriptMeta } from './_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Walk through least-privilege GitHub App bot setup for an Actions repository.',
  help: 'Usage: pnpm run setup:actions --workflow OWNER/REPO [--bots] [--allow-public] [--browser system|agent-browser] [--preview] [--json]',
  category: 'setup',
  tags: ['setup', 'actions', 'github', 'apps', 'bots'],
  npmScript: 'setup:actions',
  json: 'native',
  mutates: false,
}

const cliArgs = process.argv.slice(2).filter(arg => arg !== '--')
const wantsJson = cliArgs.includes('--json')
const usage =
  'pnpm run setup:actions --workflow OWNER/REPO [--bots] [--allow-public] [--browser system|agent-browser] [--preview]'

function failSetupActions(message: string): never | void {
  if (wantsJson) {
    console.log(
      JSON.stringify(
        {
          ok: false,
          verdict: 'error',
          errors: [message],
        },
        null,
        2,
      ),
    )
    process.exit(1)
  }
  throw new Error(message)
}

let values: {
  workflow?: string | undefined
  bots?: boolean | undefined
  'allow-public'?: boolean | undefined
  browser: string
  preview?: boolean | undefined
  describe?: boolean | undefined
  json?: boolean | undefined
  help?: boolean | undefined
}
try {
  values = parseArgs({
    args: cliArgs,
    options: {
      workflow: { type: 'string' },
      bots: { type: 'boolean' },
      'allow-public': { type: 'boolean' },
      browser: { type: 'string', default: 'system' },
      preview: { type: 'boolean' },
      describe: { type: 'boolean' },
      json: { type: 'boolean' },
      help: { type: 'boolean' },
    },
  }).values
} catch (error) {
  const message = error instanceof Error ? error.message : String(error)
  failSetupActions(message)
  throw error
}
if (values.describe) {
  const output = values.json
    ? JSON.stringify(buildDescribePayload(SCRIPT_META))
    : SCRIPT_META.describe!
  console.log(output)
  process.exit(0)
}
if (values.help) {
  console.log(usage)
  process.exit(0)
}
const workflow = values.workflow
const repo = /^[a-z0-9][a-z0-9-]*\/[a-z0-9_-][a-z0-9_.-]*$/i
if (
  !workflow ||
  !repo.test(workflow) ||
  !['system', 'agent-browser'].includes(values.browser)
) {
  failSetupActions(usage)
  throw new Error(usage)
}

function metadata(name: string) {
  const data = JSON.parse(
    execFileSync('gh', ['api', 'repos/' + name], { encoding: 'utf8' }),
  )
  if (data.visibility !== 'private' && !values['allow-public']) {
    failSetupActions(name + ' must be private.')
    throw new Error(name + ' must be private.')
  }
  return data
}
const target = metadata(workflow)
const steps: Array<[string, string, boolean?]> = []
const base = 'https://github.com/'
const settings = '/settings/variables/actions'
const apps =
  target.owner.type === 'Organization'
    ? base + 'organizations/' + target.owner.login + '/settings/apps'
    : base + 'settings/apps'
for (const role of ['PR', 'RELEASE', 'CHECK'] as const) {
  const prefix = 'AIAH_' + role + '_BOT'
  const permissions =
    role === 'PR'
      ? 'Contents and Pull requests read and write.'
      : role === 'RELEASE'
        ? 'Contents read and write.'
        : 'Administration and Variables read-only.'
  steps.push(
    [
      apps + '/new',
      `Create @${target.owner.login}/${role.toLowerCase()}-bot. Use the repository URL as homepage, disable webhooks, and choose Only on this account. Grant repository ` +
        permissions +
        ' Leave other optional permissions disabled.',
    ],
    [
      apps,
      'Install the ' +
        role +
        ' bot on Only select repositories: ' +
        workflow +
        '.',
    ],
    [
      apps,
      `Get the owner’s photo with gh api users/${target.owner.login} --jq .avatar_url. Under Display information, upload the photo with a large outlined 🤖 in the lower right. Match Badge background color to the image edge. Record the numeric App ID and generate a private key for this bot.`,
      true,
    ],
    [
      base + workflow + '/settings/secrets/actions',
      'Set ' + prefix + '_PRIVATE_KEY to this bot’s PEM.',
      true,
    ],
    [
      base + workflow + settings,
      'Set ' + prefix + '_APP_ID to this bot’s numeric App ID.',
    ],
  )
}
if (values.json && values.preview) {
  console.log(
    JSON.stringify(
      {
        ok: true,
        verdict: 'preview',
        workflow,
        steps: steps.map(([url, task, sensitive]) => ({
          url,
          task,
          sensitive: Boolean(sensitive),
        })),
        errors: [],
      },
      null,
      2,
    ),
  )
} else {
  for (const [url, task] of steps) {
    console.log(task + '\n' + url + '\n')
  }
}
if (!values.preview) {
  if (!process.stdin.isTTY) {
    throw new Error('Use --preview outside an interactive terminal.')
  }
  const terminal = createInterface({
    input: process.stdin,
    output: process.stdout,
  })
  try {
    for (const [url, task, sensitive] of steps) {
      console.log(task)
      const answer = await terminal.question(
        'Enter to open this page, or q to stop: ',
      )
      if (answer.trim().toLowerCase() === 'q') {
        break
      }
      if (values.browser === 'agent-browser' && !sensitive) {
        execFileSync('agent-browser', ['--headed', 'open', url], {
          stdio: 'inherit',
        })
      } else {
        const opener =
          process.platform === 'darwin'
            ? 'open'
            : process.platform === 'win32'
              ? 'rundll32.exe'
              : 'xdg-open'
        execFileSync(
          opener,
          process.platform === 'win32'
            ? ['url.dll,FileProtocolHandler', url]
            : [url],
          { stdio: 'inherit' },
        )
      }
      await terminal.question('Press Enter when this step is complete. ')
    }
  } finally {
    terminal.close()
  }
}
