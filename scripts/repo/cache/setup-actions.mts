import { execFileSync } from 'node:child_process'
import { createInterface } from 'node:readline/promises'
import { parseArgs } from 'node:util'

const { values } = parseArgs({
  options: {
    workflow: { type: 'string' },
    bots: { type: 'boolean' },
    cache: { type: 'string' },
    browser: { type: 'string', default: 'system' },
    preview: { type: 'boolean' },
    help: { type: 'boolean' },
  },
})
const usage =
  'pnpm run setup:actions --workflow OWNER/REPO [--bots | --cache OWNER/REPO] [--browser system|agent-browser] [--preview]'
if (values.help) {
  console.log(usage)
  process.exit(0)
}
const workflow = values.workflow
const cache = values.cache ?? workflow
const repo = /^[a-z0-9][a-z0-9-]*\/[a-z0-9_-][a-z0-9_.-]*$/i
if (
  (values.bots && values.cache !== undefined) ||
  !workflow ||
  !cache ||
  !repo.test(workflow) ||
  !repo.test(cache) ||
  !['system', 'agent-browser'].includes(values.browser)
) {
  throw new Error(usage)
}

function metadata(name: string) {
  const data = JSON.parse(
    execFileSync('gh', ['api', 'repos/' + name], { encoding: 'utf8' }),
  )
  if (data.visibility !== 'private') {
    throw new Error(name + ' must be private.')
  }
  return data
}
const target = metadata(workflow)
const source = cache === workflow ? target : metadata(cache)
const steps: Array<[string, string, boolean?]> = []
const base = 'https://github.com/'
const settings = '/settings/variables/actions'
if (values.bots) {
  const apps =
    target.owner.type === 'Organization'
      ? base + 'organizations/' + target.owner.login + '/settings/apps'
      : base + 'settings/apps'
  for (const role of ['PR', 'RELEASE']) {
    const prefix = 'AIAH_' + role + '_BOT'
    const permissions =
      role === 'PR' ? 'Contents and Pull requests' : 'Contents'
    steps.push(
      [
        apps + '/new',
        `Create @${target.owner.login}/${role.toLowerCase()}-bot. Use the repository URL as homepage, disable webhooks, and choose Only on this account. Grant repository ` +
          permissions +
          ' read and write. Leave other optional permissions disabled.',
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
} else {
  steps.push([
    base + cache + settings,
    'Set AIAH_GEMMA_RUNNER to your Linux x64 runner label and AIAH_GEMMA_BASE_IMAGE to your pinned Node slim image digest.',
  ])
  if (source.id !== target.id) {
    const apps =
      source.owner.type === 'Organization'
        ? base + 'organizations/' + source.owner.login + '/settings/apps'
        : base + 'settings/apps'
    steps.push(
      [
        apps + '/new',
        'Register the app as ' +
          source.owner.login +
          '. Use the repository URL as homepage, disable webhooks, choose Contents read-only and Only on this account.',
      ],
      [
        apps,
        'Open the new app. Choose Install App, Only select repositories, then ' +
          cache +
          '.',
      ],
      [
        apps,
        'In app settings, note the numeric App ID and generate a private key.',
        true,
      ],
      [
        base + workflow + '/settings/secrets/actions',
        'Add AIAH_GITHUB_APP_ID and AIAH_GITHUB_APP_PRIVATE_KEY as repository Actions secrets. Enter the PEM directly in GitHub.',
        true,
      ],
      [
        base + workflow + settings,
        'Set AIAH_GITHUB_CACHE_REPOSITORY to ' +
          cache +
          ' and AIAH_GEMMA_RUNNER to the consumer runner label.',
      ],
    )
  }
  steps.push(
    [
      base + cache + '/actions/workflows/gemma-prebake.yml',
      'Run on the default branch. Wait for success and copy release_tag and manifest_sha256 from the summary.',
    ],
    [
      base + workflow + '/actions/workflows/gemma-consume.yml',
      'Run on the default branch using that tag and digest. Check the offline inference and scenario results.',
    ],
  )
}
for (const [url, task] of steps) {
  console.log(task + '\n' + url + '\n')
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
