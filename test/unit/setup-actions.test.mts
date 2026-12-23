import {
  createAnimatedSvg,
  createTerminal,
  screenshotSvg,
} from '@termless/core'
import { createXtermBackend } from '@termless/xtermjs'
import { afterEach, expect, it, vi } from 'vitest'

const { execute, question, close } = vi.hoisted(() => ({
  execute: vi.fn(),
  question: vi.fn(),
  close: vi.fn(),
}))
vi.mock('node:child_process', () => ({ execFileSync: execute }))
vi.mock('node:readline/promises', () => ({
  createInterface: () => ({ question, close }),
}))

const originalArgv = process.argv
function wizard(args: string[] = []) {
  vi.resetModules()
  process.argv = [
    'node',
    'setup-actions.mts',
    '--workflow',
    'sample/tools',
    '--bots',
    '--browser',
    'agent-browser',
    ...args,
  ]
  vi.spyOn(process, 'stdin', 'get').mockReturnValue({
    isTTY: true,
  } as NodeJS.ReadStream)
  return import('../../scripts/setup-actions.mts')
}

function repository(type = 'Organization', visibility = 'private') {
  execute.mockImplementation((bin: string) =>
    bin === 'gh'
      ? JSON.stringify({
          owner: { login: 'sample', type },
          visibility,
          id: 1,
        })
      : undefined,
  )
}

afterEach(() => {
  process.argv = originalArgv
})

it.each([
  ['User', 'https://github.com/settings/apps/new'],
  ['Organization', 'https://github.com/organizations/sample/settings/apps/new'],
])(
  'previews separate credentials and least privilege for a %s',
  async (type, url) => {
    repository(type)
    const log = vi.spyOn(console, 'log').mockImplementation(() => {})
    await wizard(['--preview'])
    const steps = log.mock.calls.map(([line]) => line)
    expect(steps.join('\n')).toMatchSnapshot()
    expect(steps).toHaveLength(15)
    expect(steps[0]).toContain('Contents and Pull requests read and write.')
    expect(steps[5]).toContain('Contents read and write.')
    expect(steps[5]).not.toContain('Pull requests')
    expect(steps[10]).toContain('Administration and Variables read-only.')
    expect(steps[10]).not.toContain('read and write')
    for (const [index, role] of [
      [0, 'PR'],
      [5, 'RELEASE'],
      [10, 'CHECK'],
    ] as const) {
      expect(steps[index]).toContain(url)
      expect(steps[index + 1]).toContain(
        'Only select repositories: sample/tools',
      )
      expect(steps[index + 3]).toContain('AIAH_' + role + '_BOT_PRIVATE_KEY')
      expect(steps[index + 4]).toContain('AIAH_' + role + '_BOT_APP_ID')
    }
    expect(execute).toHaveBeenCalledTimes(1)
    expect(question).not.toHaveBeenCalled()
  },
)

it('refuses a public target by default, allows it with --allow-public, and rejects retired cache arguments', async () => {
  repository('User', 'public')
  await expect(wizard(['--preview'])).rejects.toThrow('must be private')
  await expect(wizard(['--cache', 'sample/cache'])).rejects.toThrow('--cache')
  expect(execute).toHaveBeenCalledTimes(1)

  repository('Organization', 'public')
  const log = vi.spyOn(console, 'log').mockImplementation(() => {})
  await wizard(['--allow-public', '--preview'])
  const steps = log.mock.calls.map(([line]) => line)
  expect(steps).toHaveLength(15)
  expect(steps[0]).toContain(
    'https://github.com/organizations/sample/settings/apps/new',
  )
  expect(execute).toHaveBeenCalledTimes(2)
})

it('quits before opening a page', async () => {
  repository()
  vi.spyOn(console, 'log').mockImplementation(() => {})
  question.mockResolvedValue('q')
  await wizard()
  expect(execute).toHaveBeenCalledTimes(1)
  expect(close).toHaveBeenCalledOnce()
})

it('captures the interactive bot walkthrough and routes private steps to the system browser', async () => {
  repository()
  const term = createTerminal({
    backend: createXtermBackend(),
    cols: 90,
    rows: 14,
  })
  const frames: Array<{ svg: string; duration: number }> = []
  const print = (text: string) => term.feed(text.replaceAll('\n', '\r\n'))
  vi.spyOn(console, 'log').mockImplementation(text => print(text + '\n'))
  question.mockImplementation(async (prompt: string) => {
    print(prompt)
    if (prompt.startsWith('Enter to open')) {
      await term.waitFor('or q to stop:')
      frames.push({ svg: screenshotSvg(term, { padding: 12 }), duration: 1500 })
    }
    print('\n')
    return ''
  })
  try {
    await wizard()
    const pages = execute.mock.calls.slice(1)
    expect(pages).toHaveLength(15)
    expect(pages.map(([bin]) => bin === 'agent-browser')).toEqual([
      true,
      true,
      false,
      false,
      true,
      true,
      true,
      false,
      false,
      true,
      true,
      true,
      false,
      false,
      true,
    ])
    expect(frames).toHaveLength(15)
    await expect(frames[0]!.svg).toMatchFileSnapshot(
      '../snapshots/termless/pr-bot.svg',
    )
    await expect(frames[5]!.svg).toMatchFileSnapshot(
      '../snapshots/termless/release-bot.svg',
    )
    await expect(frames[10]!.svg).toMatchFileSnapshot(
      '../snapshots/termless/check-bot.svg',
    )
    // Termless 0.11 embeds a font in the animation and separates CSS keyframes
    // with semicolons. Use the system font and valid keyframe separators.
    const animation = createAnimatedSvg(frames)
      .replace(/<style[^>]*>\s*@font-face[\s\S]*?<\/style>/g, '')
      .replace(/}\s*;\s*(?=\d+(?:\.\d+)?%\s*\{)/g, '} ')
    await expect(animation).toMatchFileSnapshot(
      '../snapshots/termless/bot-setup-animated.svg',
    )
  } finally {
    await term.close()
  }
})
