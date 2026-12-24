import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { describe, expect, it, vi } from 'vitest'

import {
  AVATAR_VARIANTS,
  generateAvatars,
  main as avatarsMain,
  renderOptimizedAvatarSvg,
} from '../../../scripts/bot/avatars.mts'

describe('bot SVG avatars generator', () => {
  it('optimizes all 5 variants with prefixed IDs, 512x512 viewBox, and cobalt neck shadow lip', () => {
    expect(AVATAR_VARIANTS.map(v => v.file)).toEqual([
      'aiah-bot-avatar.svg',
      'aiah-bot-mark.svg',
      'aiah-pr-bot-avatar.svg',
      'aiah-release-bot-avatar.svg',
      'aiah-check-bot-avatar.svg',
    ])

    for (const spec of AVATAR_VARIANTS) {
      const rendered = renderOptimizedAvatarSvg(spec)
      expect(rendered.optimizedBytes).toBeLessThan(rendered.rawBytes)
      expect(rendered.svg).toContain('viewBox="0 0 512 512"')
      expect(rendered.svg).toContain(`id="${spec.id}-`)
      // Preserve the cobalt neck shadow lip on every generated avatar and full mark.
      expect(rendered.svg).toContain(
        'M294 206c22-18 42-40 52-56l38 12-2 60-76-4Z',
      )
    }
  })

  it('matches committed assets/aiah-*.svg files with zero drift', async () => {
    const check = await generateAvatars({ check: true })
    expect(check.ok).toBe(true)
    expect(check.files).toHaveLength(5)
    for (const item of check.files) {
      expect(item.changed).toBe(false)
      expect(readFileSync(item.path, 'utf8')).toContain(
        'M294 206c22-18 42-40 52-56l38 12-2 60-76-4Z',
      )
    }
  })

  it('supports dry-run, writing, idempotent re-run, check drift, and CLI JSON output', async () => {
    const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'aiah-bot-avatars-'))
    try {
      const dry = await generateAvatars({ outDir: tmpDir, dryRun: true })
      expect(dry.ok).toBe(true)
      expect(dry.files.every(f => f.changed)).toBe(true)
      expect(existsSync(path.join(tmpDir, 'aiah-bot-avatar.svg'))).toBe(false)

      const missingCheck = await generateAvatars({
        outDir: tmpDir,
        check: true,
      })
      expect(missingCheck.ok).toBe(false)

      const wrote = await generateAvatars({ outDir: tmpDir })
      expect(wrote.ok).toBe(true)
      expect(wrote.files.every(f => f.changed)).toBe(true)
      expect(existsSync(path.join(tmpDir, 'aiah-bot-avatar.svg'))).toBe(true)

      const second = await generateAvatars({ outDir: tmpDir })
      expect(second.ok).toBe(true)
      expect(second.files.every(f => !f.changed)).toBe(true)

      const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {})
      try {
        const code = await avatarsMain([
          '--',
          '--out-dir',
          tmpDir,
          '--check',
          '--json',
        ])
        expect(code).toBe(0)
        const parsed = JSON.parse(String(logSpy.mock.calls[0]?.[0])) as {
          ok: boolean
          files: unknown[]
        }
        expect(parsed.ok).toBe(true)
        expect(parsed.files).toHaveLength(5)
      } finally {
        logSpy.mockRestore()
      }

      await expect(avatarsMain(['--out-dir'])).rejects.toThrow(
        '--out-dir requires a directory path',
      )
      await expect(avatarsMain(['--out-dir='])).rejects.toThrow(
        '--out-dir requires a directory path',
      )
      await expect(avatarsMain(['--out-dir', '--json'])).rejects.toThrow(
        '--out-dir requires a directory path',
      )
      await expect(avatarsMain(['--bogus'])).rejects.toThrow(
        'Unknown argument: --bogus',
      )
    } finally {
      rmSync(tmpDir, { recursive: true, force: true })
    }
  })
})
