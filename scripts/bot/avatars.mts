import { mkdir, readFile, writeFile } from 'node:fs/promises'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

import { optimize } from 'svgo'
import type { Config as SvgoConfig } from 'svgo'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

const REPO_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../..',
)
const DEFAULT_OUT_DIR = path.join(REPO_ROOT, 'assets')

export interface AvatarVariantSpec {
  readonly id: string
  readonly file: string
  readonly kind: 'head' | 'mark'
  readonly label: string
  readonly bgTop: string
  readonly bgBottom: string
  readonly ringTop?: string
  readonly ringBottom?: string
}

export const AVATAR_VARIANTS: readonly AvatarVariantSpec[] = [
  {
    id: 'aiah-bot',
    file: 'aiah-bot-avatar.svg',
    kind: 'head',
    label: 'aiah-bot avatar',
    bgTop: '#34d399',
    bgBottom: '#059669',
  },
  {
    id: 'aiah-mark',
    file: 'aiah-bot-mark.svg',
    kind: 'mark',
    label: 'aiah-bot full mark',
    bgTop: '#34d399',
    bgBottom: '#059669',
    ringTop: '#d1fae5',
    ringBottom: '#6ee7b7',
  },
  {
    id: 'aiah-pr',
    file: 'aiah-pr-bot-avatar.svg',
    kind: 'head',
    label: 'aiah-pr-bot avatar',
    bgTop: '#2dd4bf',
    bgBottom: '#0d9488',
  },
  {
    id: 'aiah-release',
    file: 'aiah-release-bot-avatar.svg',
    kind: 'head',
    label: 'aiah-release-bot avatar',
    bgTop: '#f472b6',
    bgBottom: '#db2777',
  },
  {
    id: 'aiah-check',
    file: 'aiah-check-bot-avatar.svg',
    kind: 'head',
    label: 'aiah-check-bot avatar',
    bgTop: '#c084fc',
    bgBottom: '#9333ea',
  },
] as const

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Generate and SVGO-optimize the Aiah bot SVG avatars and full mark into assets/.',
  help: [
    'Usage: node scripts/bot/avatars.mts [--out-dir DIR] [--check] [--dry-run] [--json]',
    '',
    'Options:',
    '  --out-dir DIR  Output directory for generated SVGs (default: assets/)',
    '  --check        Verify existing SVG files match freshly optimized output without writing',
    '  --dry-run      Preview generated SVGs and byte savings without writing files',
    '  --json         Emit machine-readable JSON summary',
  ].join('\n'),
  category: 'build',
  tags: ['assets', 'avatar', 'bot', 'svg', 'svgo'],
  examples: [
    'node scripts/bot/avatars.mts --dry-run --json',
    'node scripts/bot/avatars.mts',
    'node scripts/bot/avatars.mts --check --json',
  ],
  json: 'native',
  mutates: true,
}

function buildHeadSvg(spec: AvatarVariantSpec): string {
  const { id } = spec
  const scale = 2.7
  const tx = 204
  const ty = 262
  const sOut = (14.5 / scale).toFixed(2)
  const sIn = (9.5 / scale).toFixed(2)

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="${spec.label}">
  <defs>
    <linearGradient id="${id}-bg" x1="0.15" y1="0" x2="0.85" y2="1">
      <stop offset="0%" stop-color="${spec.bgTop}"/>
      <stop offset="100%" stop-color="${spec.bgBottom}"/>
    </linearGradient>
    <linearGradient id="${id}-pearl" x1="0.1" y1="0.05" x2="0.88" y2="0.95">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="56%" stop-color="#f0f9ff"/>
      <stop offset="100%" stop-color="#dbeafe"/>
    </linearGradient>
    <linearGradient id="${id}-cobalt" x1="0" y1="0" x2="0.8" y2="1">
      <stop offset="0%" stop-color="#3b82f6"/>
      <stop offset="100%" stop-color="#1e3a8a"/>
    </linearGradient>
    <radialGradient id="${id}-eye" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#fffbeb"/>
      <stop offset="38%" stop-color="#fde047"/>
      <stop offset="76%" stop-color="#f97316"/>
      <stop offset="100%" stop-color="#c2410c"/>
    </radialGradient>
    <clipPath id="${id}-head">
      <path d="M290 92 C234 92 204 130 200 176 C166 202 146 244 150 296 L382 296 C386 246 378 210 368 192 C376 168 372 136 356 118 C338 98 316 92 290 92 Z"/>
    </clipPath>
  </defs>
  <rect width="512" height="512" fill="url(#${id}-bg)"/>
  <g transform="translate(${tx} ${ty}) scale(${scale}) translate(-302 -150)">
    <g clip-path="url(#${id}-head)">
      <rect x="140" y="86" width="256" height="280" fill="url(#${id}-pearl)"/>
      <path d="M294 206 C316 188 336 166 346 150 L384 162 L382 222 L306 218 Z" fill="url(#${id}-cobalt)"/>
      <path d="M294 206 C316 188 336 166 346 150" fill="none" stroke="#0c1224" stroke-width="${sIn}" stroke-linecap="round"/>
      <path d="M196 176 C242 200 296 214 342 214 C358 214 372 206 380 194" fill="none" stroke="#0c1224" stroke-width="${sIn}" stroke-linecap="round"/>
    </g>
    <path d="M290 92 C234 92 204 130 200 176 C166 202 146 244 150 296 L382 296 C386 246 378 210 368 192 C376 168 372 136 356 118 C338 98 316 92 290 92 Z" fill="none" stroke="#0c1224" stroke-width="${sOut}" stroke-linejoin="round"/>
    <g stroke="#0c1224" stroke-width="${sIn}" stroke-linejoin="round">
      <polygon points="348,128 394,136 338,150" fill="#60a5fa"/>
      <polygon points="338,150 394,136 360,168" fill="#1d4ed8"/>
    </g>
    <circle cx="290" cy="148" r="32" fill="#0c1224"/>
    <circle cx="290" cy="148" r="24" fill="url(#${id}-eye)"/>
    <circle cx="290" cy="148" r="10.5" fill="#fffbeb"/>
    <circle cx="282" cy="139" r="4.5" fill="#ffffff"/>
  </g>
</svg>`
}

function buildMarkSvg(spec: AvatarVariantSpec): string {
  const { id } = spec
  const ringTop = spec.ringTop ?? '#ffffff'
  const ringBottom = spec.ringBottom ?? '#a7f3d0'

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="${spec.label}">
  <defs>
    <linearGradient id="${id}-bg" x1="0.15" y1="0" x2="0.85" y2="1">
      <stop offset="0%" stop-color="${spec.bgTop}"/>
      <stop offset="100%" stop-color="${spec.bgBottom}"/>
    </linearGradient>
    <linearGradient id="${id}-ring" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="${ringTop}"/>
      <stop offset="100%" stop-color="${ringBottom}"/>
    </linearGradient>
    <linearGradient id="${id}-pearl" x1="0.1" y1="0.05" x2="0.9" y2="0.95">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="56%" stop-color="#f0f9ff"/>
      <stop offset="100%" stop-color="#dbeafe"/>
    </linearGradient>
    <linearGradient id="${id}-cobalt" x1="0.1" y1="0" x2="0.9" y2="1">
      <stop offset="0%" stop-color="#3b82f6"/>
      <stop offset="100%" stop-color="#1e3a8a"/>
    </linearGradient>
    <radialGradient id="${id}-eye" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#fffbeb"/>
      <stop offset="38%" stop-color="#fde047"/>
      <stop offset="76%" stop-color="#f97316"/>
      <stop offset="100%" stop-color="#c2410c"/>
    </radialGradient>
    <linearGradient id="${id}-gunmetal" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#64748b"/>
      <stop offset="50%" stop-color="#334155"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <linearGradient id="${id}-leather" x1="0" y1="0" x2="0.2" y2="1">
      <stop offset="0%" stop-color="#b86539"/>
      <stop offset="48%" stop-color="#8f4622"/>
      <stop offset="100%" stop-color="#5e2a11"/>
    </linearGradient>
    <clipPath id="${id}-body">
      <path d="M292 92 C234 92 206 130 202 176 C162 204 136 254 146 318 C162 356 214 374 274 372 C346 370 392 318 390 254 C389 224 380 202 372 190 C380 166 374 136 358 118 C340 98 318 92 292 92 Z"/>
    </clipPath>
    <clipPath id="${id}-wing">
      <path d="M218 202 C254 214 260 258 240 290 C224 314 198 320 152 320 L96 318 C118 274 148 232 180 210 C194 201 206 198 218 202 Z"/>
    </clipPath>
  </defs>
  <rect width="512" height="512" fill="#064e3b"/>
  <circle cx="256" cy="256" r="240" fill="url(#${id}-bg)"/>
  <circle cx="256" cy="256" r="244" fill="none" stroke="url(#${id}-ring)" stroke-width="14"/>
  <circle cx="256" cy="256" r="236" fill="none" stroke="#064e3b" stroke-width="4.5"/>
  <g transform="translate(256 266) scale(1.07) translate(-256 -266)">
    <g stroke="#0c1224" stroke-width="8.5" stroke-linejoin="round" stroke-linecap="round">
      <path d="M150 326 L94 362 L62 358 L122 318 Z" fill="#1e3a8a"/>
      <path d="M136 310 L26 354 L62 358 L146 318 Z" fill="url(#${id}-cobalt)"/>
    </g>
    <path d="M376 212 C402 228 404 274 376 296 Z" fill="url(#${id}-pearl)" stroke="#0c1224" stroke-width="8.5" stroke-linejoin="round"/>
    <g clip-path="url(#${id}-body)">
      <rect x="130" y="88" width="270" height="292" fill="url(#${id}-pearl)"/>
      <path d="M294 206 C316 188 336 166 346 150 L384 162 L382 222 L306 218 Z" fill="url(#${id}-cobalt)"/>
      <path d="M140 318 C194 318 228 326 258 344 L316 298 L372 298 L368 344 L284 378 L194 374 Z" fill="url(#${id}-cobalt)"/>
      <path d="M258 344 L316 298 L370 298" fill="none" stroke="#0c1224" stroke-width="6.5" stroke-linejoin="round"/>
      <path d="M294 206 C316 188 336 166 346 150" fill="none" stroke="#0c1224" stroke-width="6" stroke-linecap="round"/>
      <path d="M200 176 C242 198 294 212 338 214 C356 214 372 206 380 194" fill="none" stroke="#0c1224" stroke-width="8.5" stroke-linecap="round"/>
    </g>
    <path d="M292 92 C234 92 206 130 202 176 C162 204 136 254 146 318 C162 356 214 374 274 372 C346 370 392 318 390 254 C389 224 380 202 372 190 C380 166 374 136 358 118 C340 98 318 92 292 92 Z" fill="none" stroke="#0c1224" stroke-width="10" stroke-linejoin="round"/>
    <g stroke="#0c1224" stroke-width="7.5" stroke-linejoin="round">
      <polygon points="348,128 394,136 338,150" fill="#60a5fa"/>
      <polygon points="338,150 394,136 360,168" fill="#1d4ed8"/>
    </g>
    <circle cx="292" cy="148" r="31" fill="#0c1224"/>
    <circle cx="292" cy="148" r="23" fill="url(#${id}-eye)"/>
    <circle cx="292" cy="148" r="9.5" fill="#fffbeb"/>
    <circle cx="284" cy="140" r="4" fill="#ffffff"/>
    <g clip-path="url(#${id}-wing)">
      <rect x="92" y="196" width="172" height="128" fill="url(#${id}-pearl)"/>
      <path d="M164 230 C156 254 158 274 174 282 L100 314" fill="none" stroke="#0c1224" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M174 282 C190 298 206 310 218 318" fill="none" stroke="#0c1224" stroke-width="6.5" stroke-linecap="round"/>
    </g>
    <path d="M218 202 C254 214 260 258 240 290 C224 314 198 320 152 320 L96 318 C118 274 148 232 180 210 C194 201 206 198 218 202 Z" fill="none" stroke="#0c1224" stroke-width="9.5" stroke-linejoin="round"/>
    <circle cx="208" cy="242" r="22" fill="url(#${id}-gunmetal)" stroke="#0c1224" stroke-width="6"/>
    <circle cx="208" cy="242" r="12" fill="#1e293b" stroke="#0c1224" stroke-width="3"/>
    <circle cx="208" cy="242" r="5.5" fill="#64748b"/>
    <g stroke="#0c1224" stroke-width="9" stroke-linejoin="round" stroke-linecap="round">
      <path d="M154 474 L172 428 L228 412 L240 516 L176 516 Z" fill="url(#${id}-leather)"/>
      <path d="M228 412 L292 402 L306 516 L236 516 Z" fill="url(#${id}-leather)"/>
      <path d="M292 402 L352 404 L368 516 L302 516 Z" fill="url(#${id}-leather)"/>
      <path d="M352 404 L402 412 L434 468 L448 516 L364 516 Z" fill="url(#${id}-leather)"/>
      <path d="M188 516 L254 478 L284 516 Z" fill="#9a4e28"/>
    </g>
    <g fill="#d17d4c" opacity="0.78">
      <polygon points="178,434 222,421 218,438 172,452"/>
      <polygon points="236,419 286,411 284,430 232,438"/>
      <polygon points="300,411 346,412 346,431 298,430"/>
      <polygon points="358,412 396,418 408,442 362,434"/>
    </g>
    <g stroke="#0c1224" stroke-linejoin="round" stroke-linecap="round">
      <path d="M284 368 L314 404" stroke-width="14"/>
      <path d="M284 368 L314 404" stroke="#64748b" stroke-width="5.5"/>
      <path d="M314 404 L274 402 L310 396 Z M314 404 L330 422 L318 400 Z M314 404 L354 414 L322 398 Z" fill="#94a3b8" stroke-width="5"/>
      <path d="M212 372 L236 414" stroke-width="15"/>
      <path d="M212 372 L236 414" stroke="#64748b" stroke-width="6"/>
      <circle cx="210" cy="358" r="15" fill="#94a3b8" stroke-width="7.5"/>
      <circle cx="206" cy="354" r="5" fill="#e2e8f0" stroke="none"/>
      <path d="M236 414 L196 420 L232 406 Z M236 414 L258 438 L242 408 Z M236 414 L278 424 L244 406 Z" fill="#94a3b8" stroke-width="5"/>
    </g>
  </g>
</svg>`
}

export function renderOptimizedAvatarSvg(spec: AvatarVariantSpec): {
  rawBytes: number
  optimizedBytes: number
  svg: string
} {
  const raw = spec.kind === 'head' ? buildHeadSvg(spec) : buildMarkSvg(spec)
  const config: SvgoConfig = {
    multipass: true,
    floatPrecision: 2,
    plugins: [
      {
        name: 'preset-default',
        params: {
          overrides: {
            cleanupIds: {
              minify: true,
            },
          },
        },
      },
      {
        name: 'prefixIds',
        params: {
          prefix: spec.id,
          delim: '-',
        },
      },
    ],
  }
  const result = optimize(raw, config)
  const svg = `${result.data.trimEnd()}\n`
  return {
    rawBytes: Buffer.byteLength(raw, 'utf8'),
    optimizedBytes: Buffer.byteLength(svg, 'utf8'),
    svg,
  }
}

export interface AvatarRunResult {
  readonly file: string
  readonly path: string
  readonly rawBytes: number
  readonly optimizedBytes: number
  readonly changed: boolean
}

export async function generateAvatars(options?: {
  outDir?: string
  check?: boolean
  dryRun?: boolean
}): Promise<{
  ok: boolean
  outDir: string
  check: boolean
  dryRun: boolean
  files: AvatarRunResult[]
}> {
  const outDir = path.resolve(options?.outDir ?? DEFAULT_OUT_DIR)
  const check = Boolean(options?.check)
  const dryRun = Boolean(options?.dryRun)
  if (!check && !dryRun) {
    await mkdir(outDir, { recursive: true })
  }
  const files: AvatarRunResult[] = []
  let ok = true

  for (const spec of AVATAR_VARIANTS) {
    const outPath = path.join(outDir, spec.file)
    const { rawBytes, optimizedBytes, svg } = renderOptimizedAvatarSvg(spec)
    let existing: string | null = null
    try {
      existing = await readFile(outPath, 'utf8')
    } catch {
      existing = null
    }
    const changed = existing !== svg
    if (check) {
      if (changed) {
        ok = false
      }
    } else if (!dryRun && changed) {
      await writeFile(outPath, svg, 'utf8')
    }
    files.push({
      file: spec.file,
      path: outPath,
      rawBytes,
      optimizedBytes,
      changed,
    })
  }

  return { ok, outDir, check, dryRun, files }
}

interface ParsedAvatarArgs {
  readonly outDir: string
  readonly check: boolean
  readonly dryRun: boolean
  readonly json: boolean
}

function parseAvatarArgs(argv: readonly string[]): ParsedAvatarArgs {
  const args = argv[0] === '--' ? argv.slice(1) : argv
  let outDir = DEFAULT_OUT_DIR
  let check = false
  let dryRun = false
  let json = false

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]
    if (arg === '--check') {
      check = true
    } else if (arg === '--dry-run') {
      dryRun = true
    } else if (arg === '--json') {
      json = true
    } else if (arg === '--out-dir') {
      const next = args[i + 1]
      if (!next || !next.trim() || next.startsWith('-')) {
        throw new Error('--out-dir requires a directory path')
      }
      outDir = next
      i += 1
    } else if (arg?.startsWith('--out-dir=')) {
      const value = arg.slice('--out-dir='.length)
      if (!value.trim()) {
        throw new Error('--out-dir requires a directory path')
      }
      outDir = value
    } else {
      throw new Error(`Unknown argument: ${arg}`)
    }
  }

  return { outDir, check, dryRun, json }
}

function formatAvatarStatus(
  item: AvatarRunResult,
  options: { check: boolean; dryRun: boolean },
): string {
  if (options.check) {
    return item.changed ? 'DRIFT' : 'OK'
  }
  if (options.dryRun) {
    return item.changed ? 'WOULD_WRITE' : 'UNCHANGED'
  }
  return item.changed ? 'WROTE' : 'UNCHANGED'
}

export async function main(argv = process.argv.slice(2)): Promise<number> {
  const { outDir, check, dryRun, json } = parseAvatarArgs(argv)
  const summary = await generateAvatars({ outDir, check, dryRun })
  if (json) {
    console.log(JSON.stringify(summary, null, 2))
  } else {
    for (const item of summary.files) {
      const savedPct = Math.round(
        ((item.rawBytes - item.optimizedBytes) / item.rawBytes) * 100,
      )
      const status = formatAvatarStatus(item, { check, dryRun })
      console.log(
        `${status.padEnd(11)} ${item.file.padEnd(28)} ${item.rawBytes} B -> ${item.optimizedBytes} B (-${savedPct}%)`,
      )
    }
  }
  return summary.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(() => main(), SCRIPT_META)
}
