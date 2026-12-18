import { appendFileSync, existsSync, readFileSync } from 'node:fs'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../../../_shared/cli.mts'
import type { ScriptMeta } from '../../../_shared/cli.mts'
import { renderRooflineStepSummary } from '../serve/roofline-report.mts'

interface RawGenerationLog {
  isa?: string
  input_tokens?: number
  reused_prefix_tokens?: number
  output_tokens?: number
  total_ms?: number
  prefix_wait_ms?: number
  warm_wait_ms?: number
  decode_tok_s?: number
  spec_events?: number
  spec_accepted_drafts?: number
  spec_accept_avg?: number
  draft_accepted?: number
  draft_drafted?: number
  draft_hit_pct?: number
  est_dram_gb_s?: number
  diff_trie_hits?: number
  phase_cycles?: {
    prefill?: number
    spec_verify?: number
    specVerify?: number
    mtp_draft?: number
    mtpDraft?: number
    attention?: number
    lm_head?: number
    lmHead?: number
    sampler_wait?: number
    sampler?: number
  }
}

type RooflineCall = Parameters<typeof renderRooflineStepSummary>[0][number]

function extractPhaseCycles(
  raw: RawGenerationLog['phase_cycles'],
): RooflineCall['phaseCycles'] {
  if (!raw || typeof raw !== 'object') {
    return undefined
  }
  return {
    prefill: raw.prefill,
    specVerify: raw.spec_verify ?? raw.specVerify,
    mtpDraft: raw.mtp_draft ?? raw.mtpDraft,
    attention: raw.attention,
    lmHead: raw.lm_head ?? raw.lmHead,
    sampler: raw.sampler_wait ?? raw.sampler,
  }
}

function extractProvenance(r: RawGenerationLog): RooflineCall['provenance'] {
  const diffTrieHits =
    typeof r.diff_trie_hits === 'number' ? r.diff_trie_hits : 0
  if (diffTrieHits <= 0) {
    return undefined
  }
  const accepted = r.draft_accepted ?? 0
  return {
    diffTrie: diffTrieHits,
    mtp: Math.max(0, accepted - diffTrieHits),
    target: Math.max(
      0,
      (r.output_tokens ?? 0) - Math.max(accepted, diffTrieHits),
    ),
  }
}

function parseSingleGenerationRecord(r: RawGenerationLog): RooflineCall {
  const totalMs = r.total_ms ?? 0
  return {
    inputTokens: r.input_tokens,
    reusedPrefixTokens: r.reused_prefix_tokens,
    outputTokens: r.output_tokens ?? 0,
    totalMs,
    decodeTokS: r.decode_tok_s,
    specEvents: r.spec_events,
    specAcceptedDrafts: r.spec_accepted_drafts,
    specAcceptAvg: r.spec_accept_avg,
    draftAccepted: r.draft_accepted,
    draftDrafted: r.draft_drafted,
    draftHitPct: r.draft_hit_pct,
    estDramGbS: r.est_dram_gb_s,
    activeMs: Math.max(
      1,
      totalMs - (r.prefix_wait_ms ?? 0) - (r.warm_wait_ms ?? 0),
    ),
    phaseCycles: extractPhaseCycles(r.phase_cycles),
    provenance: extractProvenance(r),
  }
}

export function parseMetalGenerationLog(logContent: string): {
  isa: string | undefined
  calls: RooflineCall[]
} {
  let isa: string | undefined
  const calls: RooflineCall[] = []
  for (const line of logContent.split(/\r?\n/)) {
    if (!line.startsWith('metal-generation ')) {
      continue
    }
    try {
      const r = JSON.parse(
        line.slice('metal-generation '.length),
      ) as RawGenerationLog
      if (typeof r.isa === 'string' && r.isa) {
        isa = r.isa
      }
      calls.push(parseSingleGenerationRecord(r))
    } catch {
      // ignore malformed log lines
    }
  }
  return { isa, calls }
}

function buildRooflineTitle(
  mode: string | undefined,
  env: NodeJS.ProcessEnv,
): string {
  const isPublish = mode === 'publish'
  const tags = [isPublish ? 'Publish' : 'Review']
  const qp = (env.AIAH_METAL_QUANT_PROFILE ?? 'q6_k').toLowerCase()
  if (qp !== 'q6_k' && !isPublish) {
    tags.push(qp.toUpperCase())
  }
  const mq = (env.AIAH_METAL_MTP_QUANT ?? 'q6k').toLowerCase()
  if (mq !== 'q6k') {
    tags.push(`MTP:${mq}`)
  }
  if (env.AIAH_METAL_REPACK_TILE4 === '1') {
    tags.push('TILE4')
  }
  if (env.AIAH_METAL_STREAM_WEIGHTS === '1') {
    tags.push('STREAM')
  }
  return `Aiah Metal Roofline X-Ray (${tags.join(', ')})`
}

export function appendRooflineSummary(
  options: {
    readonly mode?: string | undefined
    readonly logPath?: string | undefined
    readonly summaryPath?: string | undefined
    readonly env?: NodeJS.ProcessEnv | undefined
  } = {},
): boolean {
  const env = options.env ?? process.env
  const summaryPath = options.summaryPath ?? env.GITHUB_STEP_SUMMARY
  const tmp = env.RUNNER_TEMP ?? ''
  const logPath =
    options.logPath ??
    [`${tmp}/metal-serve.log`, `${tmp}/aiah-metal.log`].find(
      p => p && existsSync(p),
    )
  if (!summaryPath || !logPath || !existsSync(logPath)) {
    return false
  }
  const { isa, calls } = parseMetalGenerationLog(readFileSync(logPath, 'utf8'))
  if (calls.length === 0) {
    return false
  }
  const title = buildRooflineTitle(options.mode, env)
  appendFileSync(
    summaryPath,
    `${renderRooflineStepSummary(calls, { title, isa })}\n`,
  )
  return true
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Parse metal-generation log entries and append the Roofline X-Ray Markdown table to GITHUB_STEP_SUMMARY.',
  help: 'Usage: node scripts/boot/metal/ci/roofline-summary.mts [--mode review|publish] [--log <path>]',
  category: 'metal',
  tags: ['metal', 'roofline', 'summary', 'ci', 'metrics'],
  mutates: false,
}

function main(): void {
  const { values } = parseArgs({
    options: {
      mode: { type: 'string', default: 'review' },
      log: { type: 'string' },
    },
    strict: true,
    allowPositionals: false,
  })
  appendRooflineSummary({ mode: values.mode, logPath: values.log })
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
