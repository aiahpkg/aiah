/**
 * Visual Roofline X-Ray Step Summary renderer for GitHub Actions
 * `$GITHUB_STEP_SUMMARY`.
 */

export const DEFAULT_RUNNER_ROOFLINE_GB_S = 50
const DEFAULT_CALL_BAR_WIDTH = 8
const DETAIL_BAR_WIDTH = 16

export interface PhaseCyclesSummary {
  readonly prefill?: number | undefined
  readonly specVerify?: number | undefined
  readonly mtpDraft?: number | undefined
  readonly attention?: number | undefined
  readonly lmHead?: number | undefined
  readonly sampler?: number | undefined
}

export interface TokenProvenanceSummary {
  readonly grammar?: number | undefined
  readonly diffTrie?: number | undefined
  readonly mtp?: number | undefined
  readonly target?: number | undefined
}

export interface RooflineCallRecord {
  readonly label?: string | undefined
  readonly inputTokens?: number | undefined
  readonly reusedPrefixTokens?: number | undefined
  readonly outputTokens: number
  readonly totalMs: number
  readonly decodeTokS?: number | undefined
  readonly specEvents?: number | undefined
  readonly specAcceptedDrafts?: number | undefined
  readonly specAcceptAvg?: number | undefined
  readonly draftAccepted?: number | undefined
  readonly draftDrafted?: number | undefined
  readonly draftHitPct?: number | undefined
  readonly estDramGbS?: number | undefined
  readonly activeMs?: number | undefined
  readonly phaseCycles?: PhaseCyclesSummary | undefined
  readonly provenance?: TokenProvenanceSummary | undefined
  readonly proofReceiptSha256?: string | undefined
}

export interface RooflineSummaryOptions {
  readonly title?: string | undefined
  readonly modelName?: string | undefined
  readonly isa?: string | undefined
  readonly runnerRooflineGbS?: number | undefined
  readonly barWidth?: number | undefined
  readonly proofReceiptSha256?: string | undefined
  readonly proofHeader?: string | undefined
  readonly zeroUlp?: boolean | undefined
  readonly phaseCycles?: PhaseCyclesSummary | undefined
  readonly provenance?: TokenProvenanceSummary | undefined
}

interface NormalizedCall {
  readonly label: string
  readonly inputTokens: number | null
  readonly reusedPrefixTokens: number
  readonly outputTokens: number
  readonly totalMs: number
  readonly activeMs: number
  readonly tokS: number
  readonly specEvents: number
  readonly specAcceptedDrafts: number | null
  readonly specAcceptAvg: number | null
  readonly draftAccepted: number
  readonly draftDrafted: number
  readonly draftHitPct: number | null
  readonly estDramGbS: number | null
}

interface AggregateTotals {
  inputTokens: number
  hasInputTokens: boolean
  reusedPrefixTokens: number
  outputTokens: number
  totalMs: number
  specEvents: number
  specEmitted: number
  draftAccepted: number
  draftDrafted: number
  draftHitPctSum: number
  draftHitPctCount: number
  dramWeightedSum: number
  dramWeightMs: number
  peakDramGbS: number | null
}

function finiteOrNull(value: number | undefined): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function nonNeg(value: number | undefined): number {
  const n = finiteOrNull(value)
  return n !== null && n > 0 ? n : 0
}

function renderBar(pct: number, width: number): string {
  const safeWidth = Math.max(1, Math.floor(width))
  const clamped = Math.max(0, Math.min(100, pct))
  const filled = Math.round((clamped / 100) * safeWidth)
  return `${'█'.repeat(filled)}${'░'.repeat(safeWidth - filled)}`
}

function formatCompactCycles(cycles: number): string {
  if (cycles >= 1_000_000_000) {
    return `${(cycles / 1_000_000_000).toFixed(2)}G`
  }
  if (cycles >= 1_000_000) {
    return `${(cycles / 1_000_000).toFixed(2)}M`
  }
  if (cycles >= 1000) {
    return `${(cycles / 1000).toFixed(1)}K`
  }
  return String(Math.round(cycles))
}

function normalizeCall(
  call: RooflineCallRecord,
  index: number,
): NormalizedCall {
  const outputTokens = nonNeg(call.outputTokens)
  const totalMs = nonNeg(call.totalMs)
  const activeMs = Math.max(1, finiteOrNull(call.activeMs) ?? totalMs)
  const tokS =
    finiteOrNull(call.decodeTokS) ??
    (totalMs > 0 ? (outputTokens * 1000) / totalMs : 0)
  const specEvents = nonNeg(call.specEvents)
  const specAcceptedDrafts = finiteOrNull(call.specAcceptedDrafts)
  const specAcceptAvg =
    finiteOrNull(call.specAcceptAvg) ??
    (specEvents > 0 && specAcceptedDrafts !== null
      ? (specAcceptedDrafts + specEvents) / specEvents
      : null)
  const draftAccepted = nonNeg(call.draftAccepted)
  const draftDrafted = nonNeg(call.draftDrafted)
  const draftHitPct =
    finiteOrNull(call.draftHitPct) ??
    (draftDrafted > 0 ? (draftAccepted * 100) / draftDrafted : null)
  const estDramGbS = finiteOrNull(call.estDramGbS)

  return {
    label: call.label ?? String(index + 1),
    inputTokens: finiteOrNull(call.inputTokens),
    reusedPrefixTokens: nonNeg(call.reusedPrefixTokens),
    outputTokens,
    totalMs,
    activeMs,
    tokS,
    specEvents,
    specAcceptedDrafts,
    specAcceptAvg,
    draftAccepted,
    draftDrafted,
    draftHitPct,
    estDramGbS,
  }
}

function computeAggregateTotals(
  calls: readonly NormalizedCall[],
): AggregateTotals {
  const totals: AggregateTotals = {
    inputTokens: 0,
    hasInputTokens: false,
    reusedPrefixTokens: 0,
    outputTokens: 0,
    totalMs: 0,
    specEvents: 0,
    specEmitted: 0,
    draftAccepted: 0,
    draftDrafted: 0,
    draftHitPctSum: 0,
    draftHitPctCount: 0,
    dramWeightedSum: 0,
    dramWeightMs: 0,
    peakDramGbS: null,
  }

  for (const call of calls) {
    if (call.inputTokens !== null) {
      totals.hasInputTokens = true
      totals.inputTokens += call.inputTokens
      totals.reusedPrefixTokens += call.reusedPrefixTokens
    }
    totals.outputTokens += call.outputTokens
    totals.totalMs += call.totalMs
    if (call.specEvents > 0) {
      totals.specEvents += call.specEvents
      if (call.specAcceptedDrafts !== null) {
        totals.specEmitted += call.specAcceptedDrafts + call.specEvents
      } else if (call.specAcceptAvg !== null) {
        totals.specEmitted += call.specAcceptAvg * call.specEvents
      }
    }
    if (call.draftDrafted > 0) {
      totals.draftAccepted += call.draftAccepted
      totals.draftDrafted += call.draftDrafted
    }
    if (call.draftHitPct !== null) {
      totals.draftHitPctSum += call.draftHitPct
      totals.draftHitPctCount += 1
    }
    if (call.estDramGbS !== null) {
      totals.dramWeightedSum += call.estDramGbS * call.activeMs
      totals.dramWeightMs += call.activeMs
      totals.peakDramGbS =
        totals.peakDramGbS === null
          ? call.estDramGbS
          : Math.max(totals.peakDramGbS, call.estDramGbS)
    }
  }

  return totals
}

function renderMarkdownTable(
  headers: readonly string[],
  alignments: ReadonlyArray<'left' | 'right'>,
  rows: ReadonlyArray<readonly string[]>,
): string {
  const headerLine = `| ${headers.join(' | ')} |`
  const sepLine = `| ${alignments
    .map(align => (align === 'left' ? ':---' : '---:'))
    .join(' | ')} |`
  const bodyLines = rows.map(row => `| ${row.join(' | ')} |`)
  return [headerLine, sepLine, ...bodyLines].join('\n')
}

function resolveProofReceipt(
  calls: readonly RooflineCallRecord[],
  options: RooflineSummaryOptions,
): string | null {
  if (
    options.proofReceiptSha256 !== undefined &&
    options.proofReceiptSha256.trim().length > 0
  ) {
    return options.proofReceiptSha256.trim().toLowerCase()
  }
  for (let i = calls.length - 1; i >= 0; i--) {
    const candidate = calls[i]?.proofReceiptSha256
    if (candidate !== undefined && candidate.trim().length > 0) {
      return candidate.trim().toLowerCase()
    }
  }
  return null
}

function renderHeaderMeta(
  calls: readonly RooflineCallRecord[],
  options: RooflineSummaryOptions,
  rooflineGbS: number,
): string | null {
  const badges: string[] = []
  if (options.modelName !== undefined && options.modelName.length > 0) {
    badges.push(`**Model:** \`${options.modelName}\``)
  }
  if (options.isa !== undefined && options.isa.length > 0) {
    badges.push(`**ISA:** \`${options.isa}\``)
  }
  badges.push(`**Runner Roofline:** \`${rooflineGbS.toFixed(1)} GB/s\``)

  const receipt = resolveProofReceipt(calls, options)
  if (receipt !== null) {
    const ulpTag = options.zeroUlp === false ? 'non-0-ULP' : '0-ULP'
    badges.push(
      `**Proof-of-Inference:** \`${ulpTag}\` · \`sha256:${receipt.slice(0, 16)}\``,
    )
  } else if (
    options.proofHeader !== undefined &&
    options.proofHeader.trim().length > 0
  ) {
    badges.push(`**Proof-of-Inference:** \`${options.proofHeader.trim()}\``)
  }

  return badges.length > 0 ? badges.join(' · ') : null
}

function renderKpiSection(
  callCount: number,
  totals: AggregateTotals,
  rooflineGbS: number,
): string {
  const aggTokS =
    totals.totalMs > 0 ? (totals.outputTokens * 1000) / totals.totalMs : 0
  const avgAccept =
    totals.specEvents > 0 ? totals.specEmitted / totals.specEvents : null
  const peakDramText =
    totals.peakDramGbS !== null
      ? `${totals.peakDramGbS.toFixed(1)} GB/s (${((totals.peakDramGbS / rooflineGbS) * 100).toFixed(1)}%)`
      : '-'

  return renderMarkdownTable(
    [
      'Calls',
      'Total Wall',
      'Aggregate tok/s',
      'Peak DRAM vs Roofline',
      'Avg Spec Accept',
    ],
    ['right', 'right', 'right', 'right', 'right'],
    [
      [
        String(callCount),
        `${totals.totalMs.toFixed(1)} ms`,
        `${aggTokS.toFixed(1)} tok/s`,
        peakDramText,
        avgAccept !== null ? `${avgAccept.toFixed(2)} tok/step` : '-',
      ],
    ],
  )
}

function formatRooflineCell(
  dramGbS: number | null,
  rooflineGbS: number,
  barWidth: number,
): string {
  if (dramGbS === null || rooflineGbS <= 0) {
    return '-'
  }
  const pct = (dramGbS / rooflineGbS) * 100
  return `\`${renderBar(pct, barWidth)}\` ${pct.toFixed(1)}%`
}

function renderCallsTable(
  calls: readonly NormalizedCall[],
  totals: AggregateTotals,
  rooflineGbS: number,
  barWidth: number,
): string {
  const headers = [
    'Call',
    'Prompt/Reused',
    'Output',
    'Total ms',
    'tok/s',
    'Avg Accept',
    'Draft Hit %',
    'DRAM GB/s',
    'Roofline %',
  ]
  const alignments: ReadonlyArray<'left' | 'right'> = [
    'left',
    'right',
    'right',
    'right',
    'right',
    'right',
    'right',
    'right',
    'left',
  ]

  const rows: string[][] = calls.map(call => [
    call.label,
    call.inputTokens !== null
      ? `${String(Math.round(call.inputTokens))}/${String(Math.round(call.reusedPrefixTokens))}`
      : '-',
    String(Math.round(call.outputTokens)),
    call.totalMs.toFixed(1),
    call.tokS.toFixed(1),
    call.specAcceptAvg !== null ? call.specAcceptAvg.toFixed(2) : '-',
    call.draftHitPct !== null ? `${call.draftHitPct.toFixed(1)}%` : '-',
    call.estDramGbS !== null ? call.estDramGbS.toFixed(1) : '-',
    formatRooflineCell(call.estDramGbS, rooflineGbS, barWidth),
  ])

  const totalTokS =
    totals.totalMs > 0 ? (totals.outputTokens * 1000) / totals.totalMs : 0
  const totalAccept =
    totals.specEvents > 0 ? totals.specEmitted / totals.specEvents : null
  const totalDraftHit =
    totals.draftDrafted > 0
      ? (totals.draftAccepted * 100) / totals.draftDrafted
      : totals.draftHitPctCount > 0
        ? totals.draftHitPctSum / totals.draftHitPctCount
        : null
  const totalDram =
    totals.dramWeightMs > 0
      ? totals.dramWeightedSum / totals.dramWeightMs
      : null

  rows.push([
    '**Total**',
    totals.hasInputTokens
      ? `${String(Math.round(totals.inputTokens))}/${String(Math.round(totals.reusedPrefixTokens))}`
      : '-',
    `**${String(Math.round(totals.outputTokens))}**`,
    `**${totals.totalMs.toFixed(1)}**`,
    `**${totalTokS.toFixed(1)}**`,
    totalAccept !== null ? `**${totalAccept.toFixed(2)}**` : '-',
    totalDraftHit !== null ? `**${totalDraftHit.toFixed(1)}%**` : '-',
    totalDram !== null ? `**${totalDram.toFixed(1)}**` : '-',
    formatRooflineCell(totalDram, rooflineGbS, barWidth),
  ])

  return renderMarkdownTable(headers, alignments, rows)
}

function aggregatePhaseCycles(
  calls: readonly RooflineCallRecord[],
  override?: PhaseCyclesSummary,
): PhaseCyclesSummary {
  if (override !== undefined) {
    return override
  }
  let prefill = 0
  let specVerify = 0
  let mtpDraft = 0
  let attention = 0
  let lmHead = 0
  let sampler = 0
  for (const call of calls) {
    const p = call.phaseCycles
    if (p === undefined) {
      continue
    }
    prefill += nonNeg(p.prefill)
    specVerify += nonNeg(p.specVerify)
    mtpDraft += nonNeg(p.mtpDraft)
    attention += nonNeg(p.attention)
    lmHead += nonNeg(p.lmHead)
    sampler += nonNeg(p.sampler)
  }
  return { prefill, specVerify, mtpDraft, attention, lmHead, sampler }
}

function renderPhaseSection(phases: PhaseCyclesSummary): string | null {
  const entries: ReadonlyArray<readonly [string, number]> = [
    ['Prefill', nonNeg(phases.prefill)],
    ['Spec Verify', nonNeg(phases.specVerify)],
    ['MTP Draft', nonNeg(phases.mtpDraft)],
    ['Attention/DeltaNet', nonNeg(phases.attention)],
    ['LM Head', nonNeg(phases.lmHead)],
    ['Sampler', nonNeg(phases.sampler)],
  ]
  const total = entries.reduce((acc, [, value]) => acc + value, 0)
  if (total <= 0) {
    return null
  }
  const rows = entries.map(([name, cycles]) => {
    const pct = (cycles / total) * 100
    return [
      name,
      formatCompactCycles(cycles),
      `${pct.toFixed(1)}%`,
      `\`${renderBar(pct, DETAIL_BAR_WIDTH)}\``,
    ]
  })
  return [
    '### Phase Breakdown (`rdtsc`)',
    '',
    renderMarkdownTable(
      ['Phase', 'Cycles', 'Share', 'Bar'],
      ['left', 'right', 'right', 'left'],
      rows,
    ),
  ].join('\n')
}

function aggregateProvenance(
  calls: readonly RooflineCallRecord[],
  override?: TokenProvenanceSummary,
): TokenProvenanceSummary {
  if (override !== undefined) {
    return override
  }
  let grammar = 0
  let diffTrie = 0
  let mtp = 0
  let target = 0
  for (const call of calls) {
    const prov = call.provenance
    if (prov === undefined) {
      continue
    }
    grammar += nonNeg(prov.grammar)
    diffTrie += nonNeg(prov.diffTrie)
    mtp += nonNeg(prov.mtp)
    target += nonNeg(prov.target)
  }
  return { grammar, diffTrie, mtp, target }
}

function renderProvenanceSection(
  provenance: TokenProvenanceSummary,
): string | null {
  const entries: ReadonlyArray<readonly [string, number]> = [
    ['Grammar', nonNeg(provenance.grammar)],
    ['Diff-Trie', nonNeg(provenance.diffTrie)],
    ['MTP', nonNeg(provenance.mtp)],
    ['Target', nonNeg(provenance.target)],
  ]
  const total = entries.reduce((acc, [, value]) => acc + value, 0)
  if (total <= 0) {
    return null
  }
  const rows = entries.map(([name, count]) => {
    const pct = (count / total) * 100
    return [
      name,
      String(Math.round(count)),
      `${pct.toFixed(1)}%`,
      `\`${renderBar(pct, DETAIL_BAR_WIDTH)}\``,
    ]
  })
  return [
    '### Token Provenance',
    '',
    renderMarkdownTable(
      ['Source', 'Tokens', 'Share', 'Bar'],
      ['left', 'right', 'right', 'left'],
      rows,
    ),
  ].join('\n')
}

/**
 * Renders a GitHub-Flavored Markdown Roofline X-Ray report suitable for
 * `$GITHUB_STEP_SUMMARY`.
 */
export function renderRooflineStepSummary(
  calls: readonly RooflineCallRecord[],
  options: RooflineSummaryOptions = {},
): string {
  const title = options.title ?? 'Aiah Metal Roofline X-Ray'
  if (calls.length === 0) {
    return `## ${title}\n\n_No inference calls recorded._\n`
  }

  const rooflineGbS =
    options.runnerRooflineGbS !== undefined &&
    Number.isFinite(options.runnerRooflineGbS) &&
    options.runnerRooflineGbS > 0
      ? options.runnerRooflineGbS
      : DEFAULT_RUNNER_ROOFLINE_GB_S
  const barWidth =
    options.barWidth !== undefined &&
    Number.isFinite(options.barWidth) &&
    options.barWidth >= 1
      ? Math.floor(options.barWidth)
      : DEFAULT_CALL_BAR_WIDTH

  const normalized = calls.map((call, idx) => normalizeCall(call, idx))
  const totals = computeAggregateTotals(normalized)

  const sections: string[] = [`## ${title}`]
  const metaLine = renderHeaderMeta(calls, options, rooflineGbS)
  if (metaLine !== null) {
    sections.push(metaLine)
  }
  sections.push(renderKpiSection(normalized.length, totals, rooflineGbS))
  sections.push(renderCallsTable(normalized, totals, rooflineGbS, barWidth))

  const phaseSection = renderPhaseSection(
    aggregatePhaseCycles(calls, options.phaseCycles),
  )
  if (phaseSection !== null) {
    sections.push(phaseSection)
  }

  const provenanceSection = renderProvenanceSection(
    aggregateProvenance(calls, options.provenance),
  )
  if (provenanceSection !== null) {
    sections.push(provenanceSection)
  }

  return `${sections.join('\n\n')}\n`
}
