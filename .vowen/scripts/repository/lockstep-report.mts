import { spawnSync } from 'node:child_process'
import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from 'node:fs'
import http from 'node:http'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

interface RawPortEntry {
  status?: string
  reason?: string
}

interface RawMatrixRow {
  id?: string
  name?: string
  description?: string
  summary?: string
  title?: string
  category?: string
  ports?: Record<string, RawPortEntry>
}

interface RawMatrixDoc {
  area?: string
  rows?: RawMatrixRow[]
  entries?: RawMatrixRow[]
}

export type ReportBucket = 'port' | 'skip' | 'rejected'

export interface ReportRow {
  matrix: string
  id: string
  name: string
  category: string
  ports: Record<string, { status: string; reason: string }>
  description: string
  bucket: ReportBucket
  stage: string
  label: string
  group: string
}

export interface ReportMatrixSummary {
  file: string
  count: number
  implCount: number
  optOutCount: number
  rejCount: number
}

export interface ReportCardItem {
  id: string
  title: string
  badge: string
  defaultDecision: 'port' | 'skip'
  locked?: boolean
  meta: string[]
  why: string
  files?: string
}

export interface ReportKeepItem {
  title: string
  badge: string
  meta: string[]
  why: string
}

export interface LockstepReportSkipRule {
  matrix?: string
  idPrefix?: string
  ids?: string[]
  group: string
}

export interface LockstepReportCardOverride {
  title?: string
  meta?: string[]
  why?: string
  files?: string
}

export interface LockstepReportConfig {
  title?: string
  verifiedChips?: string[]
  referencePort?: string
  parityPorts?: string[]
  portStages?: Record<string, { stage: string; group: string }>
  skipRules?: LockstepReportSkipRule[]
  portCards?: Record<string, LockstepReportCardOverride>
  keepCards?: ReportKeepItem[]
  skipCards?: Record<string, LockstepReportCardOverride>
}

export interface LockstepReportData {
  repoName: string
  reportTitle: string
  verifiedChips: string[]
  generatedAt: string
  totals: {
    all: number
    keep: number
    port: number
    skip: number
    rejected: number
  }
  matrices: ReportMatrixSummary[]
  rows: ReportRow[]
  portItems: ReportCardItem[]
  keepItems: ReportKeepItem[]
  skipItems: ReportCardItem[]
}

export interface LockstepReportOptions {
  outFile?: string
  name?: string
  serve?: boolean
}

function loadReportConfig(root: string): LockstepReportConfig {
  const configPath = path.join(root, '.config/lockstep-report.json')
  if (!existsSync(configPath)) {
    return {}
  }
  return JSON.parse(readFileSync(configPath, 'utf8')) as LockstepReportConfig
}

function readRepoName(root: string): string {
  const pkgPath = path.join(root, 'package.json')
  if (existsSync(pkgPath)) {
    try {
      const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as { name?: string }
      if (typeof pkg.name === 'string' && pkg.name.trim()) {
        return pkg.name.replace(/^@[^/]+\//u, '')
      }
    } catch {
      // Fall back to directory basename.
    }
  }
  return path.basename(root)
}

function discoverLockstepJsonFiles(root: string): {
  dir: string
  files: string[]
} {
  const multiDir = path.join(root, '.vowen/lockstep')
  if (existsSync(multiDir)) {
    const files = readdirSync(multiDir)
      .filter(name => name.endsWith('.json'))
      .toSorted()
    return { dir: multiDir, files }
  }
  const singleFile = path.join(root, '.vowen/lockstep.json')
  if (existsSync(singleFile)) {
    return { dir: path.join(root, '.vowen'), files: ['lockstep.json'] }
  }
  throw new Error(
    'No lockstep data found. Expected .vowen/lockstep/*.json or .vowen/lockstep.json.',
  )
}

function matchesSkipRule(
  rule: LockstepReportSkipRule,
  matrix: string,
  id: string,
): boolean {
  if (rule.matrix && rule.matrix !== matrix) {
    return false
  }
  if (rule.idPrefix && !id.startsWith(rule.idPrefix)) {
    return false
  }
  if (rule.ids && !rule.ids.includes(id)) {
    return false
  }
  return Boolean(rule.matrix || rule.idPrefix || rule.ids)
}

function classifyNonRejectedOptOut(
  matrix: string,
  row: RawMatrixRow,
  config: LockstepReportConfig,
): { bucket: 'port' | 'skip'; stage: string; label: string; group: string } {
  const id = row.id ?? ''
  const mapped = config.portStages?.[`${matrix}:${id}`]
  if (mapped) {
    return { bucket: 'port', label: 'Port / Add', ...mapped }
  }
  for (const rule of config.skipRules ?? []) {
    if (matchesSkipRule(rule, matrix, id)) {
      return {
        bucket: 'skip',
        stage: 'Permanent Opt-Out',
        label: 'Do Not Port',
        group: rule.group,
      }
    }
  }
  const ports = row.ports ?? {}
  if (
    config.referencePort &&
    ports[config.referencePort]?.status === 'opt-out'
  ) {
    return {
      bucket: 'skip',
      stage: 'Permanent Opt-Out',
      label: 'Do Not Port',
      group: 'Single-Port Extensions (Not in Reference)',
    }
  }
  const statuses = Object.values(ports).map(entry => entry?.status ?? 'missing')
  if (statuses.length > 0 && statuses.every(status => status === 'opt-out')) {
    return {
      bucket: 'skip',
      stage: 'Permanent Opt-Out',
      label: 'Do Not Port',
      group: `${matrix} opt-out`,
    }
  }
  return {
    bucket: 'port',
    stage: 'Planned',
    label: 'Port / Add',
    group: `${matrix} parity`,
  }
}

function normalizePorts(
  raw: Record<string, RawPortEntry> | undefined,
): Record<string, { status: string; reason: string }> {
  const out: Record<string, { status: string; reason: string }> = {}
  for (const [key, entry] of Object.entries(raw ?? {})) {
    out[key] = {
      status: entry?.status ?? 'missing',
      reason: entry?.reason ?? '',
    }
  }
  return out
}

function isImplementedAcrossPorts(
  ports: Record<string, { status: string; reason: string }>,
  config: LockstepReportConfig,
): boolean {
  const entries = Object.values(ports)
  if (entries.length === 0) {
    return false
  }
  if (config.parityPorts && config.parityPorts.length > 0) {
    const present = config.parityPorts.filter(name => ports[name] !== undefined)
    if (present.length > 0) {
      return present.every(name => ports[name]?.status === 'implemented')
    }
  }
  return entries.every(entry => entry.status === 'implemented')
}

function toSlug(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/gu, '-')
    .replace(/^-|-$/gu, '')
}

function compareCardKeys(
  a: string,
  b: string,
  cardOrder: readonly string[],
): number {
  const ia = cardOrder.indexOf(a)
  const ib = cardOrder.indexOf(b)
  if (ia !== -1 || ib !== -1) {
    return (ia === -1 ? 9999 : ia) - (ib === -1 ? 9999 : ib)
  }
  return a.localeCompare(b, undefined, { numeric: true })
}

function buildPortCard(
  key: string,
  list: ReportRow[],
  override: LockstepReportCardOverride | undefined,
): ReportCardItem {
  const [stage, group] = key.split('::')
  const matrices = [...new Set(list.map(r => r.matrix))]
  const suffix = list.length > 3 ? ` (+${list.length - 3} more)` : ''
  return {
    id: toSlug(`${stage}-${group}`),
    title: override?.title ?? `${stage} · ${group}`,
    badge: 'Port / Add',
    defaultDecision: 'port',
    meta: override?.meta ?? [
      `${list.length} matrix ${list.length === 1 ? 'row' : 'rows'}`,
      `matrices: ${matrices.join(', ')}`,
    ],
    why:
      override?.why ??
      `${list
        .slice(0, 3)
        .map(r => r.id)
        .join(', ')}${suffix}`,
    files:
      override?.files ??
      list
        .map(r => `.vowen/lockstep/${r.matrix}.json#${r.id}`)
        .slice(0, 4)
        .join('  |  '),
  }
}

function buildPortCards(
  rows: ReportRow[],
  config: LockstepReportConfig,
): ReportCardItem[] {
  const portRows = rows.filter(r => r.bucket === 'port')
  const byGroup = new Map<string, ReportRow[]>()
  for (const row of portRows) {
    const key = `${row.stage}::${row.group}`
    const list = byGroup.get(key) ?? []
    list.push(row)
    byGroup.set(key, list)
  }

  const cardOrder = Object.keys(config.portCards ?? {})
  const sortedEntries = [...byGroup.entries()].toSorted(([a], [b]) =>
    compareCardKeys(a, b, cardOrder),
  )

  return sortedEntries.map(([key, list]) =>
    buildPortCard(key, list, config.portCards?.[key]),
  )
}

function buildRejectedCard(rejectedRows: ReportRow[]): ReportCardItem {
  const counts = new Map<string, number>()
  for (const row of rejectedRows) {
    counts.set(row.matrix, (counts.get(row.matrix) ?? 0) + 1)
  }
  const breakdown = [...counts.entries()]
    .toSorted((a, b) => b[1] - a[1])
    .map(([m, c]) => `${m} (${c})`)
    .join(', ')
  return {
    id: 'never-rejected',
    title: `${rejectedRows.length} Blocked Guardrails · 0 Present in Code`,
    badge: 'Guardrail · Clear',
    defaultDecision: 'skip',
    locked: true,
    meta: [breakdown],
    why: 'Banned regressions, unsafe designs, and rejected ideas verified absent across all ports. Vowen check:lockstep fails CI with exit code 2 if any port reintroduces one.',
  }
}

function buildSkipCards(
  rows: ReportRow[],
  config: LockstepReportConfig,
): ReportCardItem[] {
  const skipRows = rows.filter(r => r.bucket === 'skip')
  const rejectedRows = rows.filter(r => r.bucket === 'rejected')
  const byGroup = new Map<string, ReportRow[]>()
  for (const row of skipRows) {
    const list = byGroup.get(row.group) ?? []
    list.push(row)
    byGroup.set(row.group, list)
  }

  const cards: ReportCardItem[] = []
  for (const [group, list] of byGroup) {
    const override = config.skipCards?.[group]
    const matrices = [...new Set(list.map(r => r.matrix))]
    const suffix = list.length > 4 ? ` (+${list.length - 4} more)` : ''
    cards.push({
      id: toSlug(`skip-${group}`),
      title: override?.title ?? group,
      badge: 'Do Not Port',
      defaultDecision: 'skip',
      meta: override?.meta ?? [
        `${list.length} matrix ${list.length === 1 ? 'row' : 'rows'}`,
        matrices.join(', '),
      ],
      why:
        override?.why ??
        `${list
          .slice(0, 4)
          .map(r => `${r.matrix}.${r.id}`)
          .join(', ')}${suffix}`,
    })
  }

  if (rejectedRows.length > 0) {
    cards.push(buildRejectedCard(rejectedRows))
  }

  return cards
}

function buildKeepCards(
  matrices: ReportMatrixSummary[],
  keepCount: number,
  allCount: number,
  config: LockstepReportConfig,
): ReportKeepItem[] {
  if (config.keepCards && config.keepCards.length > 0) {
    return config.keepCards
  }
  const fullParity = matrices.filter(
    m => m.count > 0 && m.optOutCount === 0 && m.rejCount === 0,
  )
  const partialParity = matrices.filter(
    m => m.implCount > 0 && (m.optOutCount > 0 || m.rejCount > 0),
  )
  const cards: ReportKeepItem[] = []
  if (fullParity.length > 0) {
    cards.push({
      title: `100% Parity Matrices (${fullParity.length})`,
      badge: 'Keep · Done',
      meta: fullParity.map(m => `${m.file}: ${m.implCount}/${m.count}`),
      why: 'Every row in these lockstep matrices is implemented and verified across all declared ports.',
    })
  }
  if (partialParity.length > 0) {
    cards.push({
      title: `Implemented Surface Coverage (${keepCount}/${allCount} rows)`,
      badge: 'Keep · Active',
      meta: partialParity.map(m => `${m.file}: ${m.implCount}/${m.count}`),
      why: 'Active rows verified by Vowen check:lockstep --strict with zero schema, reference, or symbol drift.',
    })
  }
  return cards
}

interface MatrixProcessResult {
  summary: ReportMatrixSummary
  rows: ReportRow[]
  portCount: number
  skipCount: number
}

function toRejectedRow(
  matrix: string,
  r: RawMatrixRow,
  ports: Record<string, { status: string; reason: string }>,
): ReportRow {
  return {
    matrix,
    id: r.id ?? '',
    name: r.name ?? r.id ?? '',
    category: 'rejected',
    ports,
    description: r.description ?? r.summary ?? r.title ?? '',
    bucket: 'rejected',
    stage: 'Exit Code 2',
    label: 'Never Port (Rejected)',
    group: 'Rejected Anti-Patterns',
  }
}

function toOptOutRow(
  matrix: string,
  r: RawMatrixRow,
  ports: Record<string, { status: string; reason: string }>,
  config: LockstepReportConfig,
): ReportRow {
  const c = classifyNonRejectedOptOut(matrix, r, config)
  return {
    matrix,
    id: r.id ?? '',
    name: r.name ?? r.id ?? '',
    category: r.category ?? 'feature',
    ports,
    description: r.description ?? r.summary ?? r.title ?? '',
    ...c,
  }
}

function processMatrixFile(
  dir: string,
  file: string,
  config: LockstepReportConfig,
): MatrixProcessResult {
  const doc = JSON.parse(
    readFileSync(path.join(dir, file), 'utf8'),
  ) as RawMatrixDoc
  const stem = file.replace(/\.json$/u, '')
  const rawRows = doc.rows ?? doc.entries ?? []
  const rows: ReportRow[] = []
  let implCount = 0
  let optOutCount = 0
  let rejCount = 0
  let portCount = 0
  let skipCount = 0

  for (const r of rawRows) {
    const ports = normalizePorts(r.ports)
    if (r.category === 'rejected') {
      rejCount += 1
      rows.push(toRejectedRow(stem, r, ports))
    } else if (isImplementedAcrossPorts(ports, config)) {
      implCount += 1
    } else {
      optOutCount += 1
      const row = toOptOutRow(stem, r, ports, config)
      if (row.bucket === 'port') {
        portCount += 1
      } else {
        skipCount += 1
      }
      rows.push(row)
    }
  }

  return {
    summary: {
      file: stem,
      count: rawRows.length,
      implCount,
      optOutCount,
      rejCount,
    },
    rows,
    portCount,
    skipCount,
  }
}

export function collectLockstepReportData(root: string): LockstepReportData {
  const { dir, files } = discoverLockstepJsonFiles(root)
  const config = loadReportConfig(root)
  const repoName = readRepoName(root)
  const matrices: ReportMatrixSummary[] = []
  const rows: ReportRow[] = []
  let total = 0
  let keep = 0
  let port = 0
  let skip = 0
  let rejected = 0

  for (const file of files) {
    const result = processMatrixFile(dir, file, config)
    matrices.push(result.summary)
    rows.push(...result.rows)
    total += result.summary.count
    keep += result.summary.implCount
    port += result.portCount
    skip += result.skipCount
    rejected += result.summary.rejCount
  }

  return {
    repoName,
    reportTitle: config.title ?? `${repoName} Parity Report`,
    verifiedChips: config.verifiedChips ?? [],
    generatedAt: new Date().toISOString(),
    totals: { all: total, keep, port, skip, rejected },
    matrices,
    rows,
    portItems: buildPortCards(rows, config),
    keepItems: buildKeepCards(matrices, keep, total, config),
    skipItems: buildSkipCards(rows, config),
  }
}

function escapeJsonForScript(data: unknown): string {
  return JSON.stringify(data).replace(/</gu, '\\u003c')
}

function escapeHtml(text: string): string {
  return text
    .replace(/&/gu, '&amp;')
    .replace(/</gu, '&lt;')
    .replace(/>/gu, '&gt;')
    .replace(/"/gu, '&quot;')
}

const REPORT_CSS = `
  :root {
    color-scheme: light dark;
    --bg: #f6f8fc;
    --surface: #ffffff;
    --surface-2: #eef2f9;
    --border: #d7dfec;
    --text: #0f172a;
    --muted: #475569;
    --keep: #16a34a;
    --keep-bg: rgba(22, 163, 74, 0.12);
    --keep-ink: #ffffff;
    --port: #0284c7;
    --port-bg: rgba(2, 132, 199, 0.12);
    --port-ink: #ffffff;
    --skip: #d97706;
    --skip-bg: rgba(217, 119, 6, 0.12);
    --skip-ink: #ffffff;
    --rej: #e11d48;
    --rej-bg: rgba(225, 29, 72, 0.12);
    --accent: #4f46e5;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --bg: #0b0e14;
      --surface: #121722;
      --surface-2: #182030;
      --border: #253047;
      --text: #e6edf7;
      --muted: #93a4be;
      --keep: #22c55e;
      --keep-bg: rgba(34, 197, 94, 0.12);
      --keep-ink: #05200e;
      --port: #38bdf8;
      --port-bg: rgba(56, 189, 248, 0.13);
      --port-ink: #06131f;
      --skip: #f59e0b;
      --skip-bg: rgba(245, 158, 11, 0.13);
      --skip-ink: #1b1102;
      --rej: #f43f5e;
      --rej-bg: rgba(244, 63, 94, 0.13);
      --accent: #818cf8;
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --bg: #0b0e14;
    --surface: #121722;
    --surface-2: #182030;
    --border: #253047;
    --text: #e6edf7;
    --muted: #93a4be;
    --keep: #22c55e;
    --keep-bg: rgba(34, 197, 94, 0.12);
    --keep-ink: #05200e;
    --port: #38bdf8;
    --port-bg: rgba(56, 189, 248, 0.13);
    --port-ink: #06131f;
    --skip: #f59e0b;
    --skip-bg: rgba(245, 158, 11, 0.13);
    --skip-ink: #1b1102;
    --rej: #f43f5e;
    --rej-bg: rgba(244, 63, 94, 0.13);
    --accent: #818cf8;
  }
  :root[data-theme="light"] {
    color-scheme: light;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--text);
    line-height: 1.55;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    backdrop-filter: blur(12px);
    background: color-mix(in srgb, var(--bg) 86%, transparent);
    border-bottom: 1px solid var(--border);
  }
  .header-inner {
    max-width: 1260px;
    margin: 0 auto;
    padding: 14px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-pill {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 4px 9px;
    border-radius: 999px;
    background: var(--port-bg);
    color: var(--port);
    border: 1px solid color-mix(in srgb, var(--port) 35%, transparent);
  }
  h1 { margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
  .header-actions { display: flex; gap: 10px; align-items: center; }
  button {
    font-family: inherit;
    font-size: 13px;
    font-weight: 600;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    padding: 7px 13px;
    cursor: pointer;
    transition: all 0.15s ease;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  button:hover { border-color: var(--accent); background: var(--surface-2); }
  button.icon-btn {
    padding: 7px 9px;
    min-width: 36px;
    min-height: 36px;
    justify-content: center;
  }
  button.primary {
    background: var(--port);
    color: var(--port-ink);
    border-color: transparent;
  }
  button.primary:hover { filter: brightness(1.08); }
  .icon-sun, .icon-moon { width: 18px; height: 18px; display: block; }
  :root[data-theme="dark"] .icon-moon { display: none; }
  :root[data-theme="light"] .icon-sun { display: none; }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) .icon-moon { display: none; }
    :root:not([data-theme="light"]) .icon-sun { display: block; }
  }
  @media (prefers-color-scheme: light) {
    :root:not([data-theme="dark"]) .icon-sun { display: none; }
    :root:not([data-theme="dark"]) .icon-moon { display: block; }
  }
  main { max-width: 1260px; margin: 0 auto; padding: 28px 24px 80px; }
  .hero-note {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
  }
  .hero-note p { margin: 0; color: var(--muted); font-size: 14px; max-width: 780px; }
  .hero-note strong { color: var(--text); }
  .verified-strip { display: flex; gap: 10px; flex-wrap: wrap; font-family: var(--mono); font-size: 12px; }
  .chip {
    padding: 5px 10px;
    border-radius: 8px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    white-space: nowrap;
  }
  .chip.ok { color: var(--keep); border-color: color-mix(in srgb, var(--keep) 35%, transparent); background: var(--keep-bg); }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 30px; }
  .kpi {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
  }
  .kpi::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: var(--c, var(--accent)); }
  .kpi .num { font-size: 32px; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; }
  .kpi .lbl { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-top: 6px; }
  .kpi .sub { font-size: 12.5px; color: var(--muted); margin-top: 6px; }
  section { margin-bottom: 36px; }
  h2 { font-size: 19px; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 14px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .badge {
    display: inline-flex;
    align-items: center;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 6px;
    letter-spacing: 0.02em;
  }
  .b-keep { background: var(--keep-bg); color: var(--keep); }
  .b-port { background: var(--port-bg); color: var(--port); }
  .b-skip { background: var(--skip-bg); color: var(--skip); }
  .b-rej  { background: var(--rej-bg); color: var(--rej); }
  .card-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; }
  .card h3 { margin: 0; font-size: 15.5px; font-weight: 700; }
  .card p { margin: 0; font-size: 13.5px; color: var(--muted); }
  .meta-row { display: flex; gap: 8px; flex-wrap: wrap; font-family: var(--mono); font-size: 11.5px; color: var(--muted); }
  .meta-row span { background: var(--surface-2); padding: 3px 8px; border-radius: 6px; border: 1px solid var(--border); }
  .files {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    background: var(--surface-2);
    border-radius: 8px;
    padding: 8px 10px;
    border: 1px solid var(--border);
    word-break: break-word;
  }
  .decision-bar {
    margin-top: auto;
    padding-top: 8px;
    border-top: 1px dashed var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .seg { display: inline-flex; background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 2px; gap: 2px; }
  .seg button { border: none; background: transparent; padding: 4px 10px; font-size: 12px; border-radius: 6px; color: var(--muted); }
  .seg button.active-port { background: var(--port); color: var(--port-ink); }
  .seg button.active-skip { background: var(--skip); color: var(--skip-ink); }
  .matrix-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(225px, 1fr)); gap: 10px; }
  .m-tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; cursor: pointer; transition: border-color 0.15s; }
  .m-tile:hover { border-color: var(--port); }
  .m-top { display: flex; justify-content: space-between; align-items: center; font-family: var(--mono); font-size: 12.5px; font-weight: 700; }
  .bar { height: 6px; background: var(--surface-2); border-radius: 999px; overflow: hidden; display: flex; margin: 8px 0 6px; }
  .bar .g { background: var(--keep); }
  .bar .b { background: var(--port); }
  .bar .y { background: var(--skip); }
  .bar .r { background: var(--rej); }
  .m-foot { font-size: 11.5px; color: var(--muted); display: flex; justify-content: space-between; }
  .toolbar { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 14px; align-items: center; }
  .tabs { display: flex; gap: 6px; flex-wrap: wrap; }
  .tab { padding: 6px 12px; font-size: 12.5px; border-radius: 8px; border: 1px solid var(--border); background: var(--surface); color: var(--muted); cursor: pointer; }
  .tab.active { color: var(--text); border-color: var(--port); background: var(--port-bg); }
  input[type="search"], select { background: var(--surface); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 11px; font-size: 13px; font-family: inherit; }
  input[type="search"] { min-width: 240px; flex: 1; }
  table { width: 100%; border-collapse: collapse; background: var(--surface); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; font-size: 13px; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { background: var(--surface-2); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  tr:last-child td { border-bottom: none; }
  code { font-family: var(--mono); font-size: 12px; background: var(--surface-2); padding: 2px 5px; border-radius: 4px; }
  .toast {
    position: fixed;
    bottom: 24px;
    right: 24px;
    background: var(--keep);
    color: var(--keep-ink);
    font-weight: 700;
    font-size: 13px;
    padding: 10px 16px;
    border-radius: 10px;
    opacity: 0;
    transform: translateY(10px);
    transition: all 0.2s;
    pointer-events: none;
  }
  .toast.show { opacity: 1; transform: translateY(0); }
`

const THEME_INIT_SCRIPT = `(function(){
  try {
    const stored = localStorage.getItem('vowen-lockstep-theme');
    if (stored === 'light' || stored === 'dark') {
      document.documentElement.dataset.theme = stored;
    }
  } catch { /* ignore storage errors */ }
})();`

const SUN_MOON_SVG = `<svg class="icon-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></svg><svg class="icon-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>`

export function renderLockstepReportHtml(data: LockstepReportData): string {
  const activeCount = Math.max(1, data.totals.all - data.totals.rejected)
  const parityPct = ((data.totals.keep / activeCount) * 100).toFixed(1)
  const nonImplTotal =
    data.totals.port + data.totals.skip + data.totals.rejected
  const pageTitle = escapeHtml(data.reportTitle)
  const extraChipsHtml = data.verifiedChips
    .map(chip => `<span class="chip ok">${escapeHtml(chip)}</span>`)
    .join('\n      ')

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>${pageTitle} — Vowen Lock-Step</title>
<script>${THEME_INIT_SCRIPT}</script>
<style>${REPORT_CSS}</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="brand">
      <span class="brand-pill">Vowen Lock-Step</span>
      <h1>${pageTitle}</h1>
    </div>
    <div class="header-actions">
      <button id="themeBtn" class="icon-btn" type="button" aria-label="Toggle color theme" title="Toggle light/dark theme">${SUN_MOON_SVG}</button>
      <button id="copyBtn" class="primary" type="button">Copy My Scope Decisions</button>
    </div>
  </div>
</header>

<main>
  <div class="hero-note">
    <p>
      <strong>Decision Guide:</strong> Review what is <strong>Keep</strong> (already in parity), what is proposed to
      <strong>Port / Add</strong>, and what stays <strong>Do Not Port</strong> (permanent opt-outs and blocked regression guardrails).
      Toggle any card below, then click <em>Copy My Scope Decisions</em> to paste your picks into chat.
    </p>
    <div class="verified-strip">
      ${extraChipsHtml}
      <span class="chip ok">${data.matrices.length} matrices · ${data.totals.all} rows</span>
      <span class="chip ok">${parityPct}% active parity</span>
      <span class="chip">${escapeHtml(data.generatedAt.slice(0, 10))}</span>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi" style="--c: var(--keep)">
      <div class="num">${data.totals.keep}</div>
      <div class="lbl">Keep · Already in Parity</div>
      <div class="sub">Implemented across all active ports (${parityPct}% of non-rejected rows)</div>
    </div>
    <div class="kpi" style="--c: var(--port)">
      <div class="num">${data.totals.port}</div>
      <div class="lbl">Port / Add · Planned Scope</div>
      <div class="sub">Remaining parity candidates grouped into shippable stages</div>
    </div>
    <div class="kpi" style="--c: var(--skip)">
      <div class="num">${data.totals.skip}</div>
      <div class="lbl">Do Not Port · Permanent Opt-Out</div>
      <div class="sub">Hardware-specific, runtime-idiomatic, or single-port extensions</div>
    </div>
    <div class="kpi" style="--c: var(--keep)">
      <div class="num">${data.totals.rejected}</div>
      <div class="lbl">Guardrails · Blocked (0 in Code)</div>
      <div class="sub">Banned regressions verified absent across all ports (exit 2 if reintroduced)</div>
    </div>
  </div>

  <section>
    <h2>1. Proposed to Port / Add <span class="badge b-port">${data.totals.port} Rows</span></h2>
    <div class="card-grid" id="portCards"></div>
  </section>

  <section>
    <h2>2. Keep As-Is (Already in Lock-Step Parity) <span class="badge b-keep">${data.totals.keep} / ${data.totals.all} Rows · ${parityPct}% Active Parity</span></h2>
    <div class="card-grid" id="keepCards"></div>
  </section>

  <section>
    <h2>3. Permanent Opt-Outs &amp; Blocked Guardrails <span class="badge b-skip">${data.totals.skip} Permanent Opt-Outs</span> <span class="badge b-keep">${data.totals.rejected} Guardrails · 0 in Code</span></h2>
    <div class="card-grid" id="skipCards"></div>
  </section>

  <section>
    <h2>4. Matrix Health Snapshot <span class="badge b-keep">Click a Matrix to Filter Table</span></h2>
    <div class="matrix-grid" id="matrixGrid"></div>
  </section>

  <section>
    <h2>5. Full Non-Implemented &amp; Guardrail Row Explorer</h2>
    <div class="toolbar">
      <div class="tabs" id="filterTabs">
        <button class="tab active" data-bucket="all">All (${nonImplTotal})</button>
        <button class="tab" data-bucket="port">Port / Add (${data.totals.port})</button>
        <button class="tab" data-bucket="skip">Do Not Port (${data.totals.skip})</button>
        <button class="tab" data-bucket="rejected">Blocked Guardrails (${data.totals.rejected})</button>
      </div>
      <select id="matrixSelect">
        <option value="all">All ${data.matrices.length} matrices</option>
      </select>
      <input id="searchBox" type="search" placeholder="Search row ID, rationale, or stage…" />
    </div>
    <table>
      <thead>
        <tr>
          <th style="width:140px">Decision</th>
          <th style="width:130px">Matrix</th>
          <th style="width:230px">Row ID</th>
          <th style="width:165px">Stage / Group</th>
          <th>Current Port Status &amp; Rationale</th>
        </tr>
      </thead>
      <tbody id="rowTable"></tbody>
    </table>
  </section>
</main>

<div class="toast" id="toast">Copied scope decisions to clipboard!</div>

<script>
const DATA = ${escapeJsonForScript(data)};
const THEME_KEY = 'vowen-lockstep-theme';
const mq = window.matchMedia('(prefers-color-scheme: dark)');

function systemTheme() {
  return mq.matches ? 'dark' : 'light';
}

function currentTheme() {
  const attr = document.documentElement.dataset.theme;
  return attr === 'light' || attr === 'dark' ? attr : systemTheme();
}

function syncThemeButton() {
  const mode = currentTheme();
  const next = mode === 'dark' ? 'light' : 'dark';
  const btn = document.getElementById('themeBtn');
  btn.setAttribute('aria-label', 'Switch to ' + next + ' theme');
  btn.setAttribute('title', 'Switch to ' + next + ' theme (current: ' + mode + ')');
}

document.getElementById('themeBtn').addEventListener('click', () => {
  const target = currentTheme() === 'dark' ? 'light' : 'dark';
  const stored = target === systemTheme() ? null : target;
  if (stored === null) {
    document.documentElement.removeAttribute('data-theme');
    try { localStorage.removeItem(THEME_KEY); } catch { /* ignore storage errors */ }
  } else {
    document.documentElement.dataset.theme = stored;
    try { localStorage.setItem(THEME_KEY, stored); } catch { /* ignore storage errors */ }
  }
  syncThemeButton();
});

if (typeof mq.addEventListener === 'function') {
  mq.addEventListener('change', () => {
    try {
      if (!localStorage.getItem(THEME_KEY)) {
        document.documentElement.removeAttribute('data-theme');
        syncThemeButton();
      }
    } catch { /* ignore storage errors */ }
  });
}

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

const decisions = {};
for (let idx = 0, { length } = DATA.portItems; idx < length; idx += 1) { const i = DATA.portItems[idx]; decisions[i.id] = i.defaultDecision; }
for (let idx = 0, { length } = DATA.skipItems; idx < length; idx += 1) { const i = DATA.skipItems[idx]; if (!i.locked) decisions[i.id] = i.defaultDecision; }

function renderPortCards() {
  const el = document.getElementById('portCards');
  if (!DATA.portItems.length) {
    el.innerHTML = '<div class="card"><p>No remaining port items — all active rows are at parity.</p></div>';
    return;
  }
  el.innerHTML = DATA.portItems.map(item => \`
    <div class="card">
      <div class="card-head">
        <h3>\${esc(item.title)}</h3>
        <span class="badge b-port">\${esc(item.badge)}</span>
      </div>
      <div class="meta-row">\${item.meta.map(m => \`<span>\${esc(m)}</span>\`).join('')}</div>
      <p>\${esc(item.why)}</p>
      \${item.files ? \`<div class="files">\${esc(item.files)}</div>\` : ''}
      <div class="decision-bar">
        <span style="font-size:12px;color:var(--muted)">Your call:</span>
        <div class="seg" data-id="\${esc(item.id)}">
          <button type="button" data-val="port" class="\${decisions[item.id]==='port'?'active-port':''}">Port / Add</button>
          <button type="button" data-val="skip" class="\${decisions[item.id]==='skip'?'active-skip':''}">Defer / Skip</button>
        </div>
      </div>
    </div>
  \`).join('');
}

function renderKeepCards() {
  const el = document.getElementById('keepCards');
  el.innerHTML = DATA.keepItems.map(item => \`
    <div class="card">
      <div class="card-head">
        <h3>\${esc(item.title)}</h3>
        <span class="badge b-keep">\${esc(item.badge)}</span>
      </div>
      <div class="meta-row">\${item.meta.map(m => \`<span>\${esc(m)}</span>\`).join('')}</div>
      <p>\${esc(item.why)}</p>
    </div>
  \`).join('');
}

function renderSkipCards() {
  const el = document.getElementById('skipCards');
  el.innerHTML = DATA.skipItems.map(item => \`
    <div class="card">
      <div class="card-head">
        <h3>\${esc(item.title)}</h3>
        <span class="badge \${item.locked ? 'b-keep' : 'b-skip'}">\${esc(item.badge)}</span>
      </div>
      <div class="meta-row">\${item.meta.map(m => \`<span>\${esc(m)}</span>\`).join('')}</div>
      <p>\${esc(item.why)}</p>
      \${item.locked ? '<div class="decision-bar"><span style="font-size:12px;color:var(--keep);font-weight:600">Verified absent across all ports · Vowen blocks reintroduction (exit 2)</span></div>' : \`
      <div class="decision-bar">
        <span style="font-size:12px;color:var(--muted)">Your call:</span>
        <div class="seg" data-id="\${esc(item.id)}">
          <button type="button" data-val="skip" class="\${decisions[item.id]==='skip'?'active-skip':''}">Do Not Port</button>
          <button type="button" data-val="port" class="\${decisions[item.id]==='port'?'active-port':''}">Actually Port</button>
        </div>
      </div>\`}
    </div>
  \`).join('');
}

function renderMatrixGrid() {
  const grid = document.getElementById('matrixGrid');
  const sel = document.getElementById('matrixSelect');
  for (let idx = 0, { length } = DATA.matrices; idx < length; idx += 1) {
    const m = DATA.matrices[idx];
    const opt = document.createElement('option');
    opt.value = m.file;
    opt.textContent = m.file + ' (' + m.count + ' rows)';
    sel.appendChild(opt);
  }
  const portByMatrix = {};
  for (let idx = 0, { length } = DATA.rows; idx < length; idx += 1) { const r = DATA.rows[idx]; if (r.bucket === 'port') portByMatrix[r.matrix] = (portByMatrix[r.matrix] || 0) + 1; }
  grid.innerHTML = DATA.matrices.map(m => {
    const p = portByMatrix[m.file] || 0;
    const s = Math.max(0, m.optOutCount - p);
    const pct = n => ((n / Math.max(1, m.count)) * 100).toFixed(1) + '%';
    return \`
      <div class="m-tile" data-matrix="\${esc(m.file)}">
        <div class="m-top"><span>\${esc(m.file)}</span><span>\${m.implCount}/\${m.count}</span></div>
        <div class="bar">
          <div class="g" style="width:\${pct(m.implCount)}"></div>
          <div class="b" style="width:\${pct(p)}"></div>
          <div class="y" style="width:\${pct(s)}"></div>
          <div class="r" style="width:\${pct(m.rejCount)}"></div>
        </div>
        <div class="m-foot">
          <span>keep \${m.implCount} · port \${p}</span>
          <span>skip \${s} · rej \${m.rejCount}</span>
        </div>
      </div>
    \`;
  }).join('');
}

let activeBucket = 'all';
function formatPortReasons(row) {
  const entries = Object.entries(row.ports || {});
  const optOuts = entries.filter(([, v]) => v.status !== 'implemented');
  if (!optOuts.length) return esc(row.description || '—');
  const uniqueReasons = new Set(optOuts.map(([, v]) => v.reason));
  if (uniqueReasons.size === 1 && optOuts.length === entries.length) {
    return esc(optOuts[0][1].reason || row.description || '—');
  }
  return entries
    .map(([port, v]) => '<strong>' + esc(port) + ' (' + esc(v.status) + '):</strong> ' + esc(v.reason || 'implemented'))
    .join('<br>');
}

function renderTable() {
  const matrix = document.getElementById('matrixSelect').value;
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  const filtered = DATA.rows.filter(r => {
    if (activeBucket !== 'all' && r.bucket !== activeBucket) return false;
    if (matrix !== 'all' && r.matrix !== matrix) return false;
    if (q) {
      const reasons = Object.values(r.ports || {}).map(v => v.reason).join(' ');
      const hay = (r.matrix + ' ' + r.id + ' ' + r.stage + ' ' + r.group + ' ' + reasons + ' ' + r.description).toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  const tbody = document.getElementById('rowTable');
  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="5" style="color:var(--muted);text-align:center;padding:24px">No matching rows (this matrix is 100% implemented in parity!)</td></tr>';
    return;
  }
  tbody.innerHTML = filtered.map(r => {
    const cls = r.bucket === 'port' ? 'b-port' : r.bucket === 'rejected' ? 'b-rej' : 'b-skip';
    return \`
      <tr>
        <td><span class="badge \${cls}">\${esc(r.label)}</span></td>
        <td><code>\${esc(r.matrix)}</code></td>
        <td><code>\${esc(r.id)}</code></td>
        <td><strong>\${esc(r.stage)}</strong><div style="font-size:11.5px;color:var(--muted)">\${esc(r.group)}</div></td>
        <td>\${formatPortReasons(r)}</td>
      </tr>
    \`;
  }).join('');
}

document.addEventListener('click', e => {
  const segBtn = e.target.closest('.seg button');
  if (segBtn) {
    const seg = segBtn.closest('.seg');
    decisions[seg.dataset.id] = segBtn.dataset.val;
    renderPortCards();
    renderSkipCards();
    return;
  }
  const tab = e.target.closest('.tab');
  if (tab) {
    const tabs = document.querySelectorAll('.tab');
    for (let idx = 0, { length } = tabs; idx < length; idx += 1) { tabs[idx].classList.remove('active'); }
    tab.classList.add('active');
    activeBucket = tab.dataset.bucket;
    renderTable();
    return;
  }
  const tile = e.target.closest('.m-tile');
  if (tile) {
    document.getElementById('matrixSelect').value = tile.dataset.matrix;
    renderTable();
    document.getElementById('rowTable').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
});

document.getElementById('matrixSelect').addEventListener('change', renderTable);
document.getElementById('searchBox').addEventListener('input', renderTable);

document.getElementById('copyBtn').addEventListener('click', async () => {
  const allItems = [...DATA.portItems, ...DATA.skipItems.filter(i => !i.locked)];
  const toPort = allItems.filter(i => decisions[i.id] === 'port').map(i => '- [PORT] ' + i.title);
  const toSkip = allItems.filter(i => decisions[i.id] === 'skip').map(i => '- [DO NOT PORT] ' + i.title);
  const text = [
    DATA.repoName + ' Lock-Step Scope Decisions:',
    '',
    'Port / Add:',
    ...(toPort.length ? toPort : ['- (none selected)']),
    '',
    'Keep Opt-Out / Do Not Port:',
    ...(toSkip.length ? toSkip : ['- (none)']),
  ].join('\\n');
  let copied = false;
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      copied = true;
    }
  } catch { /* fallback to textarea copy */ }
  if (!copied) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch { /* clipboard unavailable */ }
    document.body.removeChild(ta);
  }
  const t = document.getElementById('toast');
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2200);
});

syncThemeButton();
renderPortCards();
renderKeepCards();
renderSkipCards();
renderMatrixGrid();
renderTable();
</script>
</body>
</html>
`
}

export function generateLockstepReport(
  root: string,
  options: LockstepReportOptions = {},
): { outPath: string; data: LockstepReportData } {
  const data = collectLockstepReportData(root)
  const html = renderLockstepReportHtml(data)
  const relOut = options.outFile ?? 'reports/lockstep.html'
  const outPath = path.resolve(root, relOut)
  mkdirSync(path.dirname(outPath), { recursive: true })
  writeFileSync(outPath, html, 'utf8')
  return { outPath, data }
}

const ASSET_MIME_TYPES: Readonly<Record<string, string>> = {
  '.svg': 'image/svg+xml; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.woff2': 'font/woff2',
}

export function resolveReportAssetPath(
  reportDir: string,
  rawUrl: string,
): { filePath: string; contentType: string } | null {
  const cleanUrl = rawUrl.split(/[?#]/u, 1)[0] ?? ''
  if (!cleanUrl.startsWith('/assets/')) {
    return null
  }
  let relPart: string
  try {
    relPart = decodeURIComponent(cleanUrl.slice('/assets/'.length))
  } catch {
    return null
  }
  if (!relPart || relPart.includes('\0') || relPart.includes('\\')) {
    return null
  }
  const assetsRoot = path.resolve(reportDir, 'assets')
  const candidate = path.resolve(assetsRoot, relPart)
  const rel = path.relative(assetsRoot, candidate)
  if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) {
    return null
  }
  if (!existsSync(candidate) || !statSync(candidate).isFile()) {
    return null
  }
  const ext = path.extname(candidate).toLowerCase()
  return {
    filePath: candidate,
    contentType: ASSET_MIME_TYPES[ext] ?? 'application/octet-stream',
  }
}

function startStaticHtmlServer(htmlPath: string): void {
  const port = Number(process.env.PORT || 4000)
  const host = process.env.HOST || '127.0.0.1'
  const reportDir = path.dirname(htmlPath)
  const server = http.createServer((req, res) => {
    const reqUrl = req.url ?? '/'
    if (reqUrl.startsWith('/assets/')) {
      const asset = resolveReportAssetPath(reportDir, reqUrl)
      if (!asset) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' })
        res.end('Not found')
        return
      }
      res.writeHead(200, {
        'Content-Type': asset.contentType,
        'Cache-Control': 'no-store',
      })
      res.end(readFileSync(asset.filePath))
      return
    }
    res.writeHead(200, {
      'Content-Type': 'text/html; charset=utf-8',
      'Cache-Control': 'no-store',
    })
    res.end(readFileSync(htmlPath))
  })
  server.listen(port, host, () => {
    console.log(`Serving lockstep report ${htmlPath} on http://${host}:${port}`)
  })
}

function parseReportArgs(args: string[]): LockstepReportOptions & {
  serveDirect?: boolean
} {
  const opts: LockstepReportOptions & { serveDirect?: boolean } = {}
  for (let i = 0, { length } = args; i < length; i += 1) {
    const arg = args[i]!
    if (arg === '--serve') {
      opts.serve = true
    } else if (arg === '--serve-direct') {
      opts.serveDirect = true
    } else if (arg === '--out') {
      i += 1
      const next = args[i]
      if (!next) {
        throw new Error('report:lockstep --out requires a file path')
      }
      opts.outFile = next
    } else if (arg === '--name') {
      i += 1
      const next = args[i]
      if (!next) {
        throw new Error('report:lockstep --name requires a portless subdomain')
      }
      opts.name = next
    } else {
      throw new Error(`Unknown report:lockstep option: ${arg}`)
    }
  }
  return opts
}

function resolvePortlessCommand(root: string): string[] {
  const localBin = path.join(root, 'node_modules/.bin/portless')
  if (existsSync(localBin)) {
    return [localBin]
  }
  return ['portless']
}

export function runLockstepReport(root: string, args: string[] = []): number {
  const opts = parseReportArgs(args)
  const { outPath, data } = generateLockstepReport(root, opts)

  if (opts.serveDirect) {
    startStaticHtmlServer(outPath)
    return 0
  }

  console.log(
    `lockstep report written: ${path.relative(root, outPath)} (${data.matrices.length} matrices, ${data.totals.all} rows).`,
  )

  if (!opts.serve) {
    return 0
  }

  const defaultSlug = `${data.repoName.replace(/[^a-z0-9-]+/giu, '-').toLowerCase()}-parity`
  const slug = opts.name ?? defaultSlug
  const portlessCmd = resolvePortlessCommand(root)
  const commandsScript = path.resolve(
    path.dirname(fileURLToPath(import.meta.url)),
    'commands.mts',
  )
  const childArgs = [
    ...portlessCmd.slice(1),
    slug,
    process.execPath,
    commandsScript,
    'report:lockstep',
    '--serve-direct',
    '--out',
    outPath,
  ]
  const res = spawnSync(portlessCmd[0]!, childArgs, {
    cwd: root,
    stdio: 'inherit',
  })
  return res.status ?? 1
}
