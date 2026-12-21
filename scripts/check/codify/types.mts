export type CodifyCheckId =
  | 'pin-coupling'
  | 'release-sync'
  | 'formatter-guards'
  | 'lockfile-sync'
  | 'api-sync'
  | 'actions-sha-pin'
  | 'coverage-badges'
  | 'catalog-sync'
  | 'script-meta-coverage'
  | 'bot-config-sync'
  | 'thin-workflows'
  | 'hooks-integrity'
  | 'sibling-isa-parity'
  | 'shell-scripts-audit'
  | 'patch-contracts'
  | 'schemas-sync'
  | 'snippets-lock-sync'

export interface CodifyCheckResult {
  readonly id: CodifyCheckId | 'staged-files'
  readonly ok: boolean
  readonly summary: string
  readonly errors: readonly string[]
}

export interface CodifyReport {
  readonly ok: boolean
  readonly durationMs: number
  readonly checks: readonly CodifyCheckResult[]
}

export interface CodifyRunOptions {
  readonly root?: string | undefined
  readonly only?: readonly CodifyCheckId[] | undefined
  readonly changedFiles?: readonly string[] | undefined
  readonly staged?: boolean | undefined
}
