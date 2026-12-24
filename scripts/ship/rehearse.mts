// Read-only report of the repository controls required before Aiah ship can run.
import { appendFileSync } from 'node:fs'
import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Rehearse ship branch protection, controlled write switches, and auto-merge readiness.',
  help: 'Usage: node scripts/ship/rehearse.mts',
  category: 'ship',
  tags: ['ship', 'rehearse', 'branch-protection', 'dry-run'],
  mutates: false,
}
import {
  controlFromEnv,
  ghJson,
  readAutoMergeAllowed,
  verifyBranchProtection,
} from './control.mts'
import type { ShipControl } from './control.mts'
import { budgetAllows } from './budget.mts'

export interface RepositoryInfo {
  full_name: string
  default_branch: string
  allow_auto_merge?: boolean
}

export type Read<T> = (path: string) => T
type Readiness = 'ready' | 'blocked' | 'unknown'

export interface RehearsalReport {
  target: string
  repository: 'verified' | 'wrong-target' | 'unknown'
  protection: 'protected' | 'blocked' | 'unknown'
  writes: Readiness
  autoMerge: Readiness
  details: string[]
}

export function readSetting<T>(
  read: Read<unknown>,
  path: string,
): T | undefined {
  try {
    return read(path) as T
  } catch {
    return undefined
  }
}

export function shipProtection(
  report: RehearsalReport,
  ownerBranch: string,
  read: Read<unknown>,
  repo?: string,
  branchName?: string,
): boolean {
  const branch = readSetting<{ protected?: boolean }>(read, ownerBranch)
  const match = /^repos\/([^/]+\/[^/]+)\/branches\/(.+)$/.exec(ownerBranch)
  const resolvedRepo = repo ?? match?.[1] ?? ''
  const resolvedBranch =
    branchName ?? (match?.[2] ? decodeURIComponent(match[2]) : '')
  const verification = verifyBranchProtection(
    resolvedRepo,
    resolvedBranch,
    <T,>(path: string) => read(path) as T,
  )
  if (verification.protected) {
    report.protection = 'protected'
    report.details.push(
      verification.source === 'ruleset'
        ? 'Repository rulesets enforce strict expected CI App checks and required human review controls.'
        : 'Branch protection has strict expected CI App checks and required human review controls.',
    )
    return true
  }
  if (branch?.protected === false) {
    report.protection = 'blocked'
    report.writes = 'blocked'
    report.autoMerge = 'blocked'
    report.details.push('GitHub reports the selected branch is unprotected.')
    return false
  }
  if (!verification.readable) {
    report.details.push(
      'Classic branch protection and repository rulesets could not be read.',
    )
    return false
  }
  report.protection = 'blocked'
  report.writes = 'blocked'
  report.autoMerge = 'blocked'
  report.details.push(
    'Branch protection is missing one or more required CI checks or human review controls.',
  )
  return false
}

export function rehearsedWrites(
  repo: string,
  read: Read<unknown>,
  details: string[],
): Readiness {
  const variable = (name: string) =>
    readSetting<{ value?: string }>(
      read,
      `repos/${repo}/actions/variables/${name}`,
    )
  const enabled = variable('AIAH_SHIP_ENABLED')
  const budget = variable('AIAH_SHIP_WEEKLY_MINUTES')
  if (enabled?.value !== 'true') {
    details.push(
      enabled
        ? 'The live ship stop switch is off.'
        : 'The live ship switch could not be read.',
    )
    return enabled ? 'blocked' : 'unknown'
  }
  if (!budgetAllows(budget?.value, 0, 1)) {
    details.push(
      budget
        ? 'The weekly runner budget is invalid.'
        : 'The weekly runner budget could not be read.',
    )
    return budget ? 'blocked' : 'unknown'
  }
  return 'ready'
}

export function rehearse(
  control: ShipControl,
  read: Read<unknown>,
  readAutoMerge?: (repo: string) => boolean | undefined,
): RehearsalReport {
  const report: RehearsalReport = {
    target: `${control.repo}@${control.branch}`,
    repository: 'unknown',
    protection: 'unknown',
    writes: 'unknown',
    autoMerge: 'unknown',
    details: [],
  }
  if (!control.token) {
    report.details.push(
      'GitHub credential is missing; repository settings were not read.',
    )
    return report
  }
  const repo = readSetting<RepositoryInfo>(read, `repos/${control.repo}`)
  if (
    typeof repo?.full_name !== 'string' ||
    typeof repo.default_branch !== 'string'
  ) {
    report.details.push('Could not read GitHub repository settings.')
    return report
  }
  if (
    repo.full_name.toLowerCase() !== control.repo.toLowerCase() ||
    repo.default_branch !== control.branch
  ) {
    report.repository = 'wrong-target'
    report.writes = 'blocked'
    report.autoMerge = 'blocked'
    report.details.push(
      `GitHub reports ${repo.full_name}@${repo.default_branch}; selected target does not match.`,
    )
    return report
  }
  report.repository = 'verified'
  const ownerBranch = `repos/${control.repo}/branches/${encodeURIComponent(control.branch)}`
  if (shipProtection(report, ownerBranch, read)) {
    report.writes = rehearsedWrites(control.repo, read, report.details)
    report.autoMerge = report.writes
  }
  const allowAutoMerge =
    typeof repo.allow_auto_merge === 'boolean'
      ? repo.allow_auto_merge
      : readAutoMerge?.(control.repo)
  if (allowAutoMerge === false) {
    report.autoMerge = 'blocked'
    report.details.push(
      'GitHub native auto-merge is disabled for this repository.',
    )
  } else if (allowAutoMerge !== true) {
    if (report.autoMerge !== 'blocked') {
      report.autoMerge = 'unknown'
    }
    report.details.push('GitHub native auto-merge setting could not be read.')
  }
  return report
}

export function formatReport(report: RehearsalReport): string {
  return [
    `Aiah ship rehearsal: ${report.target}`,
    `Repository target: ${report.repository}`,
    `Branch protection: ${report.protection}`,
    `Controlled writes: ${report.writes}`,
    `Auto-merge: ${report.autoMerge}`,
    ...report.details.map(detail => `- ${detail}`),
  ].join('\n')
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    const control = controlFromEnv()
    const summary = formatReport(
      rehearse(
        control,
        path => ghJson(path, control.token!),
        repoSlug => readAutoMergeAllowed(repoSlug, control.token!),
      ),
    )
    console.log(summary)
    if (process.env.GITHUB_STEP_SUMMARY) {
      appendFileSync(
        process.env.GITHUB_STEP_SUMMARY,
        `## Ship rehearsal\n\n${summary}\n`,
      )
    }
  }, SCRIPT_META)
}
