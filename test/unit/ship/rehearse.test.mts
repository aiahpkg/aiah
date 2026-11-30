import { describe, expect, it } from 'vitest'
import { formatReport, rehearse } from '../../../scripts/ship/rehearse.mts'
import type { BranchProtection } from '../../../scripts/ship/control.mts'

const repo = {
  full_name: 'aiahpkg/aiah',
  default_branch: 'main',
  private: true,
  allow_auto_merge: true,
}
const protection: BranchProtection = {
  enforce_admins: { enabled: true },
  allow_force_pushes: { enabled: false },
  required_pull_request_reviews: {
    dismiss_stale_reviews: true,
    require_last_push_approval: true,
    require_code_owner_reviews: true,
    required_approving_review_count: 1,
  },
  required_status_checks: {
    strict: true,
    checks: [
      { context: 'Check', app_id: 15_368 },
      { context: 'Agent client compatibility', app_id: 15_368 },
      { context: 'llama.cpp server conformance', app_id: 15_368 },
    ],
  },
}
const control = { repo: 'aiahpkg/aiah', branch: 'main', token: 'test' }

describe('ship rehearsal', () => {
  function readReady(path: string) {
    if (path.endsWith('/protection')) {
      return protection
    }
    if (path.endsWith('/variables/AIAH_SHIP_ENABLED')) {
      return { value: 'true' }
    }
    if (path.endsWith('/variables/AIAH_SHIP_WEEKLY_MINUTES')) {
      return { value: '100' }
    }
    return repo
  }

  it('reports protection, human approvals, controlled writes, and auto-merge readiness', () => {
    const report = rehearse(control, readReady)
    expect(report).toMatchObject({
      repository: 'verified',
      protection: 'protected',
      writes: 'ready',
      autoMerge: 'ready',
    })
    expect(formatReport(report)).toContain('Branch protection: protected')
    expect(formatReport(report)).toContain('required human review controls')
  })

  it('blocks auto-merge when the live switch is off or the budget is invalid', () => {
    for (const invalid of ['AIAH_SHIP_ENABLED', 'AIAH_SHIP_WEEKLY_MINUTES']) {
      const report = rehearse(control, path =>
        path.endsWith(invalid) ? { value: 'false' } : readReady(path),
      )
      expect(report).toMatchObject({
        protection: 'protected',
        writes: 'blocked',
        autoMerge: 'blocked',
      })
    }
  })

  it('reports missing credentials as unknown without making a read', () => {
    let called = false
    const report = rehearse(
      { repo: control.repo, branch: control.branch },
      () => {
        called = true
        return repo
      },
    )
    expect(called).toBe(false)
    expect(report.writes).toBe('unknown')
    expect(formatReport(report)).toContain('GitHub credential is missing')
  })

  it('blocks the private unprotected main branch', () => {
    const report = rehearse(control, path =>
      path.endsWith('/protection')
        ? {}
        : path.endsWith('/variables/AIAH_SHIP_ENABLED')
          ? { value: 'true' }
          : repo,
    )
    expect(report).toMatchObject({
      repository: 'verified',
      protection: 'blocked',
      writes: 'blocked',
      autoMerge: 'blocked',
    })
    expect(formatReport(report)).toContain(
      'missing one or more required CI checks',
    )
  })

  it('reports unprotected from the branch metadata even when protection details are inaccessible', () => {
    const report = rehearse(control, path =>
      path.endsWith('/branches/main') ? { protected: false } : repo,
    )
    expect(report).toMatchObject({
      protection: 'blocked',
      writes: 'blocked',
      autoMerge: 'blocked',
    })
    expect(formatReport(report)).toContain('branch is unprotected')
  })

  it('blocks when the selected repository or default branch is wrong', () => {
    const report = rehearse({ ...control, branch: 'trunk' }, () => ({
      ...repo,
    }))
    expect(report.repository).toBe('wrong-target')
    expect(report.writes).toBe('blocked')
    expect(formatReport(report)).toContain('aiahpkg/aiah@main')
  })
})
