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

  it('reports protected and ready when enforced by active zero-bypass Repository Rulesets even if legacy branch.protected is false', () => {
    const report = rehearse(control, apiPath => {
      if (apiPath === 'repos/aiahpkg/aiah/branches/main') {
        // GitHub returns protected: false on /branches/{branch} when only Rulesets are active.
        return { name: 'main', protected: false }
      }
      if (apiPath.endsWith('/protection')) {
        throw new Error('404 Branch not protected')
      }
      if (apiPath.endsWith('/rules/branches/main')) {
        return [
          { type: 'non_fast_forward', ruleset_id: 7 },
          {
            type: 'pull_request',
            ruleset_id: 7,
            parameters: {
              dismiss_stale_reviews_on_push: true,
              require_last_push_approval: true,
              require_code_owner_review: true,
              required_approving_review_count: 1,
            },
          },
          {
            type: 'required_status_checks',
            ruleset_id: 7,
            parameters: {
              strict_required_status_checks_policy: true,
              required_status_checks: [
                { context: 'Check', integration_id: 15_368 },
                {
                  context: 'Agent client compatibility',
                  integration_id: 15_368,
                },
                {
                  context: 'llama.cpp server conformance',
                  integration_id: 15_368,
                },
              ],
            },
          },
        ]
      }
      if (apiPath.endsWith('/rulesets/7')) {
        return { id: 7, enforcement: 'active', bypass_actors: [] }
      }
      return readReady(apiPath)
    })
    expect(report).toMatchObject({
      repository: 'verified',
      protection: 'protected',
      writes: 'ready',
      autoMerge: 'ready',
    })
    expect(formatReport(report)).toContain('Repository rulesets enforce')
  })

  it('reports unknown when neither classic protection nor rulesets can be read', () => {
    const report = rehearse(control, apiPath => {
      if (
        apiPath.endsWith('/protection') ||
        apiPath.includes('/rules/branches/')
      ) {
        throw new Error('403 Forbidden')
      }
      return repo
    })
    expect(report.protection).toBe('unknown')
    expect(formatReport(report)).toContain(
      'Classic branch protection and repository rulesets could not be read.',
    )
  })

  it('reports unknown (not falsely blocked) when github.token reads /rules/branches but gets 403 on /rulesets/{id} and omits allow_auto_merge', () => {
    const report = rehearse(control, apiPath => {
      if (apiPath === 'repos/aiahpkg/aiah') {
        return { full_name: 'aiahpkg/aiah', default_branch: 'main' }
      }
      if (apiPath === 'repos/aiahpkg/aiah/branches/main') {
        return { name: 'main', protected: true }
      }
      if (apiPath.endsWith('/protection')) {
        throw new Error('403 Forbidden')
      }
      if (apiPath.endsWith('/rules/branches/main')) {
        return [{ type: 'non_fast_forward', ruleset_id: 30_367_648 }]
      }
      if (apiPath.endsWith('/rulesets/30367648')) {
        throw new Error('403 Forbidden')
      }
      throw new Error(`403 Forbidden: ${apiPath}`)
    })
    expect(report).toMatchObject({
      repository: 'verified',
      protection: 'unknown',
      writes: 'unknown',
      autoMerge: 'unknown',
    })
    const formatted = formatReport(report)
    expect(formatted).toContain(
      'Classic branch protection and repository rulesets could not be read.',
    )
    expect(formatted).toContain(
      'GitHub native auto-merge setting could not be read.',
    )
    expect(formatted).not.toContain('missing one or more required CI checks')
    expect(formatted).not.toContain('native auto-merge is disabled')
  })

  it('uses readAutoMerge GraphQL fallback and read-only ruleset verification when REST omits allow_auto_merge and bypass_actors', () => {
    const report = rehearse(
      control,
      apiPath => {
        if (apiPath === 'repos/aiahpkg/aiah') {
          return { full_name: 'aiahpkg/aiah', default_branch: 'main' }
        }
        if (apiPath === 'repos/aiahpkg/aiah/branches/main') {
          return { name: 'main', protected: true }
        }
        if (apiPath.endsWith('/protection')) {
          throw new Error('404 Branch not protected')
        }
        if (apiPath.endsWith('/rules/branches/main')) {
          return [
            { type: 'non_fast_forward', ruleset_id: 30_367_648 },
            {
              type: 'pull_request',
              ruleset_id: 30_367_648,
              parameters: {
                dismiss_stale_reviews_on_push: true,
                require_last_push_approval: true,
                require_code_owner_review: true,
                required_approving_review_count: 1,
              },
            },
            {
              type: 'required_status_checks',
              ruleset_id: 30_367_648,
              parameters: {
                strict_required_status_checks_policy: true,
                required_status_checks: [
                  { context: 'Check', integration_id: 15_368 },
                  {
                    context: 'Agent client compatibility',
                    integration_id: 15_368,
                  },
                  {
                    context: 'llama.cpp server conformance',
                    integration_id: 15_368,
                  },
                ],
              },
            },
          ]
        }
        if (apiPath.endsWith('/rulesets/30367648')) {
          return {
            id: 30_367_648,
            enforcement: 'active',
            current_user_can_bypass: 'never',
          }
        }
        return readReady(apiPath)
      },
      repoSlug => repoSlug === 'aiahpkg/aiah',
    )
    expect(report).toMatchObject({
      repository: 'verified',
      protection: 'protected',
      writes: 'ready',
      autoMerge: 'ready',
    })
  })
})
