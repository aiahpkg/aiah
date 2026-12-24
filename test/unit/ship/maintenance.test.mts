import { expect, it } from 'vitest'
import {
  confirmedProtection,
  confirmedRulesetProtection,
  controlFromEnv,
  ciChecks,
  verifyBranchProtection,
  writeEnabled,
} from '../../../scripts/ship/control.mts'
import type {
  BranchRule,
  RepositoryRuleset,
} from '../../../scripts/ship/control.mts'
import { nextWork } from '../../../scripts/ship/manager.mts'
import { budgetAllows, jobMinutes } from '../../../scripts/ship/budget.mts'
import { feedbackIssue } from '../../../scripts/ship/feedback.mts'

it('requires no bypass, no force pushes, fresh independent review, and Actions-sourced checks', () => {
  const rules = {
    enforce_admins: { enabled: true },
    allow_force_pushes: { enabled: false },
    required_pull_request_reviews: {
      dismiss_stale_reviews: true,
      require_last_push_approval: true,
      require_code_owner_reviews: true,
      required_approving_review_count: 1,
      bypass_pull_request_allowances: {},
    },
    required_status_checks: {
      strict: true,
      checks: ciChecks.map(context => ({ context, app_id: 15_368 })),
    },
  }
  expect(confirmedProtection(rules)).toBe(true)
  expect(
    confirmedProtection({ ...rules, allow_force_pushes: { enabled: true } }),
  ).toBe(false)
  expect(
    confirmedProtection({
      ...rules,
      required_status_checks: { strict: true, checks: [] },
    }),
  ).toBe(false)
  expect(
    confirmedProtection({
      ...rules,
      required_pull_request_reviews: {
        ...rules.required_pull_request_reviews,
        bypass_pull_request_allowances: { apps: ['pr-bot'] },
      },
    }),
  ).toBe(false)
  expect(
    writeEnabled({ repo: 'example/aiah', branch: 'main', enabled: 'false' }),
  ).toBe(false)
  expect(
    writeEnabled({ repo: 'example/aiah', branch: 'main', enabled: 'true' }),
  ).toBe(false)
})

it('verifies active zero-bypass Repository Rulesets and falls back when classic branch protection returns 404', () => {
  const rules: BranchRule[] = [
    { type: 'non_fast_forward', ruleset_id: 10 },
    {
      type: 'pull_request',
      ruleset_id: 10,
      parameters: {
        dismiss_stale_reviews_on_push: true,
        require_last_push_approval: true,
        require_code_owner_review: true,
        required_approving_review_count: 1,
      },
    },
    {
      type: 'required_status_checks',
      ruleset_id: 10,
      parameters: {
        strict_required_status_checks_policy: true,
        required_status_checks: ciChecks.map(context => ({
          context,
          integration_id: 15_368,
        })),
      },
    },
  ]
  const activeZeroBypass = new Map<number, RepositoryRuleset>([
    [10, { id: 10, enforcement: 'active', bypass_actors: [] }],
  ])
  expect(confirmedRulesetProtection(rules, activeZeroBypass)).toBe(true)

  // Allows Repository Admin pull_request-only bypass (still blocks direct pushes
  // and all bots), while rejecting always-bypass, Integration/App, or non-admin actors.
  expect(
    confirmedRulesetProtection(
      rules,
      new Map([
        [
          10,
          {
            id: 10,
            enforcement: 'active',
            bypass_actors: [
              {
                actor_id: 5,
                actor_type: 'RepositoryRole',
                bypass_mode: 'pull_request',
              },
            ],
          },
        ],
      ]),
    ),
  ).toBe(true)
  expect(
    confirmedRulesetProtection(
      rules,
      new Map([
        [
          10,
          {
            id: 10,
            enforcement: 'active',
            bypass_actors: [
              {
                actor_id: 5,
                actor_type: 'RepositoryRole',
                bypass_mode: 'always',
              },
            ],
          },
        ],
      ]),
    ),
  ).toBe(false)
  expect(
    confirmedRulesetProtection(
      rules,
      new Map([
        [
          10,
          {
            id: 10,
            enforcement: 'active',
            bypass_actors: [
              {
                actor_id: 6_351_934,
                actor_type: 'Integration',
                bypass_mode: 'pull_request',
              },
            ],
          },
        ],
      ]),
    ),
  ).toBe(false)

  // Accepts active ruleset when GitHub REST omits bypass_actors for read-only
  // `administration: read` tokens, only if current_user_can_bypass is 'never'.
  expect(
    confirmedRulesetProtection(
      rules,
      new Map([
        [
          10,
          {
            id: 10,
            enforcement: 'active',
            current_user_can_bypass: 'never',
          },
        ],
      ]),
    ),
  ).toBe(true)
  expect(
    confirmedRulesetProtection(
      rules,
      new Map([
        [
          10,
          {
            id: 10,
            enforcement: 'active',
            current_user_can_bypass: 'always',
          },
        ],
      ]),
    ),
  ).toBe(false)
  expect(
    confirmedRulesetProtection(
      rules,
      new Map([[10, { id: 10, enforcement: 'active' }]]),
    ),
  ).toBe(false)

  // Rejects ruleset with any other bypass actor or evaluate-only enforcement.
  expect(
    confirmedRulesetProtection(
      rules,
      new Map([
        [
          10,
          { id: 10, enforcement: 'active', bypass_actors: [{ actor_id: 1 }] },
        ],
      ]),
    ),
  ).toBe(false)
  expect(
    confirmedRulesetProtection(
      rules,
      new Map([[10, { id: 10, enforcement: 'evaluate', bypass_actors: [] }]]),
    ),
  ).toBe(false)
  // Rejects rules without non_fast_forward or with wrong integration_id.
  expect(
    confirmedRulesetProtection(
      rules.filter(r => r.type !== 'non_fast_forward'),
      activeZeroBypass,
    ),
  ).toBe(false)

  // writeEnabled falls back to Repository Rulesets when classic /protection throws 404.
  const readRulesets = <T,>(apiPath: string): T => {
    if (apiPath.endsWith('/variables/AIAH_SHIP_ENABLED')) {
      return { value: 'true' } as T
    }
    if (apiPath.endsWith('/protection')) {
      throw new Error('404 Branch not protected')
    }
    if (apiPath.endsWith('/rules/branches/main')) {
      return rules as T
    }
    if (apiPath.endsWith('/rulesets/10')) {
      return { id: 10, enforcement: 'active', bypass_actors: [] } as T
    }
    throw new Error(`Unexpected path: ${apiPath}`)
  }
  expect(
    writeEnabled(
      { repo: 'example/aiah', branch: 'main', enabled: 'true', token: 'tok' },
      process.cwd(),
      readRulesets,
    ),
  ).toBe(true)

  // Fails closed and reports readable=false if the backing ruleset cannot be
  // fetched to verify bypass_actors (e.g. github.token lacks administration:read).
  const verification = verifyBranchProtection(
    'example/aiah',
    'main',
    <T,>(apiPath: string): T => {
      if (apiPath.endsWith('/rules/branches/main')) {
        return rules as T
      }
      throw new Error('403 Forbidden')
    },
  )
  expect(verification).toEqual({
    protected: false,
    source: 'none',
    readable: false,
  })

  // Resolves Organization-level rulesets via /orgs/{org}/rulesets/{id}.
  const orgRules: BranchRule[] = rules.map(rule => ({
    ...rule,
    ruleset_id: 42,
    ruleset_source_type: 'Organization',
    ruleset_source: 'aiahpkg',
  }))
  const orgVerification = verifyBranchProtection(
    'aiahpkg/aiah',
    'main',
    <T,>(apiPath: string): T => {
      if (apiPath.endsWith('/protection')) {
        throw new Error('404 Branch not protected')
      }
      if (apiPath.endsWith('/rules/branches/main')) {
        return orgRules as T
      }
      if (apiPath === 'orgs/aiahpkg/rulesets/42') {
        return { id: 42, enforcement: 'active', bypass_actors: [] } as T
      }
      throw new Error(`Unexpected path: ${apiPath}`)
    },
  )
  expect(orgVerification).toEqual({
    protected: true,
    source: 'ruleset',
    readable: true,
  })
})

it('prioritizes the oldest active bot PR and charges running jobs against the budget', () => {
  const input = { number: 1, created_at: '2026-01-01T00:00:00Z' }
  const bot = {
    number: 2,
    created_at: '2026-01-02T00:00:00Z',
    head: { ref: 'aiah/dependencies-1' },
  }
  expect(nextWork([input], [bot])).toEqual({ kind: 'follow-up', number: 2 })
  expect(nextWork([input], [])).toEqual({ kind: 'triage', number: 1 })
  expect(nextWork([], [])).toEqual({ kind: 'idle' })
  expect(
    nextWork(
      [
        {
          ...input,
          number: 4,
          state: 'open',
          author_association: 'MEMBER',
          labels: [{ name: 'aiah-maintenance' }, { name: 'aiah-repair-ready' }],
          body: `<!-- aiah-repair\n{"pr":23,"head":"${'a'.repeat(40)}","path":"src/fallback.mts"}\n-->`,
        },
      ],
      [],
    ),
  ).toEqual({ kind: 'repair', number: 4 })
  const now = Date.parse('2026-01-03T00:00:00Z')
  const used = jobMinutes(
    [
      {
        status: 'in_progress',
        started_at: '2026-01-02T23:58:01Z',
        completed_at: null,
      },
      {
        status: 'completed',
        started_at: '2026-01-02T23:55:00Z',
        completed_at: '2026-01-02T23:58:00Z',
      },
    ],
    now,
  )
  expect(used).toBe(5)
  expect(budgetAllows('10', used, 5)).toBe(true)
  expect(budgetAllows('9', used, 5)).toBe(false)
  expect(budgetAllows(undefined, used, 0)).toBe(false)
})

it('normalizes redacted harness feedback into a stable same-repository issue draft', () => {
  const input = {
    category: 'false-positive',
    repository: 'example/aiah',
    proof: 'https://github.com/example/aiah/actions/runs/6',
    summary: 'Check false report from @agent',
    acceptance: 'The known-clean test stays quiet',
  }
  const first = feedbackIssue(input)
  expect(first.label).toBe('aiah-maintenance')
  expect(first.body).toContain(first.key)
  expect(first.title).toContain('&#64;agent')
  expect(feedbackIssue({ ...input }).key).toBe(first.key)
  expect(() =>
    feedbackIssue({
      ...input,
      proof: 'https://github.com/other/aiah/actions/runs/6',
    }),
  ).toThrow('same repository')
  expect(() => feedbackIssue({ ...input, raw: 'unexpected log' })).toThrow(
    'categorized',
  )
})

it('reads only SHIP_CHECK_TOKEN in controlFromEnv and verifies ship workflows use read-only check-bot minting', async () => {
  expect(
    controlFromEnv({
      GITHUB_REPOSITORY: 'aiahpkg/aiah',
      SHIP_DEFAULT_BRANCH: 'main',
      SHIP_CHECK_TOKEN: 'check-bot-token',
      SHIP_ENABLED: 'true',
    }),
  ).toEqual({
    repo: 'aiahpkg/aiah',
    branch: 'main',
    token: 'check-bot-token',
    enabled: 'true',
  })

  // Retired static PAT env var is ignored.
  expect(
    controlFromEnv({
      GITHUB_REPOSITORY: 'aiahpkg/aiah',
      SHIP_DEFAULT_BRANCH: 'main',
      SHIP_CONTROL_TOKEN: 'legacy-pat',
      SHIP_ENABLED: 'true',
    }),
  ).toEqual({
    repo: 'aiahpkg/aiah',
    branch: 'main',
    enabled: 'true',
  })

  const { readFileSync } = await import('node:fs')
  const { resolve } = await import('node:path')
  const expectedCheckSteps: ReadonlyArray<readonly [string, number]> = [
    ['automation-review.yml', 3],
    ['ship-merge.yml', 1],
    ['ship-rehearsal.yml', 1],
    ['ship-repair.yml', 1],
  ]
  for (const [name, expectedCount] of expectedCheckSteps) {
    const content = readFileSync(resolve('.github/workflows', name), 'utf8')
    expect(content).not.toContain('AIAH_SHIP_CONTROL_TOKEN')
    expect(content).not.toContain('SHIP_CONTROL_TOKEN')
    expect(content).toContain('SHIP_CHECK_TOKEN:')

    // Inspect every individual check-app mint step block to guarantee read-only
    // least-privilege scoping and exact step coverage per workflow.
    const stepBlocks = content
      .split(/\n(?=\s+- )/)
      .filter(block => /\bid:\s*check-app\b/.test(block))
    expect(stepBlocks).toHaveLength(expectedCount)
    for (const block of stepBlocks) {
      expect(block).toContain("if: vars.AIAH_CHECK_BOT_APP_ID != ''")
      expect(block).toMatch(
        /uses:\s*actions\/create-github-app-token@[a-f0-9]{40}/,
      )
      expect(block).toContain('app-id: ${{ vars.AIAH_CHECK_BOT_APP_ID }}')
      expect(block).toContain(
        'private-key: ${{ secrets.AIAH_CHECK_BOT_PRIVATE_KEY }}',
      )
      const permissions = [
        ...block.matchAll(/^\s*(permission-[a-z-]+):\s*(\S+)/gm),
      ]
        .map(([, key, value]) => [key, value])
        .toSorted(([a], [b]) => a!.localeCompare(b!))
      expect(permissions).toEqual([
        ['permission-actions-variables', 'read'],
        ['permission-administration', 'read'],
      ])
    }
  }
})
