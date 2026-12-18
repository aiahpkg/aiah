// This path derives its own findings from committed assertions. It never
// consumes model output, a review summary, or a caller-supplied proof file.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { handleDryRunFlag, isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Derive verified findings from committed assertions and publish a PR review comment.',
  help: 'Usage: node scripts/pullfrog/publish.mts [--local <pr> <head>] [--dry-run] [--json]',
  category: 'pullfrog',
  tags: ['pullfrog', 'publish', 'review', 'pr'],
  json: 'native',
  mutates: true,
}
import { readJsonResponse } from '../../src/json/response.mts'
import {
  formatProofCommentBadge,
  parseInferenceProof,
} from '../../src/proof.mts'
import {
  collectVerifiedFindings,
  formatVerifiedFinding,
  readChanges,
} from './review.mts'
import { resolveReviewRefs } from './review-workflow.mts'

export interface PublishOptions {
  repository: string
  pull: string
  base: string
  head: string
  expectedHead: string
  token: string
  local?: boolean
  /**
   * Optional verified `X-Aiah-Proof` header value to render as a compact
   * verifiable badge (`0-ULP verified · sha256:... · <isa>`) in the PR comment.
   */
  proofHeader?: string | undefined
}

export function renderProofBadgeSection(
  proofHeader: string | undefined,
): string | undefined {
  if (!proofHeader) {
    return undefined
  }
  const parsed = parseInferenceProof(proofHeader)
  if (parsed === null) {
    return undefined
  }
  return formatProofCommentBadge(parsed)
}

type ExistingReview = {
  body?: string
  commit_id?: string
  state?: string
  user?: { login?: string; type?: string } | null
}

async function github(
  path: string,
  token: string,
  data?: object,
): Promise<unknown> {
  const signal = AbortSignal.timeout(15_000)
  const response = await fetch('https://api.github.com' + path, {
    method: data ? 'POST' : 'GET',
    redirect: 'error',
    cache: 'no-store',
    signal,
    headers: {
      authorization: 'Bearer ' + token,
      accept: 'application/vnd.github+json',
      'content-type': 'application/json',
    },
    ...(data ? { body: JSON.stringify(data) } : {}),
  })
  if (!response.ok) {
    void response.body?.cancel().catch(() => undefined)
    throw new Error('GitHub review API returned HTTP ' + response.status)
  }
  return readJsonResponse(response, signal, {
    bytes: 16 * 1024 * 1024,
    source: 'GitHub review API',
  })
}

export async function confirmSnapshot(
  path: string,
  options: PublishOptions,
): Promise<void> {
  const pr = (await github(path, options.token)) as {
    state?: unknown
    base?: { sha?: unknown }
    head?: { sha?: unknown }
  } | null
  assert(
    pr?.state === 'open' &&
      pr.base?.sha === options.base &&
      pr.head?.sha === options.head,
    'The pull request is closed or its base or head changed. Run verification on the current snapshot.',
  )
}

export async function hasExistingReview(
  path: string,
  options: PublishOptions,
  marker: string,
): Promise<boolean> {
  const author = options.local
    ? ((await github('/user', options.token)) as {
        login?: unknown
        type?: unknown
      } | null)
    : { login: 'github-actions[bot]', type: 'Bot' }
  assert(
    typeof author?.login === 'string' && typeof author.type === 'string',
    'Could not identify the GitHub review author',
  )
  for (let page = 1; page <= 100; page++) {
    const list = await github(
      path + '/reviews?per_page=100&page=' + page,
      options.token,
    )
    assert(Array.isArray(list), 'Could not read existing GitHub reviews')
    if (
      (list as ExistingReview[]).some(
        review =>
          review?.user?.login === author.login &&
          review.user?.type === author.type &&
          review.commit_id === options.head &&
          review.state === 'COMMENTED' &&
          typeof review.body === 'string' &&
          review.body.split('\n').includes(marker),
      )
    ) {
      return true
    }
    if (list.length < 100) {
      return false
    }
  }
  throw new Error(
    'Too many reviews to check for an existing Aiah review safely',
  )
}

export async function publishVerifiedReview(
  options: PublishOptions,
  cwd = process.cwd(),
) {
  assert(
    /^[a-z\d-]+\/(?!\.{1,2}$)[\w.-]+$/i.test(options.repository),
    'Expected an owner/repository',
  )
  assert(/^[1-9]\d*$/.test(options.pull), 'Expected a pull request number')
  assert(
    [options.base, options.head, options.expectedHead].every(sha =>
      /^[a-f0-9]{40}$/.test(sha),
    ),
    'Expected full Git commit SHAs',
  )
  assert.equal(
    options.head,
    options.expectedHead,
    'The requested head is stale',
  )
  assert(
    options.token,
    'Expected a GitHub token with pull-request write access',
  )
  const path = '/repos/' + options.repository + '/pulls/' + options.pull
  await confirmSnapshot(path, options)
  const changes = await readChanges(cwd, {
    base: options.base,
    head: options.head,
    verifyOnly: true,
  })
  const { findings, supported, unverified } = collectVerifiedFindings(
    cwd,
    changes,
  )
  if (findings.length === 0) {
    return 'no verified findings'
  }

  const marker = `<!-- aiah-verified-review:${changes.base}:${options.head} -->`
  if (await hasExistingReview(path, options, marker)) {
    return 'already published'
  }
  const evidence = findings
    .map(formatVerifiedFinding)
    .join('\n\n')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
  const proofSection = renderProofBadgeSection(options.proofHeader)
  const body = [
    marker,
    '### Aiah verified findings',
    '',
    `Reviewed head \`${options.head}\` against merge base \`${changes.base}\`.`,
    '',
    '| Checked with committed assertions | Unverified hunks | Skipped areas |',
    '| ---: | ---: | ---: |',
    `| ${supported} | ${unverified.length} | ${changes.gaps.length} |`,
    '',
    '<pre>' + evidence + '</pre>',
    ...(proofSection !== undefined ? ['', proofSection] : []),
  ].join('\n')
  assert(
    Buffer.byteLength(body) <= 60_000,
    'Verified review exceeds the comment size limit',
  )
  await confirmSnapshot(path, options)
  // Binding the review to this commit also covers a head push racing the
  // final GET. GitHub's create-review API has no atomic head precondition.
  await github(path + '/reviews', options.token, {
    event: 'COMMENT',
    commit_id: options.head,
    body,
  })
  return 'published'
}

export function readLocalPublishOptions(
  pull: string | undefined,
  expectedHead: string | undefined,
  cwd = process.cwd(),
): PublishOptions {
  assert(pull && /^[1-9]\d*$/.test(pull), 'Expected a pull request number')
  assert(
    expectedHead && /^[a-f0-9]{40}$/.test(expectedHead),
    'Expected the full current head SHA',
  )
  const gh = (...args: string[]) =>
    execFileSync('gh', args, { cwd, encoding: 'utf8', timeout: 15_000 }).trim()
  const origin = execFileSync('git', ['remote', 'get-url', 'origin'], {
    cwd,
    encoding: 'utf8',
    timeout: 15_000,
  }).trim()
  const repository =
    /^(?:https:\/\/github\.com\/|git@github\.com:|ssh:\/\/git@github\.com\/)([a-z\d-]+\/[\w.-]+?)(?:\.git)?$/i.exec(
      origin,
    )?.[1]
  assert(repository, 'Expected origin to point to a GitHub repository')
  const token = gh('auth', 'token', '--hostname', 'github.com')
  // Fetch only pinned objects. The publisher never checks out the proposed code.
  const refs = resolveReviewRefs(
    pull,
    {
      ...process.env,
      GH_HOST: 'github.com',
      GH_REPO: repository,
      GH_TOKEN: token,
    },
    cwd,
  )
  const proofHeader = process.env.AIAH_PROOF_HEADER?.trim() || undefined
  return {
    ...refs,
    repository,
    pull,
    expectedHead,
    token,
    local: true,
    ...(proofHeader !== undefined ? { proofHeader } : {}),
  }
}

if (isMainModule(import.meta.url)) {
  await runMain(async () => {
    if (handleDryRunFlag(SCRIPT_META)) {
      return
    }
    const [mode, pull, head] = process.argv.slice(2)
    assert(
      mode === undefined || mode === '--local',
      'Use --local PR HEAD to publish from a local checkout',
    )
    const proofHeader = process.env.AIAH_PROOF_HEADER?.trim() || undefined
    const options =
      mode === '--local'
        ? readLocalPublishOptions(pull, head)
        : {
            repository: process.env.GITHUB_REPOSITORY ?? '',
            pull: process.env.REVIEW_TARGET ?? '',
            base: process.env.REVIEW_BASE_SHA ?? '',
            head: process.env.REVIEW_HEAD_SHA ?? '',
            expectedHead: process.env.EXPECTED_HEAD ?? '',
            token: process.env.GH_TOKEN ?? '',
            ...(proofHeader !== undefined ? { proofHeader } : {}),
          }
    delete process.env.GH_TOKEN
    delete process.env.GITHUB_TOKEN
    console.log('Aiah review: ' + (await publishVerifiedReview(options)))
  }, SCRIPT_META)
}
