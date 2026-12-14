import assert from 'node:assert/strict'
import { appendFile, readFile } from 'node:fs/promises'
import { isMainModule } from '../src/is-main-module.mts'
import { ciChecks } from './ship/control.mts'

export type ReleaseApi = <T>(path: string) => Promise<T>
export const releasePackages = [
  '@aiah/core',
  '@aiah/node',
  '@aiah/browser',
] as const

interface Options {
  api: ReleaseApi
  repo: string
  tag: string
  sha: string
  version: string
  defaultBranch: string
  verifyRegistry?: (pkg: string, version: string) => Promise<boolean>
}
interface GitObject {
  type: string
  sha: string
}
interface WorkflowRun {
  id: number
  head_sha: string
  head_branch: string
  event: string
  conclusion: string
  run_attempt: number
}
const shaPattern = /^[a-f0-9]{40}$/

export async function verifyTag(options: Options): Promise<void> {
  const { api, repo, tag, sha, defaultBranch } = options
  let { object: tagged } = await api<{ object: GitObject }>(
    `/repos/${repo}/git/ref/tags/${encodeURIComponent(tag)}`,
  )
  for (let depth = 0; tagged.type === 'tag' && depth < 5; depth++) {
    assert(shaPattern.test(tagged.sha), 'GitHub returned an invalid tag object')
    tagged = (
      await api<{ object: GitObject }>(`/repos/${repo}/git/tags/${tagged.sha}`)
    ).object
  }
  assert(
    tagged.type === 'commit' && tagged.sha === sha,
    `Remote tag ${tag} does not point to event commit ${sha}`,
  )
  const branch = await api<{ commit: { sha: string } }>(
    `/repos/${repo}/branches/${encodeURIComponent(defaultBranch)}`,
  )
  assert(
    shaPattern.test(branch.commit.sha),
    'GitHub returned an invalid default branch tip',
  )
  const { status } = await api<{ status: string }>(
    `/repos/${repo}/compare/${branch.commit.sha}...${sha}`,
  )
  // The release commit is the head of this comparison, so ahead is outside main.
  assert(
    status === 'behind' || status === 'identical',
    `Release commit ${sha} is not reachable from live ${defaultBranch}`,
  )
}

export async function verifyReleaseCi(options: Options): Promise<void> {
  const { api, repo, sha, defaultBranch } = options
  const ci = await api<{ id: number; path: string }>(
    `/repos/${repo}/actions/workflows/ci.yml`,
  )
  assert(
    ci.path === '.github/workflows/ci.yml' && Number.isSafeInteger(ci.id),
    'Trusted CI workflow was not found',
  )
  const { workflow_runs: runs } = await api<{ workflow_runs: WorkflowRun[] }>(
    `/repos/${repo}/actions/workflows/${ci.id}/runs?head_sha=${sha}&event=push&per_page=100`,
  )
  const run = runs.find(
    candidate =>
      candidate.head_sha === sha &&
      candidate.event === 'push' &&
      candidate.head_branch === defaultBranch,
  )
  assert(
    run?.conclusion === 'success' &&
      Number.isSafeInteger(run.id) &&
      Number.isSafeInteger(run.run_attempt),
    `No successful trusted CI run exists for ${sha}`,
  )
  const { jobs } = await api<{
    jobs: Array<{ name: string; conclusion: string }>
  }>(
    `/repos/${repo}/actions/runs/${run.id}/attempts/${run.run_attempt}/jobs?per_page=100`,
  )
  assert(
    ciChecks.every(
      name =>
        jobs.filter(job => job.name === name).length === 1 &&
        jobs.some(job => job.name === name && job.conclusion === 'success'),
    ),
    `No successful trusted CI run exists for ${sha}`,
  )
}

interface PublishedRelease {
  tag_name: string
  target_commitish?: string
  draft: boolean
  prerelease: boolean
}

export async function verifyNpmPublished(options: Options): Promise<void> {
  if (!options.verifyRegistry) {
    return
  }
  const baseVersion = options.version.split('+')[0]!
  for (const pkg of releasePackages) {
    const published = await options.verifyRegistry(pkg, baseVersion)
    assert(
      published,
      `Package ${pkg}@${baseVersion} is not live on npm yet (Vowen order rule: approve staged publish before tagging)`,
    )
  }
}

export async function verifyRelease(
  options: Options,
): Promise<{ existing: boolean }> {
  const { api, repo, tag, sha, version } = options
  assert(shaPattern.test(sha), 'Expected event SHA must be a full commit SHA')
  assert(
    tag === `v${version}`,
    `Release tag ${tag} does not match package version ${version}`,
  )
  await verifyTag(options)
  await verifyReleaseCi(options)
  await verifyNpmPublished(options)
  const release = await api<PublishedRelease | undefined>(
    `/repos/${repo}/releases/tags/${encodeURIComponent(tag)}`,
  )
  if (!release) {
    return { existing: false }
  }
  const target = release.target_commitish
  assert(
    release.tag_name === tag &&
      !release.draft &&
      release.prerelease === version.split('+')[0]!.includes('-') &&
      (!target || !shaPattern.test(target) || target === sha),
    `Release ${tag} already exists with conflicting metadata`,
  )
  return { existing: true }
}

export async function main(env = process.env): Promise<void> {
  const mode = process.argv[2]
  const {
    GITHUB_REPOSITORY: repo,
    RELEASE_TAG: tag,
    RELEASE_SHA: sha,
    RELEASE_CHECK_TOKEN: token,
    GITHUB_OUTPUT,
  } = env
  assert(
    repo && tag && sha && token && GITHUB_OUTPUT,
    'Expected release workflow metadata and read credentials',
  )
  assert(
    mode === 'preflight' || mode === 'write-check',
    'Expected preflight or write-check',
  )
  const { version } = JSON.parse(await readFile('package.json', 'utf8')) as {
    version: string
  }
  const api: ReleaseApi = async <T,>(path: string): Promise<T> => {
    const response = await fetch(`https://api.github.com${path}`, {
      headers: {
        accept: 'application/vnd.github+json',
        authorization: `Bearer ${token}`,
        'x-github-api-version': '2022-11-28',
      },
      signal: AbortSignal.timeout(30_000),
    })
    if (response.status === 404 && path.includes('/releases/tags/')) {
      return undefined as T
    }
    assert(
      response.ok,
      `GitHub release provenance request failed with HTTP ${response.status}`,
    )
    return (await response.json()) as T
  }
  const { default_branch: defaultBranch } = await api<{
    default_branch: string
  }>(`/repos/${repo}`)
  const verifyRegistry = async (
    pkg: string,
    pkgVersion: string,
  ): Promise<boolean> => {
    const response = await fetch(
      `https://registry.npmjs.org/${encodeURIComponent(pkg)}`,
      {
        headers: { accept: 'application/json' },
        signal: AbortSignal.timeout(30_000),
      },
    )
    if (response.status === 404) {
      return false
    }
    assert(
      response.ok,
      `npm registry lookup for ${pkg} failed with HTTP ${response.status}`,
    )
    const data = (await response.json()) as {
      versions?: Record<string, unknown>
    }
    return Boolean(data.versions?.[pkgVersion])
  }
  const result = await verifyRelease({
    api,
    repo,
    tag,
    sha,
    version,
    defaultBranch,
    verifyRegistry,
  })
  await appendFile(GITHUB_OUTPUT, `existing=${result.existing}\n`)
  console.log(
    result.existing
      ? 'The matching release already exists.'
      : 'Release provenance verified.',
  )
}

if (isMainModule(import.meta.url)) {
  await main()
}
