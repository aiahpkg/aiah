// Resolve the requested snapshot without checking out proposed code. Only git
// and gh receive credentials; the model and witness verifier do not need them.
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { appendFileSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Pin PR refs, run focused Pullfrog review workflow, or execute native shadow review in CI.',
  help: 'Usage: node scripts/pullfrog/review-workflow.mts [--resolve|--native-shadow]',
  category: 'pullfrog',
  tags: ['pullfrog', 'review', 'workflow', 'ci'],
  mutates: false,
}
import {
  formatProofCommentBadge,
  parseInferenceProof,
} from '../../src/proof.mts'
import { checkRegression } from './check/regression.mts'

const commitSha = /^[0-9a-f]{40}$/
const imageId = /^sha256:[0-9a-f]{64}$/
const registryDigest =
  /^[a-z\d][a-z\d.:-]*(?:\/[a-z\d][a-z\d._-]*)+@sha256:[0-9a-f]{64}$/

export function resolveReviewRefs(
  target: string,
  sourceEnv: NodeJS.ProcessEnv,
  cwd: string,
): { base: string; head: string } {
  let base: string
  let head: string
  if (commitSha.test(target)) {
    head = target
    base = execFileSync('git', ['rev-parse', '--verify', head + '^1'], {
      cwd,
      encoding: 'utf8',
      env: sourceEnv,
    }).trim()
  } else {
    assert(
      /^[1-9][0-9]*$/.test(target),
      'Review target must be a PR number or a full commit SHA',
    )
    const pr = JSON.parse(
      execFileSync('gh', ['api', 'repos/{owner}/{repo}/pulls/' + target], {
        cwd,
        encoding: 'utf8',
        env: sourceEnv,
      }),
    )
    base = pr.base.sha
    head = pr.head.sha
    assert(
      commitSha.test(base) && commitSha.test(head),
      'GitHub returned invalid commit IDs',
    )
    // Fetch the exact objects the API reported even if the branch subsequently moves.
    execFileSync(
      'git',
      [
        '-c',
        'credential.helper=',
        '-c',
        'credential.helper=!gh auth git-credential',
        'fetch',
        '--quiet',
        '--no-tags',
        'origin',
        base,
        head,
      ],
      { cwd, env: sourceEnv },
    )
  }
  return { base, head }
}

export function pinReviewRefs(
  sourceEnv = process.env,
  cwd = process.cwd(),
): void {
  const { GITHUB_OUTPUT: output, REVIEW_TARGET: target = '' } = sourceEnv
  assert(output, 'Expected a GitHub Actions output file')
  const { base, head } = resolveReviewRefs(target, sourceEnv, cwd)
  assert(
    commitSha.test(base) && commitSha.test(head),
    'Invalid review commit IDs',
  )
  appendFileSync(output, `base=${base}\nhead=${head}\n`)
}

export function prepareNativeReviewImage(
  reference: string,
  cwd: string,
): string {
  if (imageId.test(reference)) {
    return reference
  }
  assert(
    registryDigest.test(reference),
    'Expected a Docker image pinned by digest',
  )
  execFileSync('docker', ['pull', '--quiet', reference], {
    cwd,
    timeout: 120_000,
    stdio: 'pipe',
  })
  const image = execFileSync(
    'docker',
    ['image', 'inspect', '--format', '{{.Id}}', reference],
    { cwd, encoding: 'utf8', timeout: 10_000, stdio: 'pipe' },
  ).trim()
  assert(imageId.test(image), 'Docker returned an invalid image ID')
  return image
}

export function runNativeShadowReview(
  sourceEnv = process.env,
  cwd = process.cwd(),
) {
  const {
    GITHUB_STEP_SUMMARY: summary,
    REVIEW_BASE_SHA: base = '',
    REVIEW_HEAD_SHA: head = '',
    REVIEW_NATIVE_IMAGE: reference,
    REVIEW_NATIVE_PROBE: path,
  } = sourceEnv
  assert(summary, 'Expected a GitHub Actions summary file')
  assert(
    commitSha.test(base) && commitSha.test(head),
    'Expected pinned base and head commit IDs',
  )
  assert(
    reference && path,
    'Expected a maintainer-provided native probe and image',
  )
  const report = '## Native regression check (advisory)\n\n'
  try {
    const probe = readFileSync(resolve(cwd, path))
    const ancestor = execFileSync('git', ['merge-base', base, head], {
      cwd,
      encoding: 'utf8',
      timeout: 10_000,
    }).trim()
    const image = prepareNativeReviewImage(reference, cwd)
    const result = checkRegression({ cwd, base: ancestor, head, image, probe })
    const { before, after } = result
    appendFileSync(
      summary,
      report +
        `**${result.transition}** · probe SHA-256 \`${result.probeSha256}\`\n\n` +
        `- Toolchain image \`${result.image}\`\n` +
        `- Base \`${before.sha}\` · ${before.outcome} · ${(before.elapsedMs / 1000).toFixed(1)}s${before.reason ? ` · ${before.reason}` : ''}\n` +
        `- Head \`${after.sha}\` · ${after.outcome} · ${(after.elapsedMs / 1000).toFixed(1)}s${after.reason ? ` · ${after.reason}` : ''}\n`,
    )
    if (result.transition === 'inconclusive') {
      console.error('Native regression check ' + JSON.stringify(result))
    }
    return result
  } catch (error) {
    console.error(
      'Native regression setup failed ' +
        JSON.stringify(error instanceof Error ? error.message : String(error)),
    )
    appendFileSync(
      summary,
      report +
        'Inconclusive. Could not prepare the commits, probe, or pinned Docker image.\n',
    )
    return undefined
  }
}

export function extractProofBadgeFromDiagnostics(
  output: string,
): string | undefined {
  const lines = output.split(/\r?\n/)
  for (let i = lines.length - 1; i >= 0; i -= 1) {
    const line = lines[i]!.trim()
    if (line.toLowerCase().startsWith('x-aiah-proof:')) {
      const parsed = parseInferenceProof(line)
      if (parsed !== null) {
        return formatProofCommentBadge(parsed)
      }
    }
  }
  return undefined
}

// oxlint-disable-next-line complexity -- resolves mode, runs isolated review, and preserves partial results for GitHub summaries.
export function runReviewWorkflow(
  sourceEnv = process.env,
  cwd = process.cwd(),
): void {
  const {
    GITHUB_STEP_SUMMARY: summary,
    REVIEW_BASE_SHA: base = '',
    REVIEW_CONTRACT: contract,
    REVIEW_DIFFERENTIAL_EVIDENCE: differentialEvidence,
    REVIEW_HEAD_SHA: head = '',
    REVIEW_PATH: path,
  } = sourceEnv
  assert(summary, 'Expected a GitHub Actions summary file')
  assert(
    commitSha.test(base) && commitSha.test(head),
    'Expected pinned base and head commit IDs',
  )
  const env = { ...sourceEnv }
  delete env.GH_TOKEN
  delete env.GITHUB_TOKEN
  delete env.ACTIONS_ID_TOKEN_REQUEST_TOKEN
  delete env.ACTIONS_ID_TOKEN_REQUEST_URL
  const diagnosticsOnly =
    sourceEnv.REVIEW_DIAGNOSTICS_ONLY === 'true' || Boolean(contract?.trim())
  if (
    diagnosticsOnly &&
    !(sourceEnv.AIAH_REVIEW_BASE_URL && sourceEnv.AIAH_CONTEXT)
  ) {
    const message = contract?.trim()
      ? 'The supplied caller contract was not evaluated because model diagnostics were unavailable. No committed assertion verdict was produced.'
      : 'Model diagnostics unavailable: Gemma setup or review context was not ready. Committed assertion results are reported in the earlier review step.'
    appendFileSync(
      summary,
      '## Focused review diagnostics\n\n' + message + '\n',
    )
    throw new Error('Focused review model diagnostics were unavailable.')
  }
  const run = spawnSync(
    process.execPath,
    [
      'scripts/pullfrog/review.mts',
      '--base',
      base,
      '--head',
      head,
      ...(path ? ['--path', path] : []),
      ...(contract?.trim() ? ['--contract', contract] : []),
      ...(differentialEvidence
        ? ['--differential-evidence', differentialEvidence]
        : []),
      diagnosticsOnly ? '--diagnostics-only' : '--verify-only',
    ],
    { cwd, encoding: 'utf8', env, maxBuffer: 1024 * 1024 },
  )
  const delimiter = randomUUID()
  function logDiagnostics(...parts: Array<string | undefined>): void {
    const diagnostic = parts.filter(Boolean).join('\n').trim()
    if (!diagnostic) {
      return
    }
    // Disable workflow commands while forwarding child diagnostics. They may
    // contain untrusted text from a diff, a model response, or a thrown error.
    process.stdout.write('::stop-commands::' + delimiter + '\n')
    process.stdout.write(diagnostic + '\n')
    process.stdout.write('::' + delimiter + '::\n')
  }
  const output = (run.stdout ?? '').trim()
  const failed = run.error || run.status !== 0 || (!diagnosticsOnly && !output)
  const heading = diagnosticsOnly
    ? 'Focused review diagnostics'
    : 'Focused code review'
  const report = diagnosticsOnly
    ? 'Model diagnostics ' +
      (failed ? 'incomplete' : 'completed') +
      '. See the run log.'
    : [output, failed && 'Focused review incomplete. See the run log.']
        .filter(Boolean)
        .join('\n')
  logDiagnostics(
    run.stderr,
    run.error?.message,
    diagnosticsOnly ? output : undefined,
  )
  const escaped = report
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
  const proofBadge = diagnosticsOnly
    ? extractProofBadgeFromDiagnostics(output)
    : undefined
  appendFileSync(
    summary,
    '## ' +
      heading +
      '\n\n<pre>' +
      escaped +
      '</pre>\n' +
      (proofBadge !== undefined ? '\n' + proofBadge + '\n' : ''),
  )
  logDiagnostics(report)
  if (failed) {
    throw new Error(
      'Focused review failed. Diagnostics are in the action log; see the partial results in the job summary.',
    )
  }
}

if (isMainModule(import.meta.url)) {
  void runMain(() => {
    if (process.argv[2] === '--resolve') {
      pinReviewRefs()
    } else if (process.argv[2] === '--native-shadow') {
      runNativeShadowReview()
    } else {
      runReviewWorkflow()
    }
  }, SCRIPT_META)
}
