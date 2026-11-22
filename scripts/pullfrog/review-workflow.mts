// Resolve the requested snapshot without checking out proposed code. Only git
// and gh receive credentials; the model and witness verifier do not need them.
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import { appendFileSync } from 'node:fs'

import { isMainModule } from '../../src/is-main-module.mts'

export function resolveReviewRefs(
  target: string,
  sourceEnv: NodeJS.ProcessEnv,
  cwd: string,
): { base: string; head: string } {
  const sha = /^[0-9a-f]{40}$/
  let base: string
  let head: string
  if (sha.test(target)) {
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
      sha.test(base) && sha.test(head),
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

export function runReviewWorkflow(
  sourceEnv = process.env,
  cwd = process.cwd(),
): void {
  const {
    GITHUB_STEP_SUMMARY: summary,
    REVIEW_CONTRACT: contract,
    REVIEW_DIAGNOSTICS: modelDiagnostics,
    REVIEW_PATH: path,
    REVIEW_TARGET: target = '',
  } = sourceEnv
  assert(summary, 'Expected a GitHub Actions summary file')
  const { base, head } = resolveReviewRefs(target, sourceEnv, cwd)
  const env = { ...sourceEnv }
  delete env.GH_TOKEN
  delete env.GITHUB_TOKEN
  const diagnostics = modelDiagnostics === 'true' || Boolean(contract?.trim())
  const run = spawnSync(
    process.execPath,
    [
      'scripts/pullfrog/review.mts',
      '--base',
      base,
      '--head',
      head,
      ...(path ? ['--path', path] : []),
      ...(contract ? ['--contract', contract] : []),
      ...(diagnostics ? [] : ['--verify-only']),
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
  const failed = run.error || run.status !== 0
  const output = (run.stdout ?? '').trim()
  const report = failed
    ? [output, 'Focused review incomplete. See the run log.']
        .filter(Boolean)
        .join('\n')
    : output || 'No independently verified findings.'
  logDiagnostics(run.stderr, run.error?.message)
  const escaped = report
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
  appendFileSync(
    summary,
    '## Focused code review\n\n<pre>' + escaped + '</pre>\n',
  )
  process.stdout.write('::stop-commands::' + delimiter + '\n')
  process.stdout.write(report + '\n')
  process.stdout.write('::' + delimiter + '::\n')
  if (failed) {
    throw new Error(
      'Focused review failed. Diagnostics are in the action log; see the partial results in the job summary.',
    )
  }
}

if (isMainModule(import.meta.url)) {
  runReviewWorkflow()
}
