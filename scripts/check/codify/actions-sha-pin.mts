import { globSync, readFileSync } from 'node:fs'
import path from 'node:path'

import { isMap, isScalar, isSeq, LineCounter, parseDocument } from 'yaml'

import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'

const SHA40_RE = /^[0-9a-f]{40}$/
const ACTION_PIN_RE =
  /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+(?:\/[^\s@]+)?@[0-9a-f]{40}$/

function validateActionUsesNode(
  node: unknown,
  relPath: string,
  lineCounter: LineCounter,
  errors: string[],
): void {
  if (!isScalar(node) || typeof node.value !== 'string') {
    return
  }
  const ref = node.value.trim()
  if (!ref || ref.startsWith('./') || ref.startsWith('docker://')) {
    return
  }
  const atIndex = ref.indexOf('@')
  const sha = atIndex >= 0 ? ref.slice(atIndex + 1) : ''
  if (!ACTION_PIN_RE.test(ref) || !SHA40_RE.test(sha)) {
    const offset = node.range?.[0] ?? 0
    const line = lineCounter.linePos(offset).line
    errors.push(
      `${relPath}:${line} uses unpinned GitHub Action "${ref}" (must be pinned to a 40-char commit SHA).`,
    )
  }
}

function inspectStepsSequence(
  stepsNode: unknown,
  relPath: string,
  lineCounter: LineCounter,
  errors: string[],
): void {
  if (!isSeq(stepsNode)) {
    return
  }
  for (const step of stepsNode.items) {
    if (isMap(step)) {
      validateActionUsesNode(
        step.get('uses', true),
        relPath,
        lineCounter,
        errors,
      )
    }
  }
}

function inspectWorkflowFileActions(
  root: string,
  relPath: string,
  errors: string[],
): void {
  const raw = readFileSync(path.resolve(root, relPath), 'utf8')
  const lineCounter = new LineCounter()
  const doc = parseDocument(raw, { lineCounter })
  if (doc.errors.length > 0) {
    errors.push(`${relPath} has invalid YAML: ${doc.errors[0]!.message}`)
    return
  }
  const jobs = doc.get('jobs', true)
  if (isMap(jobs)) {
    for (const pair of jobs.items) {
      if (!isMap(pair.value)) {
        continue
      }
      validateActionUsesNode(
        pair.value.get('uses', true),
        relPath,
        lineCounter,
        errors,
      )
      inspectStepsSequence(
        pair.value.get('steps', true),
        relPath,
        lineCounter,
        errors,
      )
    }
  }
  inspectStepsSequence(
    doc.getIn(['runs', 'steps'], true),
    relPath,
    lineCounter,
    errors,
  )
}

export function checkActionsShaPins(root = REPO_ROOT): CodifyCheckResult {
  const errors: string[] = []
  const workflowFiles = [
    ...globSync('.github/workflows/*.{yml,yaml}', { cwd: root }),
    ...globSync('.github/actions/**/action.{yml,yaml}', { cwd: root }),
  ].toSorted()

  for (const relPath of workflowFiles) {
    inspectWorkflowFileActions(root, relPath, errors)
  }

  return {
    id: 'actions-sha-pin',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? `All external GitHub Actions across ${workflowFiles.length} workflow/action files are SHA-pinned.`
        : `${errors.length} unpinned GitHub Action reference(s).`,
    errors,
  }
}
