import assert from 'node:assert/strict'

const runOrder = ['unmodified', 'adapter', 'adapter', 'unmodified'] as const

type Run = {
  lane: (typeof runOrder)[number]
  elapsedMs: number
  identity: string
}

type Range = {
  base: string
  head: string
  runs: [Run, Run, Run, Run]
}

export function readShadowRange(value: unknown): Range {
  const range = value as Range | null
  assert(
    range &&
      typeof range.base === 'string' &&
      typeof range.head === 'string' &&
      /^[a-f0-9]{40}$/.test(range.base) &&
      /^[a-f0-9]{40}$/.test(range.head) &&
      range.base !== range.head,
    'Expected pinned shadow timing range',
  )
  assert(
    Array.isArray(range.runs) &&
      range.runs.length === runOrder.length &&
      range.runs.every((run, index) => isShadowRun(run, runOrder[index]!)),
    'Expected four measured shadow runs in ABBA order',
  )
  return range
}

export function isShadowRun(value: unknown, lane: Run['lane']): boolean {
  const run = value as Run | null
  return (
    run?.lane === lane &&
    Number.isFinite(run.elapsedMs) &&
    run.elapsedMs > 0 &&
    typeof run.identity === 'string' &&
    /^[a-f0-9]{64}$/.test(run.identity)
  )
}

export function readShadowTimings(value: unknown) {
  const evidence = value as {
    scope?: unknown
    production?: unknown
    protocol?: unknown
    ranges?: unknown[]
  } | null
  assert(
    evidence?.scope === 'local-whole-pr-shadow' &&
      evidence.production === false &&
      evidence.protocol === 'serial-abba' &&
      Array.isArray(evidence.ranges) &&
      evidence.ranges.length > 0,
    'Expected measured local paired shadow timing evidence',
  )
  const ranges = evidence.ranges.map(readShadowRange)
  const unstableRanges: string[] = []
  let abSavingsMs = 0
  let baSavingsMs = 0
  const timings = ranges.map(({ base, head, runs }) => {
    const [aFirst, bSecond, bFirst, aSecond] = runs
    const pullRequest = `${base}:${head}`
    if (
      aFirst.identity !== aSecond.identity ||
      bFirst.identity !== bSecond.identity
    ) {
      unstableRanges.push(pullRequest)
    }
    abSavingsMs += aFirst.elapsedMs - bSecond.elapsedMs
    baSavingsMs += aSecond.elapsedMs - bFirst.elapsedMs
    return {
      pullRequest,
      base,
      head,
      baselineMs: (aFirst.elapsedMs + aSecond.elapsedMs) / 2,
      addonMs: (bFirst.elapsedMs + bSecond.elapsedMs) / 2,
    }
  })
  return { timings, unstableRanges, abSavingsMs, baSavingsMs }
}
