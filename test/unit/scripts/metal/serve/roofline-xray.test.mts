import type { ChildProcess } from 'node:child_process'
import { EventEmitter } from 'node:events'
import {
  closeSync,
  ftruncateSync,
  mkdtempSync,
  openSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough, Writable } from 'node:stream'
import { afterEach, describe, expect, it, vi } from 'vitest'

import * as serveEntry from '../../../../../scripts/boot/metal/serve.mts'
import {
  formatRooflineXRay,
  MetalAdapter,
} from '../../../../../scripts/boot/metal/serve/adapter.mts'

interface FakeChildHandlers {
  readonly onStdinEnd?: (proc: FakeChildProcess) => void
}

class FakeChildProcess extends EventEmitter {
  readonly stdin: Writable
  readonly stdout = new PassThrough()
  readonly stderr = new PassThrough()
  pid = 4242
  exitCode: number | null = null
  signalCode: NodeJS.Signals | null = null
  killed = false

  private readonly _handlers: FakeChildHandlers

  constructor(handlers: FakeChildHandlers = {}) {
    super()
    this._handlers = handlers
    this.stdin = new Writable({
      write(_chunk, _encoding, callback) {
        callback()
      },
      final: callback => {
        callback()
        this._handlers.onStdinEnd?.(this)
      },
    })
  }

  pushStdout(text: string): void {
    this.stdout.write(text)
  }

  finish(code = 0, signal: NodeJS.Signals | null = null): void {
    if (this.exitCode !== null || this.signalCode !== null) {
      return
    }
    this.exitCode = code
    this.signalCode = signal
    this.stdout.end()
    this.stderr.end()
    this.emit('close', code, signal)
  }

  kill(signal: NodeJS.Signals | number = 'SIGTERM'): boolean {
    this.killed = true
    const sig: NodeJS.Signals = typeof signal === 'string' ? signal : 'SIGTERM'
    this.finish(1, sig)
    return true
  }
}

function asChildProcess(proc: FakeChildProcess): ChildProcess {
  return proc as unknown as ChildProcess
}

function parseTelemetryLines(
  stdoutChunks: readonly string[],
): Array<Record<string, unknown>> {
  return stdoutChunks
    .join('')
    .split('\n')
    .filter(line => line.startsWith('metal-generation '))
    .map(
      line =>
        JSON.parse(line.slice('metal-generation '.length)) as Record<
          string,
          unknown
        >,
    )
}

const cleanupPaths: string[] = []
const cleanupAdapters: MetalAdapter[] = []

function registerAdapter(adapter: MetalAdapter): MetalAdapter {
  cleanupAdapters.push(adapter)
  return adapter
}

function createModelFixture(modelBytes: number): {
  readonly guestDir: string
  readonly modelPath: string
} {
  const root = mkdtempSync(join(tmpdir(), 'aiah-roofline-'))
  cleanupPaths.push(root)
  const guestDir = mkdtempSync(join(root, 'guest-'))
  writeFileSync(join(guestDir, 'aiah-metal.elf'), Buffer.from('\x7fELF'))
  const modelPath = join(root, 'model.gguf')
  writeFileSync(modelPath, '')
  const fd = openSync(modelPath, 'r+')
  try {
    ftruncateSync(fd, modelBytes)
  } finally {
    closeSync(fd)
  }
  return { guestDir, modelPath }
}

afterEach(async () => {
  vi.restoreAllMocks()
  while (cleanupAdapters.length > 0) {
    const adapter = cleanupAdapters.pop()!
    await adapter.close()
  }
  while (cleanupPaths.length > 0) {
    rmSync(cleanupPaths.pop()!, { recursive: true, force: true })
  }
})

describe('Roofline X-Ray telemetry', () => {
  it('emits decode_tok_s, spec_accept_avg, draft_hit_pct, and est_dram_gb_s while preserving existing fields', async () => {
    // 2.0 GB sparse model file so weight bandwidth math is exact and readable.
    const modelBytes = 2_000_000_000
    const { guestDir, modelPath } = createModelFixture(modelBytes)
    const stdoutChunks: string[] = []

    // Deterministic timeline: startedAt = 1000, finish = 2000 (total_ms = 1000.0).
    let nowMs = 1000
    vi.spyOn(performance, 'now').mockImplementation(() => nowMs)

    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir,
        model: modelPath,
        tokenizer: () => ({}),
        stdoutWrite: chunk => {
          stdoutChunks.push(chunk)
        },
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                // 20 generated tokens, 4 spec events with 11 accepted drafts
                // => spec_accept_avg = (11 + 4) / 4 = 3.75
                // => singleTokSteps = max(0, 20 - 15 - 1) = 4
                // Prompt has 260 tokens, reuse 0 => prefillPasses = ceil(260 / 128) = 3
                // Total weight passes = 4 (spec) + 3 (prefill) + 4 (single) = 11
                // Weight bytes read = 11 * 2e9 = 22 GB over 1.0 s => 22.0 GB/s
                // Draft: 11 accepted / 16 drafted => 68.8%
                const tokens = Array.from(
                  { length: 20 },
                  (_, i) => `token ${100 + i}\n`,
                ).join('')
                proc.pushStdout(
                  'SMP workers ready: 4\n' +
                    'ISA: avx512-vnni\n' +
                    'spec-stats 4 11\n' +
                    'draft-stats 4 11 16\n' +
                    tokens,
                )
                nowMs = 2000
                proc.finish(0)
              },
            }),
          ),
      }),
    )

    const promptTokens = Array.from({ length: 260 }, (_, i) => i + 1)
    const generated = await adapter.generate(promptTokens, 20)
    expect(generated).toHaveLength(20)

    const records = parseTelemetryLines(stdoutChunks)
    expect(records).toHaveLength(1)
    const rec = records[0]!

    // Existing fields stay 100% unchanged.
    expect(rec['input_tokens']).toBe(260)
    expect(rec['output_tokens']).toBe(20)
    expect(rec['prefill_suffix_tokens']).toBe(260)
    expect(rec['reused_prefix_tokens']).toBe(0)
    expect(rec['total_ms']).toBe(1000)
    expect(rec['spec_events']).toBe(4)
    expect(rec['spec_accepted_drafts']).toBe(11)
    expect(rec['draft_events']).toBe(4)
    expect(rec['draft_accepted']).toBe(11)
    expect(rec['draft_drafted']).toBe(16)
    expect(rec['vcpus']).toBe(4)
    expect(rec['isa']).toBe('avx512-vnni')
    expect(rec['warm_guest']).toBe(false)
    expect(rec['error']).toBe('none')

    // New Roofline X-Ray fields.
    expect(rec['decode_tok_s']).toBe(20)
    expect(rec['spec_accept_avg']).toBe(3.75)
    expect(rec['draft_hit_pct']).toBe(68.8)
    expect(rec['est_dram_gb_s']).toBe(22)

    // End-to-end piping into formatRooflineXRay produces a valid 1-call table.
    const table = formatRooflineXRay(records)
    expect(table.split('\n')).toHaveLength(4)
    expect(table).toContain('3.75')
    expect(table).toContain('68.8%')
    expect(table).toContain('22.0')
  })

  it('computes non-speculative est_dram_gb_s after init() and omits spec/draft ratios when absent', async () => {
    const modelBytes = 1_000_000_000
    const { guestDir, modelPath } = createModelFixture(modelBytes)
    const stdoutChunks: string[] = []

    let nowMs = 500
    vi.spyOn(performance, 'now').mockImplementation(() => nowMs)

    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir,
        model: modelPath,
        tokenizer: () => ({}),
        stdoutWrite: chunk => {
          stdoutChunks.push(chunk)
        },
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                // 5 tokens, no spec/draft stats, 10 prompt tokens => prefillPasses = 1,
                // singleTokSteps = 5 - 0 - 1 = 4, total passes = 5 => 5 GB / 0.5 s = 10.0 GB/s.
                proc.pushStdout('token 1\ntoken 2\ntoken 3\ntoken 4\ntoken 5\n')
                nowMs = 1000
                proc.finish(0)
              },
            }),
          ),
      }),
    )
    await adapter.init()

    const generated = await adapter.generate([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5)
    expect(generated).toEqual([1, 2, 3, 4, 5])

    const records = parseTelemetryLines(stdoutChunks)
    expect(records).toHaveLength(1)
    const rec = records[0]!

    expect(rec['decode_tok_s']).toBe(10)
    expect(rec['est_dram_gb_s']).toBe(10)
    expect(rec).not.toHaveProperty('spec_accept_avg')
    expect(rec).not.toHaveProperty('draft_hit_pct')
  })

  it('sets decode_tok_s to 0 on zero wall time and omits est_dram_gb_s when modelPath is absent', async () => {
    const stdoutChunks: string[] = []
    vi.spyOn(performance, 'now').mockReturnValue(1000)

    const adapter = registerAdapter(
      new MetalAdapter({
        guestDir: 'unused',
        tokenizer: () => ({}),
        stdoutWrite: chunk => {
          stdoutChunks.push(chunk)
        },
        spawnImpl: () =>
          asChildProcess(
            new FakeChildProcess({
              onStdinEnd: proc => {
                proc.pushStdout('token 7\n')
                proc.finish(0)
              },
            }),
          ),
      }),
    )

    expect(await adapter.generate([1, 2], 1)).toEqual([7])
    const records = parseTelemetryLines(stdoutChunks)
    expect(records).toHaveLength(1)
    expect(records[0]!['total_ms']).toBe(0)
    expect(records[0]!['decode_tok_s']).toBe(0)
    expect(records[0]).not.toHaveProperty('est_dram_gb_s')
    expect(records[0]).not.toHaveProperty('spec_accept_avg')
    expect(records[0]).not.toHaveProperty('draft_hit_pct')
  })
})

describe('formatRooflineXRay', () => {
  it('is exported from both serve/adapter.mts and serve.mts', () => {
    expect(serveEntry.formatRooflineXRay).toBe(formatRooflineXRay)
  })

  it('returns an empty string for empty records', () => {
    expect(formatRooflineXRay([])).toBe('')
  })

  it('formats a compact aligned Markdown table with per-call metrics and totals', () => {
    const table = formatRooflineXRay([
      {
        output_tokens: 120,
        total_ms: 2000,
        decode_tok_s: 60,
        spec_events: 25,
        spec_accepted_drafts: 75,
        spec_accept_avg: 4,
        draft_accepted: 75,
        draft_drafted: 100,
        draft_hit_pct: 75,
        est_dram_gb_s: 40,
      },
      {
        output_tokens: 180,
        total_ms: 3000,
        decode_tok_s: 60,
        spec_events: 35,
        spec_accepted_drafts: 140,
        spec_accept_avg: 5,
        draft_accepted: 140,
        draft_drafted: 175,
        draft_hit_pct: 80,
        est_dram_gb_s: 60,
      },
    ])

    const lines = table.split('\n')
    expect(lines).toHaveLength(5)
    expect(lines[0]).toContain('Call')
    expect(lines[0]).toContain('Tokens')
    expect(lines[0]).toContain('Wall ms')
    expect(lines[0]).toContain('tok/s')
    expect(lines[0]).toContain('Spec')
    expect(lines[0]).toContain('Avg Accept')
    expect(lines[0]).toContain('Draft Hit %')
    expect(lines[0]).toContain('Est DRAM GB/s')

    // Every row has equal character width (aligned columns).
    const rowWidths = new Set(lines.map(line => line.length))
    expect(rowWidths.size).toBe(1)

    // Call 1 row
    expect(lines[2]).toMatch(
      /\|\s*1\s*\|\s*120\s*\|\s*2000\.0\s*\|\s*60\.0\s*\|\s*25\s*\|\s*4\.00\s*\|\s*75\.0%\s*\|\s*40\.0\s*\|/,
    )
    // Call 2 row
    expect(lines[3]).toMatch(
      /\|\s*2\s*\|\s*180\s*\|\s*3000\.0\s*\|\s*60\.0\s*\|\s*35\s*\|\s*5\.00\s*\|\s*80\.0%\s*\|\s*60\.0\s*\|/,
    )
    // Total row:
    // tokens = 300, wall = 5000.0, tok/s = 60.0, spec = 60
    // spec_accept_avg = (100 + 175) / 60 = 4.58
    // draft_hit_pct = (215 * 100) / 275 = 78.2%
    // est_dram_gb_s = (40*2000 + 60*3000) / 5000 = 52.0
    expect(lines[4]).toMatch(
      /\|\s*Total\s*\|\s*300\s*\|\s*5000\.0\s*\|\s*60\.0\s*\|\s*60\s*\|\s*4\.58\s*\|\s*78\.2%\s*\|\s*52\.0\s*\|/,
    )
  })

  it('derives missing ratios from base telemetry fields and renders "-" for unavailable metrics', () => {
    const table = formatRooflineXRay([
      {
        output_tokens: 50,
        total_ms: 1000,
        spec_events: 10,
        spec_accepted_drafts: 25,
        draft_accepted: 25,
        draft_drafted: 50,
      },
      {
        output_tokens: 25,
        total_ms: 500,
      },
    ])

    const lines = table.split('\n')
    expect(lines).toHaveLength(5)
    // Call 1 derives tok/s=50.0, avg accept=3.50, draft hit=50.0%, est DRAM=-
    expect(lines[2]).toMatch(
      /\|\s*1\s*\|\s*50\s*\|\s*1000\.0\s*\|\s*50\.0\s*\|\s*10\s*\|\s*3\.50\s*\|\s*50\.0%\s*\|\s*-\s*\|/,
    )
    // Call 2 has no spec, draft, or DRAM
    expect(lines[3]).toMatch(
      /\|\s*2\s*\|\s*25\s*\|\s*500\.0\s*\|\s*50\.0\s*\|\s*-\s*\|\s*-\s*\|\s*-\s*\|\s*-\s*\|/,
    )
    // Total row aggregates cleanly
    expect(lines[4]).toMatch(
      /\|\s*Total\s*\|\s*75\s*\|\s*1500\.0\s*\|\s*50\.0\s*\|\s*10\s*\|\s*3\.50\s*\|\s*50\.0%\s*\|\s*-\s*\|/,
    )
  })
})
