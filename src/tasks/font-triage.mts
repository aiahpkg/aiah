/**
 * @file Font-security triage task. The model classifies deterministic font
 *   inspection telemetry into a structured category and verdict, while
 *   deterministic guardrails (`enforceFontTriageGuardrails`) guarantee that
 *   executable font tables (`Wasm` or active `SVG `) and tampered SHA-256 pins
 *   can never be downgraded to `allow`.
 */

import { validate as validateFontTriage } from '../schemas/generated/font-triage.compiled.mjs'
import { createCompiledSchemaLike } from '../schemas/parse.mts'
import {
  createFontTriagePrompt,
  FONT_TRIAGE_FEW_SHOT,
  FONT_TRIAGE_PREFILL,
  FONT_TRIAGE_SYNONYM_MAP,
  FONT_TRIAGE_SYSTEM_PROMPT,
} from '../prompts/font-triage.mts'
import type {
  FontAllowlistContext,
  FontTelemetryInput,
  FontTriage,
  FontTriageClassification,
  FontTriageConfidence,
  FontTriageVerdict,
} from '../prompts/font-triage.mts'
import type { AiahModel } from '../model/index.mts'
import type { TaskResult } from '../types.mts'

export type {
  FontAllowlistContext,
  FontTelemetryInput,
  FontTriage,
  FontTriageClassification,
  FontTriageConfidence,
  FontTriageVerdict,
}

export const FontTriageSchemaObject = {
  type: 'object',
  additionalProperties: false,
  required: [
    'classification',
    'verdict',
    'confidence',
    'topSignals',
    'summary',
  ],
  properties: {
    classification: {
      type: 'string',
      enum: [
        'benign-typography',
        'intentional-pinned-masking',
        'embedded-program-or-highlighter',
        'visual-redaction-or-spoofing',
        'executable-font-malware',
      ],
    },
    verdict: {
      type: 'string',
      enum: ['allow', 'review', 'block'],
    },
    confidence: {
      type: 'string',
      enum: ['high', 'medium', 'low'],
    },
    topSignals: {
      type: 'array',
      items: { type: 'string' },
    },
    summary: { type: 'string' },
  },
} as const

const FontTriageSchemaLike = createCompiledSchemaLike<FontTriage>(
  'FontTriage',
  validateFontTriage,
)

export interface FontTriageOptions {
  enforceGuardrails?: boolean | undefined
}

function hasWasmPayload(telemetry: FontTelemetryInput): boolean {
  return (
    telemetry.hasWasmTable === true ||
    (typeof telemetry.wasmBytes === 'number' && telemetry.wasmBytes >= 0) ||
    (Array.isArray(telemetry.tables) && telemetry.tables.includes('Wasm'))
  )
}

function hasExecutableSvgPayload(telemetry: FontTelemetryInput): boolean {
  const svg = telemetry.svg
  return (
    svg !== null &&
    typeof svg === 'object' &&
    (svg.hasScript === true ||
      svg.hasEventHandler === true ||
      svg.hasForeignObject === true ||
      svg.hasJavascriptUri === true ||
      svg.hasExternalRef === true)
  )
}

function hasDecompressionBombFinding(telemetry: FontTelemetryInput): boolean {
  return (
    Array.isArray(telemetry.findings) &&
    telemetry.findings.some(
      finding =>
        finding !== null &&
        typeof finding === 'object' &&
        finding.code === 'decompression_bomb' &&
        finding.severity === 'block',
    )
  )
}

function parseTelemetryInput(
  input: FontTelemetryInput | string,
): FontTelemetryInput | undefined {
  if (typeof input !== 'string') {
    return input !== null && typeof input === 'object' && !Array.isArray(input)
      ? input
      : undefined
  }
  try {
    const parsed: unknown = JSON.parse(input)
    if (
      parsed !== null &&
      typeof parsed === 'object' &&
      !Array.isArray(parsed)
    ) {
      return parsed as FontTelemetryInput
    }
  } catch {
    return undefined
  }
  return undefined
}

function appendExecutableSignals(
  signals: Set<string>,
  telemetry: FontTelemetryInput,
  hasWasm: boolean,
  hasBomb: boolean,
): void {
  if (hasWasm) {
    signals.add('wasm_table')
  }
  const svg = telemetry.svg
  if (svg?.hasScript === true) {
    signals.add('svg_script')
  }
  if (svg?.hasEventHandler === true) {
    signals.add('svg_event_handler')
  }
  if (svg?.hasForeignObject === true) {
    signals.add('svg_foreign_object')
  }
  if (svg?.hasJavascriptUri === true) {
    signals.add('svg_javascript_uri')
  }
  if (svg?.hasExternalRef === true) {
    signals.add('svg_external_ref')
  }
  if (hasBomb) {
    signals.add('decompression_bomb')
  }
}

/**
 * Deterministic fail-closed guardrail layer applied on top of model triage
 * output: executable font tables (`Wasm` or active `SVG `), decompression
 * bombs, tampered allowlist pins, and unpinned masking claims can never be
 * downgraded below `block`.
 */
export function enforceFontTriageGuardrails(
  telemetry: FontTelemetryInput,
  candidate: FontTriage,
): FontTriage {
  const hasWasm = hasWasmPayload(telemetry)
  const hasBomb = hasDecompressionBombFinding(telemetry)
  if (hasWasm || hasExecutableSvgPayload(telemetry) || hasBomb) {
    const forcedSignals = new Set(candidate.topSignals)
    appendExecutableSignals(forcedSignals, telemetry, hasWasm, hasBomb)
    return {
      classification: 'executable-font-malware',
      confidence: 'high',
      summary:
        candidate.classification === 'executable-font-malware'
          ? candidate.summary
          : 'Blocked by guardrail: font contains executable Wasm, active SVG, or decompression bomb.',
      topSignals: [...forcedSignals],
      verdict: 'block',
    }
  }

  if (
    telemetry.allowlist?.pinned === true &&
    telemetry.allowlist.hashMatched === false
  ) {
    const signals = new Set(candidate.topSignals)
    signals.add('allowlist_hash_mismatch')
    if (
      candidate.verdict === 'block' &&
      (candidate.classification === 'visual-redaction-or-spoofing' ||
        candidate.classification === 'executable-font-malware')
    ) {
      return {
        ...candidate,
        topSignals: [...signals],
      }
    }
    return {
      classification: 'visual-redaction-or-spoofing',
      confidence: 'high',
      summary:
        'Blocked by guardrail: pinned font SHA-256 does not match its allowlist entry.',
      topSignals: [...signals],
      verdict: 'block',
    }
  }

  if (
    candidate.classification === 'intentional-pinned-masking' &&
    !(
      telemetry.allowlist?.pinned === true &&
      telemetry.allowlist.hashMatched === true
    )
  ) {
    const signals = new Set(candidate.topSignals)
    signals.add('unpinned_masking_claim')
    return {
      classification: 'visual-redaction-or-spoofing',
      confidence: 'high',
      summary:
        'Blocked by guardrail: intentional-pinned-masking requires a matching SHA-256 allowlist pin.',
      topSignals: [...signals],
      verdict: 'block',
    }
  }

  return candidate
}

export async function triageFont(
  model: AiahModel,
  input: FontTelemetryInput | string,
  options?: FontTriageOptions | undefined,
): Promise<TaskResult<FontTriage>> {
  const opts = { __proto__: null, ...options } as typeof options
  const parsedInput = parseTelemetryInput(input)
  const result = await model.promptStructured<FontTriage>(
    createFontTriagePrompt(parsedInput ?? input),
    {
      initialPrompts: [
        { content: FONT_TRIAGE_SYSTEM_PROMPT, role: 'system' },
        ...FONT_TRIAGE_FEW_SHOT,
      ],
      prefill: FONT_TRIAGE_PREFILL,
      responseConstraint: FontTriageSchemaObject,
      schema: FontTriageSchemaLike,
      synonymMap: FONT_TRIAGE_SYNONYM_MAP,
    },
  )
  if (
    !result.ok ||
    result.data === undefined ||
    opts?.enforceGuardrails === false ||
    parsedInput === undefined
  ) {
    return result
  }
  return {
    ...result,
    data: enforceFontTriageGuardrails(parsedInput, result.data),
  }
}
