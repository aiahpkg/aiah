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

function hasExecutableSvgPayload(telemetry: FontTelemetryInput): boolean {
  return (
    telemetry.svg?.present === true &&
    (telemetry.svg.hasScript ||
      telemetry.svg.hasEventHandler ||
      telemetry.svg.hasForeignObject ||
      telemetry.svg.hasJavascriptUri ||
      telemetry.svg.hasExternalRef)
  )
}

function hasDecompressionBombFinding(telemetry: FontTelemetryInput): boolean {
  return (
    Array.isArray(telemetry.findings) &&
    telemetry.findings.some(
      finding =>
        finding.code === 'decompression_bomb' && finding.severity === 'block',
    )
  )
}

function parseTelemetryInput(
  input: FontTelemetryInput | string,
): FontTelemetryInput | undefined {
  if (typeof input !== 'string') {
    return input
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

function collectExecutableSignals(
  telemetry: FontTelemetryInput,
  hasBomb: boolean,
): string[] {
  const svg = telemetry.svg
  const entries: ReadonlyArray<readonly [boolean, string]> = [
    [telemetry.hasWasmTable === true, 'wasm_table'],
    [svg?.hasScript === true, 'svg_script'],
    [svg?.hasEventHandler === true, 'svg_event_handler'],
    [svg?.hasForeignObject === true, 'svg_foreign_object'],
    [svg?.hasJavascriptUri === true, 'svg_javascript_uri'],
    [svg?.hasExternalRef === true, 'svg_external_ref'],
    [hasBomb, 'decompression_bomb'],
  ]
  return entries.filter(([active]) => active).map(([, signal]) => signal)
}

/**
 * Deterministic fail-closed guardrail layer applied on top of model triage
 * output: executable font tables (`Wasm` or active `SVG `), decompression
 * bombs, and tampered allowlist pins can never be downgraded below `block`.
 */
export function enforceFontTriageGuardrails(
  telemetry: FontTelemetryInput,
  candidate: FontTriage,
): FontTriage {
  const hasBomb = hasDecompressionBombFinding(telemetry)
  if (telemetry.hasWasmTable || hasExecutableSvgPayload(telemetry) || hasBomb) {
    const forcedSignals = new Set([
      ...candidate.topSignals,
      ...collectExecutableSignals(telemetry, hasBomb),
    ])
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
    telemetry.allowlist.hashMatched === false &&
    candidate.verdict !== 'block'
  ) {
    return {
      classification: 'visual-redaction-or-spoofing',
      confidence: 'high',
      summary:
        'Blocked by guardrail: pinned font SHA-256 does not match its allowlist entry.',
      topSignals: [
        ...new Set([...candidate.topSignals, 'allowlist_hash_mismatch']),
      ],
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
  const result = await model.promptStructured<FontTriage>(
    createFontTriagePrompt(input),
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
    opts?.enforceGuardrails === false
  ) {
    return result
  }
  const parsedInput = parseTelemetryInput(input)
  if (parsedInput === undefined) {
    return result
  }
  return {
    ...result,
    data: enforceFontTriageGuardrails(parsedInput, result.data),
  }
}
