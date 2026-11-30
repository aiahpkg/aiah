/**
 * @file Vitiate coverage-guided fuzz target (Tier 2) for the shim protocol,
 *   control-token, semver, and SBOM parsing boundaries. Feeds SWC-coverage-
 *   guided mutated bytes through every untrusted-input parser with Vitiate's
 *   crash and prototype-pollution detectors active. Run via `pnpm run
 *   test:fuzz`.
 */

import { fuzz } from '@vitiate/core'

import { parseControlTokens } from '../../src/control-tokens.mts'
import { findSbomAnomalies } from '../../src/sbom-scan.mts'
import {
  compareSemverVersions,
  isVersionInAffectedRange,
} from '../../src/semver.mts'
import { parseArguments } from '../../src/shim/openai.mts'
import {
  closeUnbalancedJson,
  extractToolCall,
} from '../../src/shim/protocol.mts'

const allowedTools = new Set([
  'read_file',
  'glob',
  'grep',
  'pullfrog_set_output',
])

fuzz('shim protocol parsers never throw on arbitrary bytes', data => {
  const text = data.toString('utf8')
  extractToolCall(text, allowedTools)
  closeUnbalancedJson(text)
  parseArguments(text)
})

fuzz(
  'control-token, semver, and SBOM parsers never throw on arbitrary bytes',
  data => {
    const text = data.toString('utf8')
    parseControlTokens(text)
    findSbomAnomalies(text)
    const mid = Math.floor(text.length / 2)
    const left = text.slice(0, mid)
    const right = text.slice(mid)
    compareSemverVersions(left, right)
    isVersionInAffectedRange(left, right)
  },
)
