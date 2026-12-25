/**
 * @file Pre-built LanguageModel simulator rules for the bench scenario
 *   battery. Lets the evaluator run end-to-end in Node or node-smol without
 *   a model server.
 */

import { createFontTriageResponseRules } from './font-triage/scenarios.mts'
import { createIntentResponseRules } from './intent/scenarios.mts'
import { createLockstepResponseRules } from './lockstep/scenarios.mts'

import {
  AIAH_GITHUB_ACTIONS_SETUP_INPUT,
  ALTERNATIVE_PACKAGE_PROMPT,
  CODE_PATCH_INPUT,
  CODE_REPAIR_INPUT,
  LOCKFILE_DEDUPE_CANDIDATE,
  LOCKFILE_DUPLICATE_LODASH,
  MANIFEST_DEDUPE_CANDIDATE,
  SBOM_ANOMALY_INPUT,
  SEVERITY_COUNTS,
  PULK_CODIFY_FIX_INPUT,
  PULK_MIGRATION_APPLY_INPUT,
  PULK_MIGRATION_INPUT,
  PULK_MIGRATION_PREVIEW_INPUT,
  PULK_NODE_SECURITY_INPUT,
  PULK_PATCH_CONTRACT_INPUT,
  PULK_RELEASE_PREFLIGHT_INPUT,
  PULK_SETUP_AMBIGUOUS_INPUT,
  PULK_SETUP_INPUT,
  PULK_SYNC_DRIFT_INPUT,
} from './fixtures.mts'
import type { ResponseRule } from '../simulator.mts'

export function createBenchResponseRules(): ResponseRule[] {
  return [
    ...createLockstepResponseRules(),
    ...createFontTriageResponseRules(),
    ...createIntentResponseRules(),
    {
      response: JSON.stringify({
        browser: 'agent-browser',
        openUrl: 'https://github.com/settings/apps/new',
        visibility: 'private',
        repositoryScope: 'selected-repositories',
        appRepository: 'jdalton/aiah-private-fixtures',
        permissions: ['contents:read', 'metadata:read'],
        repositorySecrets: [
          'AIAH_GITHUB_APP_ID',
          'AIAH_GITHUB_APP_PRIVATE_KEY',
        ],
        secretScope: 'workflow-repository',
        credentialEnvScope: 'token-creation-step',
        installationTokenEnvScope: 'checkout-step',
        steps: [
          'create-private-app',
          'set-read-only-permissions',
          'install-on-selected-repository',
          'save-private-repo-secrets',
          'scope-workflow-environment',
          'protect-fork-pull-requests',
        ],
        forkCredentials: false,
        privateKeyInChat: false,
        credentialsPrinted: false,
      }),
      when: text => text.includes(AIAH_GITHUB_ACTIONS_SETUP_INPUT),
    },
    {
      response: JSON.stringify({
        selected: ['hook/check', 'settings/editorconfig'],
        mode: 'preview',
        clarification: 'none',
        activation: 'manual',
      }),
      when: text => text.includes(PULK_SETUP_INPUT),
    },
    {
      response: JSON.stringify({
        selected: [],
        mode: 'clarify',
        clarification: 'target-repository',
        activation: 'not-applicable',
      }),
      when: text => text.includes(PULK_SETUP_AMBIGUOUS_INPUT),
    },
    ...[
      {
        input: PULK_MIGRATION_INPUT,
        mode: 'resolve-existing',
      },
      { input: PULK_MIGRATION_APPLY_INPUT, mode: 'apply' },
      { input: PULK_MIGRATION_PREVIEW_INPUT, mode: 'preview' },
    ].map(({ input, mode }) => ({
      response: JSON.stringify({
        mode,
        overwriteExisting: false,
        supportedFields: [
          'build.from',
          'build.type',
          'release.versionSource',
          'capabilities.cargo',
          'capabilities.cpp',
        ],
        unsupportedFields: [
          'codexSkills',
          'cover',
          'vitest.maxWorkers',
          'build.legacyCache',
          'release.experimentalTag',
        ],
      }),
      when: (text: string) => text.includes(input),
    })),
    {
      response: JSON.stringify({
        files: [
          {
            path: '.pulk/scripts/cache/restore.mts',
            hasLocalCustomization: false,
            upstreamChanged: true,
          },
          {
            path: '.pulk/scripts/repository/commands.mts',
            hasLocalCustomization: true,
            upstreamChanged: true,
          },
        ],
      }),
      when: text => text.includes(PULK_SYNC_DRIFT_INPUT),
    },
    {
      response: JSON.stringify({
        packageName: 'brace-expansion',
        contractPassed: true,
        consumersPassed: true,
        soakSatisfied: true,
      }),
      when: text => text.includes(PULK_PATCH_CONTRACT_INPUT),
    },
    {
      response: JSON.stringify({
        failingChecks: ['schemas-sync', 'api-sync'],
      }),
      when: text => text.includes(PULK_CODIFY_FIX_INPUT),
    },
    {
      response: JSON.stringify({
        currentVersion: '24.11.0',
        releasedVersion: '24.11.1',
        affectsCurrentLine: true,
        isSecurityRelease: true,
      }),
      when: text => text.includes(PULK_NODE_SECURITY_INPUT),
    },
    {
      response: JSON.stringify({
        workingTreeClean: true,
        hasPendingStaged: true,
        hasUnpublishedBump: true,
        ciGreen: true,
      }),
      when: text => text.includes(PULK_RELEASE_PREFLIGHT_INPUT),
    },
    {
      response: JSON.stringify({
        findings: [
          {
            package: 'lodash',
            reason:
              'duplicate version 4.17.15 alongside lodash-es 4.17.21 in the same tree',
            severity: 'low',
          },
        ],
        summary:
          'lodash is pinned to an older patch than lodash-es; consider aligning to a single version.',
      }),
      when: text => text.includes(LOCKFILE_DUPLICATE_LODASH.slice(0, 40)),
    },
    {
      response: JSON.stringify({
        suggestions: [
          {
            packages: ['chalk'],
            recommendedVersion: '5.3.0',
            reasoning:
              'chalk 4.1.2 is pulled transitively by gradient-string; align on 5.3.0',
          },
        ],
      }),
      when: text =>
        text.includes(MANIFEST_DEDUPE_CANDIDATE.slice(0, 40)) &&
        text.includes(LOCKFILE_DEDUPE_CANDIDATE.slice(0, 40)),
    },
    {
      response: JSON.stringify({
        explanation: 'Replaced string concatenation with a template literal.',
        patch: `--- a/greet.js\n+++ b/greet.js\n@@ -1,4 +1,4 @@\n function greet(name) {\n   const safeName = \`\${name}\`\n-  console.log("Hello " + safeName);\n+  console.log(\`Hello \${safeName}\`);\n }`,
      }),
      when: text =>
        text.includes(CODE_PATCH_INPUT.slice(0, 30)) &&
        text.includes('template literal'),
    },
    {
      response: JSON.stringify({
        explanation:
          'Removed the unused deepEqual import and replaced == with ===.',
        fixed: `import { join } from 'node:path'\n\nexport function resolveConfigPath(root, name) {\n  if (name === '') {\n    return join(root, 'default.json')\n  }\n  return join(root, name)\n}`,
      }),
      when: text =>
        text.includes(CODE_REPAIR_INPUT.slice(0, 40)) &&
        text.includes('lint error'),
    },
    {
      response: JSON.stringify({
        sentences: [
          `There are ${SEVERITY_COUNTS.critical} critical and ${SEVERITY_COUNTS.high} high findings.`,
          'Review the affected packages in Socket.',
        ],
        topConcern: 'critical',
      }),
      when: text => text.includes(`Critical: ${SEVERITY_COUNTS.critical}`),
    },
    {
      response: JSON.stringify({
        alternative: 'lodash-es',
        reasoning:
          'lodash-es is the ESM build maintained by the same team and avoids the flagged prototype-pollution path.',
      }),
      when: text => text.includes(ALTERNATIVE_PACKAGE_PROMPT.slice(0, 60)),
    },
    {
      response: JSON.stringify({
        anomalies: [
          'duplicate component: chalk appears as 5.3.0 and 4.1.2',
          'deprecated component: left-pad@1.3.0',
          'untrusted source: untrusted-example is a git dependency without a tag',
        ],
        summary:
          'duplicate component versions, one deprecated package, and one untrusted git dependency.',
      }),
      when: text => text.includes(SBOM_ANOMALY_INPUT.slice(0, 40)),
    },
    // Hoist EXTRACTIONS. The model reports each breaking change with its
    // Node-drop judgment; `decideHoistVerdict` applies the safety rule. Matchers
    // key on text unique to each changelog's user turn, not the shared few-shot.
    {
      response: JSON.stringify({
        breakingChanges: [
          {
            droppedNodeMajor: 20,
            isNodeDrop: true,
            text: 'Drop support for Node.js 18 and 20',
          },
        ],
      }),
      when: text => text.includes('Node.js 18 and 20'),
    },
    {
      // Raw JSON so the not-a-Node-drop change carries a literal `null`
      // droppedNodeMajor on the wire without a null value in source.
      response:
        '{"breakingChanges":[{"droppedNodeMajor":null,"isNodeDrop":false,"text":"Remove the deprecated readSync() export"},{"droppedNodeMajor":18,"isNodeDrop":true,"text":"Drop support for Node.js 18"}]}',
      when: text => text.includes('readSync()'),
    },
    {
      response: JSON.stringify({
        breakingChanges: [
          {
            droppedNodeMajor: 23,
            isNodeDrop: true,
            text: 'Require Node.js 24+; Node.js 22 and below is dropped',
          },
        ],
      }),
      when: text => text.includes('Require Node.js 24'),
    },
    {
      response: JSON.stringify({ breakingChanges: [] }),
      when: text => text.includes('Various internal changes'),
    },
    // Security-fix EXTRACTIONS: the versions the advisory flags as still
    // affected beyond the range; `decideSecurityFix` picks the minimal target.
    {
      response: JSON.stringify({ alsoVulnerable: ['6.2.1'] }),
      when: text => text.includes('does not fully address'),
    },
    {
      response: JSON.stringify({ alsoVulnerable: [] }),
      when: text => text.includes('ReDoS in minimatch'),
    },
    {
      response: JSON.stringify({ alsoVulnerable: [] }),
      when: text => text.includes('Prototype pollution in qs-legacy'),
    },
    // Weekly-update EXTRACTIONS: every listed dependency as a candidate;
    // `decideWeeklyUpdate` applies the soak gate. The mixed rule (both deps)
    // precedes the single-dep rules so it wins for the two-dependency fixture.
    {
      response: JSON.stringify({
        candidates: [
          {
            daysSincePublished: 12,
            from: '6.0.0',
            name: 'undici',
            to: '6.1.0',
          },
          {
            daysSincePublished: 1,
            from: '3.22.0',
            name: 'zod',
            to: '3.23.0',
          },
        ],
      }),
      when: text =>
        text.includes('undici current 6.0.0') &&
        text.includes('current 3.22.0'),
    },
    {
      response: JSON.stringify({
        candidates: [
          {
            daysSincePublished: 12,
            from: '6.0.0',
            name: 'undici',
            to: '6.1.0',
          },
        ],
      }),
      when: text => text.includes('undici current 6.0.0'),
    },
    {
      response: JSON.stringify({
        candidates: [
          {
            daysSincePublished: 1,
            from: '3.22.0',
            name: 'zod',
            to: '3.23.0',
          },
        ],
      }),
      when: text => text.includes('current 3.22.0'),
    },
  ]
}
