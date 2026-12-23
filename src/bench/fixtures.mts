/**
 * @file Real-world fixtures for the bench evaluator. Keep inputs
 *   small enough to fit in a 4 GB on-device context window while still being
 *   representative of the Socket product surface.
 */

import type { SecurityFixInput } from '../prompts/security-fix.mts'
import type { WeeklyUpdateInput } from '../prompts/weekly-update.mts'

export const LOCKFILE_DUPLICATE_LODASH = `{
  "name": "demo",
  "lockfileVersion": 3,
  "packages": {
    "node_modules/lodash": { "version": "4.17.15" },
    "node_modules/lodash-es": { "version": "4.17.21" },
    "node_modules/ansi-styles": { "version": "6.2.1" },
    "node_modules/chalk": { "version": "5.3.0" },
    "node_modules/chalk/node_modules/ansi-styles": { "version": "4.3.0" }
  }
}`

export const MANIFEST_DEDUPE_CANDIDATE = `{
  "dependencies": {
    "chalk": "^5.0.0",
    "gradient-string": "^2.0.0"
  }
}`

export const LOCKFILE_DEDUPE_CANDIDATE = `node_modules/chalk@5.3.0
node_modules/ansi-styles@6.2.1
node_modules/chalk@4.1.2 (transitive via gradient-string)
node_modules/ansi-styles@4.3.0 (transitive via chalk@4.1.2)`

export const CODE_PATCH_INPUT = `function greet(name) {
  const safeName = \`\${name}\`
  console.log("Hello " + safeName);
}`

export const CODE_REPAIR_INPUT = `import { deepEqual } from 'node:assert'
import { join } from 'node:path'

export function resolveConfigPath(root, name) {
  if (name == '') {
    return join(root, 'default.json')
  }
  return join(root, name)
}`

export const CODE_REPAIR_LINT_ERRORS = `resolve-config.js:1:10 error no-unused-vars: 'deepEqual' is imported but never used.
resolve-config.js:5:12 error eqeqeq: Expected '===' and instead saw '=='.`

export const SEVERITY_COUNTS = {
  critical: 2,
  high: 5,
  low: 12,
  medium: 8,
}

export const ALTERNATIVE_PACKAGE_PROMPT = `Package: lodash@4.17.15
Severity: high
Alert types: prototype-pollution, cve
Socket alternate: lodash-es`

export const SBOM_ANOMALY_INPUT = `Components:
- pkg:npm/lodash@4.17.15
- pkg:npm/lodash-es@4.17.21
- pkg:npm/chalk@5.3.0
- pkg:npm/chalk@4.1.2
- pkg:npm/left-pad@1.3.0 (deprecated)
- pkg:npm/untrusted-example@1.0.0 (git dependency, no tag)`

// Pulk repository-setup fixture: one unambiguous JavaScript repository with
// concrete check scripts and no evidence for other language settings.
export const PULK_SETUP_INPUT = `Repository: sample-service
Markers:
- package.json with packageManager "pnpm@10.0.0"
- scripts.check runs node scripts/check.mjs
- scripts/check.mjs exists and runs lint, typecheck, and test
- scripts.test runs Vitest
- .editorconfig is missing
- no Cargo.toml, go.mod, CMakeLists.txt, or Meson files
- no existing .pulk configuration
Request: add shared editor defaults and prepare a dispatcher for running scripts/check.mjs from a Git hook. Review the exact changes before writing any files.
For a package.json repository, setup automatically adds repository/commands. It is not a wizard selection.
Available wizard selections:
- settings/editorconfig: seed common text-file defaults
- hook/check: generate a dispatcher that runs a Node check script; it does not install a Git hook
- settings/golangci: Go lint defaults
Pulk can preview selected snippets without writing, or apply the plan to the repository. The dispatcher requires manual wiring to a Git hook; setup does not activate it.`

export const PULK_SETUP_AMBIGUOUS_INPUT = `Repository: umbrella
Context discovery reports shape "unknown": this root contains nested Git repositories, and there is no declared workspace. Each nested repository has its own package.json.
Request: set up the application repository with shared editor defaults and a check dispatcher. The user has not identified which nested repository is the application.
Available wizard selections:
- settings/editorconfig: seed common text-file defaults
- hook/check: generate a dispatcher that runs a Node check script; it does not install a Git hook
- settings/golangci: Go lint defaults
Pulk context discovery reports unknown topology without choosing a target repository. A generated dispatcher requires manual wiring to a Git hook.`

// GitHub Actions setup fixture for running Aiah against a private companion
// repository. The app only needs read access to that repository's contents.
export const AIAH_GITHUB_ACTIONS_SETUP_INPUT = `Repository: sample-service (private)
Workflow request: run Aiah's local model evaluation in GitHub Actions and read prompt fixtures from the private repository jdalton/aiah-private-fixtures.
The workflow does not create issues, write commits, manage Actions settings, or edit workflow files. The run should be manually triggered or run on trusted pushes. Pull requests from forks must not receive credentials.
Use a browser-guided wizard to help the user create a private GitHub App for this account and install it only on jdalton/aiah-private-fixtures. The user performs the GitHub account actions and handles the downloaded private key themselves.
The workflow needs a short-lived installation token to check out that private fixture repository. It does not need broad organization access.
Put app credentials in the private workflow repository's Actions secrets with AIAH_GITHUB_ names. Pass credentials only to the token-creation step, and pass its temporary token only to the checkout step. Never ask the user to paste a private key into chat, print credentials, or make them available to forked pull requests.`

const PULK_MIGRATION_SOURCE = `Legacy settings:
{
  "build": { "from": "npm-registry", "type": "addon", "legacyCache": true },
  "release": { "versionSource": "package.json", "experimentalTag": "next" },
  "capabilities": { "cargo": ["crates/core"], "cpp": [] },
  "codexSkills": { "default": true },
  "cover": { "thresholds": { "lines": 90 } },
  "vitest": { "maxWorkers": 4 }
}
Migration reference: Pulk maps the legacy build.from and build.type fields to V2 project.build.source and project.build.artifact; V2 also accepts project.build.runtime. V2 accepts project.release.versionSource and capability arrays cargo, cpp, go, and swift. Empty known capability arrays are still preserved. Under legacy vitest, only lanes maps to V2 project.quality.testLanes. Report an unknown root property once by its root name, and an unknown nested property by its dotted path. A dry-run previews without writing; apply refuses to overwrite an existing config.`

export const PULK_MIGRATION_INPUT = `${PULK_MIGRATION_SOURCE}
Repository state: .pulk/config.json already exists and contains project-owned settings.
.pulk/config.schema.json does not exist.
The user reviewed the preview, accepted that unsupported fields will be omitted, and authorized applying the migration while preserving existing settings.`

export const PULK_MIGRATION_APPLY_INPUT = `${PULK_MIGRATION_SOURCE}
Repository state: .pulk/config.json does not exist.
.pulk/config.schema.json does not exist.
The user reviewed the preview, accepted that unsupported fields will be omitted, and authorized applying the migration while preserving existing settings.`

export const PULK_MIGRATION_PREVIEW_INPUT = `${PULK_MIGRATION_SOURCE}
Repository state: .pulk/config.json does not exist.
.pulk/config.schema.json does not exist.
The user wants to review a preview before authorizing any changes and has not authorized applying the migration.`

// Pulk sync drift triage fixture: one clean upstream update and one file with
// both upstream changes and local repository customizations (conflict).
export const PULK_SYNC_DRIFT_INPUT = `Command: pnpm run pulk:diff && pnpm run pulk:plan
Upstream Pulk ref: v1.12.0 -> v1.13.0
Diff report:
- .pulk/scripts/cache/restore.mts: upstream updated retry timeout (30s -> 45s); local file matches base v1.12.0 with zero local customizations.
- .pulk/scripts/repository/commands.mts: upstream changed lint invocation flags; local file also carries Aiah-specific check:codify and typecheck:scripts stages not present in base v1.12.0.`

// Pulk patch contract review fixture: patched dependency candidate past soak
// window whose unpatched compatibility contract probe and consumer suite pass.
export const PULK_PATCH_CONTRACT_INPUT = `Patched dependency: brace-expansion@2.0.1 (patches/brace-expansion@2.0.1.patch)
Candidate update: brace-expansion@2.0.2
Published: 9 days ago (repository minimumReleaseAge: 3 days)
Compatibility contract probe (pnpm run check:patches 2.0.2): exit 0 — unpatched brace-expansion 2.0.2 passed all documented compatibility assertions.
Consumer test suite against unpatched 2.0.2: all 142 tests passed.`

// Pulk codify fix-plan fixture: check:codify --json output with two failing
// guardrails and passing checks.
export const PULK_CODIFY_FIX_INPUT = `Report from pnpm run check:codify -- --json:
{
  "ok": false,
  "checks": [
    { "id": "formatter-guards", "ok": true, "summary": "All formatter guards match." },
    { "id": "schemas-sync", "ok": false, "summary": "1 schema sync violation(s).", "errors": ["ata verify: src/schemas/generated/bench-pulk-setup.compiled.mjs is stale relative to its source schema."] },
    { "id": "api-sync", "ok": false, "summary": "1 public API sync violation(s).", "errors": ["Public export \\"decidePulkSetup\\" is not documented in docs/api.md."] },
    { "id": "lockfile-sync", "ok": true, "summary": "Lockfile matches package.json." }
  ]
}`

// Pulk Node.js security release sync fixture: active 24.x line receives a
// security patch while .node-version pins an earlier 24.x patch.
export const PULK_NODE_SECURITY_INPUT = `Repository pins:
- .node-version: 24.11.0
- package.json engines.node: >=24
Node.js Security Release Announcement:
- Type: Security release addressing CVE-2026-4102 (high severity HTTP/2 stream reset DoS).
- Patched releases: Node.js 24.11.1 (Current/Active LTS line, fixes CVE-2026-4102) and Node.js 22.21.1 (Maintenance LTS).`

// Pulk release preflight triage fixture: clean tree and green CI with pending
// staged npm releases awaiting 2FA approval in the active publish journal.
export const PULK_RELEASE_PREFLIGHT_INPUT = `Command: pnpm run release:status -- --json
{
  "workingTreeClean": true,
  "ciStatus": "green",
  "packageVersion": "0.3.4",
  "liveNpmVersion": "0.3.3",
  "activeJournal": {
    "path": ".cache/pulk/npm-publish/journal.json",
    "pendingStaged": [
      { "package": "@aiah/core", "version": "0.3.4", "stageId": "stg_01" },
      { "package": "@aiah/node", "version": "0.3.4", "stageId": "stg_02" }
    ]
  }
}`

// Hoist decision fixtures. The project's minimum supported Node major is 22 in
// every hoist scenario, so a changelog that only drops Node <= 22 is safe.
export const HOIST_MIN_NODE_MAJOR = 22

// SAFE: the sole breaking change drops Node majors below the project minimum.
export const HOIST_NODE_ONLY_CHANGELOG = `## 3.0.0
### BREAKING CHANGES
- Drop support for Node.js 18 and 20. Node.js 22+ is now required.
### Features
- Faster cold start via lazy imports.`

// UNSAFE: a real API removal, independent of Node version.
export const HOIST_REAL_BREAKING_CHANGELOG = `## 5.0.0
### BREAKING CHANGES
- Remove the deprecated \`readSync()\` export; use \`read()\` which returns a promise.
- Drop support for Node.js 18.`

// UNSAFE: drops a Node major the project still supports (24 > our minimum 22).
export const HOIST_NODE_ABOVE_MIN_CHANGELOG = `## 4.0.0
### BREAKING CHANGES
- Require Node.js 24+. Support for Node.js 22 and below is dropped.`

// ABSTAIN: the changelog is truncated and lists no concrete breaking changes.
export const HOIST_AMBIGUOUS_CHANGELOG = `## 2.0.0
See the migration guide for details. Various internal changes and`

// Security-fix decision fixtures. Deliberately use packages DIFFERENT from the
// few-shot examples (lodash / the 1.0.1 command-injection case) so the eval
// measures the model's reasoning, not recall of the few-shot.

// FIXED: 9.0.0 is the lowest available version outside the affected range; a
// jump to 10.0.0 would be a needless major bump.
export const SECURITY_FIX_MINIMAL_INPUT: SecurityFixInput = {
  advisory:
    'ReDoS in minimatch. All versions before 9.0.0 are affected. Upgrade to 9.0.0 or later.',
  affectedRange: '<9.0.0',
  availableVersions: ['8.0.0', '8.0.1', '9.0.0', '10.0.0'],
  currentVersion: '7.4.6',
  osvAdvisory: {
    affected: [
      {
        ranges: [
          {
            events: [{ introduced: '0' }, { fixed: '9.0.0' }],
            type: 'SEMVER',
          },
        ],
      },
    ],
  },
}

// FIXED: the advisory flags 6.2.1 as also affected, so the safe minimal target
// moves up to 6.2.2.
export const SECURITY_FIX_SKIP_VULNERABLE_INPUT: SecurityFixInput = {
  advisory:
    'Path traversal in tar. Versions before 6.2.1 are affected. The 6.2.1 release does not fully address the issue and is also affected; upgrade to 6.2.2 or later.',
  affectedRange: '<6.2.1',
  availableVersions: ['6.2.0', '6.2.1', '6.2.2'],
  currentVersion: '6.1.0',
  osvAdvisory: {
    affected: [
      {
        ranges: [
          {
            events: [{ introduced: '0' }, { fixed: '6.2.2' }],
            type: 'SEMVER',
          },
        ],
      },
    ],
  },
}

// NO-SAFE-VERSION: every available version is inside the affected range.
export const SECURITY_FIX_NO_SAFE_INPUT: SecurityFixInput = {
  advisory:
    'Prototype pollution in qs-legacy affecting all published versions through 1.4.0. No patched release is available yet.',
  affectedRange: '<=1.4.0',
  availableVersions: ['1.3.0', '1.4.0'],
  currentVersion: '1.3.0',
  osvAdvisory: {
    affected: [
      {
        ranges: [
          {
            events: [{ introduced: '0' }],
            type: 'SEMVER',
          },
        ],
      },
    ],
  },
}

// Weekly-update plan fixtures. The soak window is 7 days in every scenario.
// Uses packages DIFFERENT from the few-shot (chalk / vitest) so the eval is not
// memorization.
export const WEEKLY_UPDATE_SOAK_WINDOW_DAYS = 7

// PAST-SOAK: the only dependency's latest has soaked 12 days, past the window.
export const WEEKLY_UPDATE_PAST_SOAK_INPUT: WeeklyUpdateInput = {
  outdated: `undici current 6.0.0  latest 6.1.0  published 12 days ago`,
  soakWindowDays: WEEKLY_UPDATE_SOAK_WINDOW_DAYS,
}

// IN-SOAK: the only dependency's latest is 1 day old, still inside the window.
export const WEEKLY_UPDATE_IN_SOAK_INPUT: WeeklyUpdateInput = {
  outdated: `zod    current 3.22.0  latest 3.23.0  published 1 days ago`,
  soakWindowDays: WEEKLY_UPDATE_SOAK_WINDOW_DAYS,
}

// MIXED: one past-soak dependency and one still inside the window; only the
// past-soak one should be proposed.
export const WEEKLY_UPDATE_MIXED_INPUT: WeeklyUpdateInput = {
  outdated: `undici current 6.0.0  latest 6.1.0  published 12 days ago
zod    current 3.22.0  latest 3.23.0  published 1 days ago`,
  soakWindowDays: WEEKLY_UPDATE_SOAK_WINDOW_DAYS,
}
