import { execFile, spawnSync } from 'node:child_process'
import {
  existsSync,
  globSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
} from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs, promisify } from 'node:util'

import { scriptAliasProblems } from '../.vowen/scripts/repository/aliases.mts'
import { isMainModule, runMain } from './_shared/cli.mts'
import type { ScriptCategory, ScriptMeta } from './_shared/cli.mts'
import { REPO_ROOT } from './paths/root.mts'

const execFileAsync = promisify(execFile)

export const CATALOG_SCHEMA_VERSION = 2
export const AGENTS_CATALOG_START = '<!-- scripts-catalog:start -->'
export const AGENTS_CATALOG_END = '<!-- scripts-catalog:end -->'
export const SCRIPT_RECIPES_PATH = '.config/script-recipes.json'

export interface ScriptRecipeStep {
  readonly scriptId: string
  readonly command: string
  readonly note: string
}

export interface ScriptRecipe {
  readonly id: string
  readonly title: string
  readonly description: string
  readonly intents: readonly string[]
  readonly steps: readonly ScriptRecipeStep[]
}

export interface RecipeStepExecution {
  readonly index: number
  readonly scriptId: string
  readonly command: string
  readonly note: string
  readonly ok: boolean
  readonly exitCode: number
  readonly durationMs: number
  readonly dryRun: boolean
  readonly placeholders?: readonly string[] | undefined
  readonly stdout?: string | undefined
  readonly stderr?: string | undefined
  readonly error?: string | undefined
}

export interface RecipeRunReport {
  readonly ok: boolean
  readonly recipeId: string
  readonly title: string
  readonly dryRun: boolean
  readonly durationMs: number
  readonly steps: readonly RecipeStepExecution[]
  readonly errors: readonly string[]
}

export interface RunScriptRecipeOptions {
  readonly root?: string | undefined
  readonly dryRun?: boolean | undefined
  readonly json?: boolean | undefined
  readonly execStep?:
    | ((
        args: readonly string[],
        cwd: string,
        captureOutput: boolean,
      ) => {
        exitCode: number
        stdout?: string
        stderr?: string
        error?: string
      })
    | undefined
}

export interface ScriptRecipeMatch {
  readonly recipe: ScriptRecipe
  readonly score: number
  readonly matchedIntent?: string | undefined
  readonly matchedTerms: readonly string[]
}

export interface CatalogEntry {
  readonly id: string
  readonly command: string
  readonly rawCommand: string
  readonly scriptFile?: string | undefined
  readonly source: 'package.json' | 'standalone'
  readonly category: ScriptCategory
  readonly action: string
  readonly description: string
  readonly usage?: string | undefined
  readonly examples?: readonly string[] | undefined
  readonly npmScript?: string | undefined
  readonly tags: readonly string[]
  readonly hasScriptMeta: boolean
  readonly supportsJson: boolean
  readonly mutates: boolean
}

export interface CatalogFindMatch {
  readonly entry: CatalogEntry
  readonly score: number
  readonly matchedTerms: readonly string[]
}

export interface CatalogReport {
  readonly schemaVersion: number
  readonly version: string
  readonly count: number
  readonly packageScriptCount: number
  readonly standaloneScriptCount: number
  readonly entries: readonly CatalogEntry[]
}

export interface ScriptSmokeCheckItem {
  readonly scriptFile: string
  readonly ok: boolean
  readonly durationMs: number
  readonly name?: string | undefined
  readonly error?: string | undefined
}

export interface ScriptSmokeCheckReport {
  readonly ok: boolean
  readonly checked: number
  readonly failed: number
  readonly durationMs: number
  readonly results: readonly ScriptSmokeCheckItem[]
}

interface StaticScriptMeta {
  describe?: string | undefined
  help?: string | undefined
  category?: ScriptCategory | undefined
  tags?: string[] | undefined
  examples?: string[] | undefined
  npmScript?: string | undefined
  json?: 'native' | 'result' | undefined
  mutates?: boolean | undefined
}

interface BuiltinScriptInfo {
  readonly category: ScriptCategory
  readonly action: string
  readonly description: string
  readonly tags: readonly string[]
  readonly supportsJson?: boolean | undefined
  readonly mutates?: boolean | undefined
}

const VALID_CATEGORIES = new Set<ScriptCategory>([
  'bench',
  'bot',
  'build',
  'catalog',
  'check',
  'metal',
  'perf',
  'pullfrog',
  'release',
  'setup',
  'ship',
  'test',
  'util',
  'vowen',
])

const CATEGORY_ORDER: readonly ScriptCategory[] = [
  'check',
  'test',
  'build',
  'bench',
  'perf',
  'release',
  'vowen',
  'setup',
  'catalog',
  'bot',
  'metal',
  'pullfrog',
  'ship',
  'util',
]

const CATEGORY_LABELS: Record<ScriptCategory, string> = {
  check: 'Check & Codify',
  test: 'Test & Fuzz',
  build: 'Build',
  bench: 'Benchmark',
  perf: 'Performance',
  release: 'Release & Publish',
  vowen: 'Vowen',
  setup: 'Setup & Hooks',
  catalog: 'Script Catalog',
  bot: 'Bot Automation',
  metal: 'Bare-Metal Guest',
  pullfrog: 'Pullfrog Review',
  ship: 'Ship Automation',
  util: 'Utilities',
}

const BUILTIN_PACKAGE_SCRIPTS: Record<string, BuiltinScriptInfo> = {
  bench: {
    category: 'bench',
    action: 'Run benchmark scenarios',
    description:
      'Run Aiah benchmark scenarios against one selected backend or simulator.',
    tags: ['bench', 'benchmark', 'eval', 'scenarios', 'backend'],
    supportsJson: true,
  },
  'bot:e2e': {
    category: 'bot',
    action: 'Run /aiah bot draft-PR E2E',
    description:
      'Open an ephemeral draft PR, trigger /aiah, watch the workflow run, verify reply + proof badge, and clean up.',
    tags: ['bot', 'e2e', 'github', 'pr', 'proof'],
    supportsJson: true,
  },
  build: {
    category: 'build',
    action: 'Build bundles & types',
    description:
      'Bundle browser/Node/CLI outputs with rolldown and emit .d.mts declarations.',
    tags: ['build', 'rolldown', 'tsc', 'dist', 'bundle', 'declarations'],
    supportsJson: true,
  },
  'build:sea': {
    category: 'build',
    action: 'Build standalone SEA binary',
    description:
      'Build a standalone Node.js SEA executable (aiah-<os>-<arch>) for GitHub Releases and Homebrew.',
    tags: ['build', 'sea', 'binary', 'homebrew', 'release', 'executable'],
    supportsJson: true,
  },
  check: {
    category: 'check',
    action: 'Run full check suite',
    description:
      'Run format:check, lint, typecheck, typecheck:scripts, check:codify, test, and build in sequence.',
    tags: ['check', 'ci', 'verify', 'all', 'quality'],
    supportsJson: true,
  },
  'check:codify': {
    category: 'check',
    action: 'Enforce codify checks',
    description:
      'Enforce all 17 Aiah codify guardrails (weight & runtime pins, release, formatter, lockfile, API, Actions SHA, badges, catalog, script-meta, bot config, thin workflows/actions, hooks, ISA parity, shell script hygiene, patch contracts, compiled schemas, and snippets lock).',
    tags: [
      'codify',
      'code-is-law',
      'code-as-law',
      'law',
      'guardrails',
      'weight',
      'pins',
      'pin',
      'release',
      'lockfile',
      'sha',
      'api',
      'coverage',
      'badge',
      'catalog',
      'schemas',
      'snippets',
      'zero-drift',
    ],
    supportsJson: true,
  },
  'check:npm-smoke': {
    category: 'check',
    action: 'Run isolated npm smoke',
    description:
      'Install published @aiah/{core,node,browser} from live npm registry into an isolated temp consumer and verify ESM imports, aiah --help, and zero-@types/node browser types (exit 69 if quarantined).',
    tags: ['check', 'npm', 'smoke', 'registry', 'browser', 'types', 'cli'],
    supportsJson: true,
  },
  'check:package': {
    category: 'check',
    action: 'Validate packed tarballs',
    description:
      'Pack @aiah/core, @aiah/node, and @aiah/browser tarballs and verify exports, runtime, and types.',
    tags: ['package', 'tarball', 'pack', 'exports', 'publish', 'verify'],
    supportsJson: true,
  },
  'check:patches': {
    category: 'check',
    action: 'Audit patched dependencies',
    description:
      'Verify pnpm-workspace.yaml patchedDependencies, patches/aiah/*.patch files, and live module compatibility contracts.',
    tags: ['patches', 'dependencies', 'brace-expansion', 'minimatch', 'check'],
    supportsJson: true,
  },
  'check:publish': {
    category: 'release',
    action: 'Preflight npm publish',
    description:
      'Run Vowen local npm publish preflight against .config/publish.json and package.json.',
    tags: ['publish', 'npm', 'preflight', 'check'],
    supportsJson: true,
  },
  'check:release': {
    category: 'release',
    action: 'Preflight GitHub release',
    description:
      'Validate .config/release.json tag, assets, and version lockstep with package.json.',
    tags: ['release', 'github', 'tag', 'preflight', 'sync'],
    supportsJson: true,
  },
  'check:webgpu': {
    category: 'check',
    action: 'Run WebGPU WGSL smoke',
    description:
      'Compile all WebGPU WGSL shader variants in headless Chrome Metal-3 with float64 parity and GB/s benchmark (exit 69 if unavailable).',
    tags: ['check', 'webgpu', 'wgsl', 'chrome', 'metal', 'shaders', 'parity'],
    supportsJson: true,
  },
  'ci:watch': {
    category: 'check',
    action: 'Watch GitHub Actions CI',
    description:
      'Watch GitHub Actions workflow runs for the current branch and commit until completion.',
    tags: ['ci', 'watch', 'github', 'actions', 'runs', 'status'],
    supportsJson: true,
  },
  'codify:new': {
    category: 'check',
    action: 'Scaffold new codify rule',
    description:
      'Scaffold a new check:codify guardrail rule and matching unit test stub.',
    tags: ['codify', 'scaffold', 'new', 'generator', 'guardrails'],
    supportsJson: true,
  },
  coverage: {
    category: 'test',
    action: 'Run coverage gate',
    description:
      'Collect cumulative V8 coverage and enforce configured thresholds.',
    tags: ['coverage', 'v8', 'istanbul', 'threshold'],
    supportsJson: true,
  },
  'coverage:badge': {
    category: 'test',
    action: 'Update coverage badge',
    description: 'Generate or update the repository coverage SVG badge.',
    tags: ['coverage', 'badge', 'svg'],
    supportsJson: true,
    mutates: true,
  },
  'coverage:packages': {
    category: 'test',
    action: 'Check per-package coverage',
    description:
      'Verify >= 99% V8 coverage (lines, statements, branches, functions) for @aiah/core, @aiah/node, and @aiah/browser.',
    tags: ['coverage', 'packages', 'v8', 'threshold', '99'],
    supportsJson: true,
  },
  'docs:api': {
    category: 'check',
    action: 'Sync public API docs',
    description:
      'Generate, sync, or verify the complete public API export index in docs/api.md and burn down .config/api-undocumented-allowlist.json.',
    tags: ['docs', 'api', 'exports', 'sync', 'codify'],
    supportsJson: true,
    mutates: true,
  },
  doctor: {
    category: 'setup',
    action: 'Verify local dev environment',
    description:
      'Read-only preflight verifying local node, pnpm vs engines, gh auth, npm auth, git core.hooksPath, and sibling ../vowen checkout.',
    tags: ['doctor', 'preflight', 'env', 'node', 'pnpm', 'gh', 'npm', 'hooks'],
    supportsJson: true,
  },
  fix: {
    category: 'check',
    action: 'Auto-format & lint fix',
    description:
      'Format scoped files, apply oxlint fixes, and verify format:check and lint.',
    tags: ['fix', 'format', 'lint', 'autofix'],
    supportsJson: true,
    mutates: true,
  },
  format: {
    category: 'check',
    action: 'Format source & docs',
    description:
      'Format scoped JS/TS/JSON/MD/YAML files with oxfmt (never touches C/C++/asm/.inc/patches).',
    tags: ['format', 'oxfmt', 'prettier', 'style'],
    supportsJson: true,
    mutates: true,
  },
  'format:check': {
    category: 'check',
    action: 'Check formatting',
    description:
      'Verify formatting of scoped JS/TS/JSON/MD/YAML files without writing.',
    tags: ['format', 'oxfmt', 'check', 'style'],
    supportsJson: true,
  },
  fuzz: {
    category: 'test',
    action: 'Run Vowen fuzz lane',
    description: 'Run the configured coverage-guided fuzz suite via Vowen.',
    tags: ['fuzz', 'vitiate', 'property'],
    supportsJson: true,
  },
  lint: {
    category: 'check',
    action: 'Lint code (zero warnings)',
    description: 'Run oxlint --deny-warnings across scoped JS/TS files.',
    tags: ['lint', 'oxlint', 'warnings', 'static-analysis'],
    supportsJson: true,
  },
  'lint:fix': {
    category: 'check',
    action: 'Apply lint fixes',
    description: 'Apply supported oxlint auto-fixes across scoped JS/TS files.',
    tags: ['lint', 'oxlint', 'fix'],
    supportsJson: true,
    mutates: true,
  },
  'metal:ab': {
    category: 'metal',
    action: 'Compare same-ISA metal A/B',
    description:
      'Dispatch/compare same-ISA bare-metal review runs enforcing the >3% regression ceiling.',
    tags: ['metal', 'ab', 'benchmark', 'regression', 'isa'],
    supportsJson: true,
    mutates: true,
  },
  'metal:audit': {
    category: 'metal',
    action: 'Audit bare-metal ELFs',
    description:
      'Cross-compile qwen35/gemma4/moe ELFs, check .bss < 56 MiB, 0 cross-family symbols, 0 YMM/ZMM spills, and IEEE-754 parity.',
    tags: ['metal', 'audit', 'elf', 'bss', 'objdump', 'spills', 'parity'],
    supportsJson: true,
  },
  'metal:prune': {
    category: 'metal',
    action: 'Prune stale GHCR & metal caches',
    description:
      'Prune untagged unpinned GHCR aiah-llama versions and stale aiah-metal-tok* Actions caches while preserving pinned digests and active caches.',
    tags: ['metal', 'prune', 'ghcr', 'caches', 'cleanup', 'tokenizer'],
    supportsJson: true,
    mutates: true,
  },
  'metal:publish': {
    category: 'metal',
    action: 'Publish metal guest & pin',
    description:
      'Dispatch publish-metal workflow, update 6-field guest.pin, and verify pin coupling.',
    tags: ['metal', 'publish', 'ghcr', 'pin', 'oci'],
    supportsJson: true,
    mutates: true,
  },
  'metal:update-model': {
    category: 'metal',
    action: 'Update GGUF model pin',
    description:
      'Generate or update a pinned GGUF range manifest (model.pin / mtp.pin) from an immutable Hugging Face revision.',
    tags: ['metal', 'model', 'pin', 'gguf', 'update', 'smolmaxxing'],
    supportsJson: true,
    mutates: true,
  },
  'npm:approve': {
    category: 'release',
    action: 'Approve staged npm releases',
    description:
      'Approve pending staged npm releases from .cache/vowen/npm-publish/journal.json with interactive 2FA stdio.',
    tags: ['npm', 'approve', 'stage', 'publish', '2fa', 'journal'],
    supportsJson: true,
  },
  'npm:reject': {
    category: 'release',
    action: 'Reject staged npm releases',
    description:
      'Reject pending staged npm releases from .cache/vowen/npm-publish/journal.json with interactive stdio, clean 401 guidance, and journal archiving/clearing.',
    tags: ['npm', 'reject', 'stage', 'publish', 'abort', 'journal'],
    supportsJson: true,
    mutates: true,
  },
  'npm:staged': {
    category: 'release',
    action: 'List staged npm releases',
    description:
      'Merge local publish journal pending stages with live pnpm stage list (with graceful 401 handling).',
    tags: ['npm', 'stage', 'staged', 'publish', 'approve', 'journal'],
    supportsJson: true,
  },
  'perf:footprint': {
    category: 'perf',
    action: 'Measure bundle footprint',
    description:
      'Measure generated JS bytes and entry import closures without writing dist.',
    tags: ['perf', 'footprint', 'size', 'bundle', 'bytes'],
    supportsJson: true,
  },
  prepublishOnly: {
    category: 'release',
    action: 'Prepublish gate',
    description:
      'Lifecycle hook running full check and packed-package verification before publish.',
    tags: ['prepublish', 'lifecycle', 'release', 'gate'],
  },
  'publish:brew': {
    category: 'release',
    action: 'Publish Homebrew formula',
    description:
      'Render and publish an immutable Homebrew formula from a published GitHub Release, or dispatch publish-brew.yml locally.',
    tags: ['publish', 'brew', 'homebrew', 'formula', 'tap', 'release'],
    supportsJson: true,
    mutates: true,
  },
  'publish:npm': {
    category: 'release',
    action: 'Orchestrate npm publish',
    description:
      'Run OIDC staged npm publish orchestrator with auto-resume journal support.',
    tags: ['publish', 'npm', 'release', 'oidc', 'journal'],
    supportsJson: true,
    mutates: true,
  },
  'publish:npm:major': {
    category: 'release',
    action: 'Publish major npm release',
    description:
      'Run OIDC staged npm publish orchestrator targeting the next major version.',
    tags: ['publish', 'npm', 'release', 'major', 'oidc', 'journal'],
    supportsJson: true,
    mutates: true,
  },
  'publish:npm:minor': {
    category: 'release',
    action: 'Publish minor npm release',
    description:
      'Run OIDC staged npm publish orchestrator targeting the next minor version.',
    tags: ['publish', 'npm', 'release', 'minor', 'oidc', 'journal'],
    supportsJson: true,
    mutates: true,
  },
  'release:cut': {
    category: 'release',
    action: 'Cut a new release',
    description:
      'Execute the cut-release recipe (release:status, check, check:package, check:release, check:publish, publish:npm).',
    tags: ['release', 'cut', 'recipe', 'publish', 'npm'],
    supportsJson: true,
    mutates: true,
  },
  'release:finish': {
    category: 'release',
    action: 'Finish staged release (2FA)',
    description:
      'Complete a staged release after 2FA: npm:staged, npm:approve, publish:npm resume, release:github, publish:brew, and check:npm-smoke.',
    tags: ['release', 'finish', '2fa', 'approve', 'npm', 'github', 'brew'],
    supportsJson: true,
    mutates: true,
  },
  'release:github': {
    category: 'release',
    action: 'Dispatch/verify GitHub release',
    description:
      'Dispatch release-github.yml locally (defaulting to v<package.json.version>) or run CI provenance preflight/write-check.',
    tags: ['release', 'github', 'provenance', 'tag', 'dispatch'],
    supportsJson: true,
    mutates: true,
  },
  'release:status': {
    category: 'release',
    action: 'Check release/bump status',
    description:
      'Compare live npm vs package.json vs git log and active publish journal to emit a release verdict.',
    tags: ['release', 'status', 'npm', 'version', 'bump', 'journal'],
    supportsJson: true,
  },
  'schemas:verify': {
    category: 'check',
    action: 'Verify compiled schemas',
    description:
      'Verify 1:1 `schemas/*.json` <-> `src/schemas/generated/*.compiled.{mjs,d.mts}` parity, run ata verify, and assert zero dynamic codegen.',
    tags: ['schemas', 'ata', 'verify', 'validators', 'codegen', 'aot'],
    supportsJson: true,
  },
  scripts: {
    category: 'catalog',
    action: 'Discover & search scripts',
    description:
      'List all repository scripts, search by intent (--find), run recipes (--run), emit JSON (--json), or sync AGENTS.md (--sync-docs).',
    tags: ['scripts', 'catalog', 'discover', 'find', 'run', 'recipes', 'docs'],
    supportsJson: true,
  },
  'sea:smoke': {
    category: 'build',
    action: 'Smoke-test SEA binary',
    description:
      'Assert Perry standalone binary size < 35 MiB, exit 0 on --help/backends, and exit 2 on invalid command.',
    tags: ['sea', 'smoke', 'perry', 'binary', 'homebrew', 'check'],
    supportsJson: true,
  },
  'setup:actions': {
    category: 'setup',
    action: 'Set up GitHub App bots',
    description:
      'Interactive walkthrough to create least-privilege PR and release GitHub Apps.',
    tags: ['setup', 'actions', 'github', 'apps', 'bots'],
    supportsJson: true,
  },
  'setup:brew': {
    category: 'setup',
    action: 'Verify/setup Homebrew tap',
    description:
      'Verify or bootstrap Homebrew tap publishing prerequisites (tap repo, publish-brew environment, and GitHub App credentials).',
    tags: ['setup', 'brew', 'homebrew', 'tap', 'release'],
    supportsJson: true,
    mutates: true,
  },
  'setup:e2e': {
    category: 'setup',
    action: 'Set up E2E fixtures',
    description:
      'Prepare llama.cpp submodule and Python uv environment for E2E/conformance tests.',
    tags: ['setup', 'e2e', 'conformance', 'llama', 'python'],
  },
  'setup:hooks': {
    category: 'setup',
    action: 'Enable repo Git hooks',
    description:
      'Configure git core.hooksPath to .git-hooks (pre-commit and pre-push codify guards).',
    tags: ['hooks', 'git', 'pre-commit', 'pre-push', 'setup', 'codify', 'law'],
    supportsJson: true,
    mutates: true,
  },
  'smolmaxxing:check': {
    category: 'metal',
    action: 'Verify smolmaxxing patch',
    description:
      'Verify combined patches/smolmaxxing/aiah.patch and includes against pinned upstream inputs via runtime.sh check.',
    tags: ['smolmaxxing', 'check', 'runtime', 'patch', 'pin'],
    supportsJson: true,
  },
  'smolmaxxing:prebake': {
    category: 'metal',
    action: 'Dispatch smolmaxxing prebake',
    description:
      'Dispatch the smolmaxxing-prebake.yml workflow to rebuild and verify the prebaked aiah-llama runtime image.',
    tags: ['smolmaxxing', 'prebake', 'workflow', 'dispatch', 'llama'],
    supportsJson: true,
    mutates: true,
  },
  test: {
    category: 'test',
    action: 'Run Vitest test suite',
    description: 'Run the full Vitest unit and integration test suite.',
    tags: ['test', 'vitest', 'unit', 'integration'],
    supportsJson: true,
  },
  'test:conformance': {
    category: 'test',
    action: 'Run llama.cpp conformance',
    description: 'Run the upstream llama.cpp server conformance test suite.',
    tags: ['test', 'conformance', 'llama', 'server', 'shim'],
  },
  'test:fuzz': {
    category: 'test',
    action: 'Run coverage-guided fuzz',
    description:
      'Run Vitiate coverage-guided fuzz targets in an isolated Vitest process.',
    tags: ['fuzz', 'vitiate', 'vitest', 'security'],
    supportsJson: true,
  },
  typecheck: {
    category: 'check',
    action: 'Type-check TypeScript',
    description: 'Run tsc --noEmit against tsconfig.json.',
    tags: ['typecheck', 'tsc', 'typescript', 'types'],
    supportsJson: true,
  },
  'typecheck:scripts': {
    category: 'check',
    action: 'Type-check scripts',
    description: 'Run tsc --noEmit against tsconfig.scripts.json.',
    tags: ['typecheck', 'scripts', 'tsc', 'typescript', 'types'],
    supportsJson: true,
  },
  update: {
    category: 'vowen',
    action: 'Run gated update stages',
    description:
      'Run gated dependency and Vowen update stages (supports --dry-run and --json).',
    tags: ['update', 'vowen', 'dependencies', 'upgrade'],
    supportsJson: true,
    mutates: true,
  },
  'update:pins': {
    category: 'vowen',
    action: 'Check/update submodule pins',
    description:
      'Check, update, or initialize pinned upstream reference submodules.',
    tags: ['update', 'submodule', 'pins', 'upstream'],
    supportsJson: true,
    mutates: true,
  },
  'vowen:diff': {
    category: 'vowen',
    action: 'Check Vowen script drift',
    description:
      'Diff local .vowen/scripts against the adjacent Vowen checkout to detect drift.',
    tags: ['vowen', 'diff', 'drift', 'sync', 'check'],
    supportsJson: true,
  },
  'vowen:plan': {
    category: 'vowen',
    action: 'Preview Vowen sync plan',
    description:
      'Preview pending Vowen repository command updates without modifying files.',
    tags: ['vowen', 'plan', 'sync', 'preview'],
    supportsJson: true,
  },
  'vowen:sync': {
    category: 'vowen',
    action: 'Apply Vowen command sync',
    description:
      'Apply reviewed Vowen repository/commands updates into the repository.',
    tags: ['vowen', 'sync', 'inline', 'apply'],
    supportsJson: true,
    mutates: true,
  },
}

const CURATED_STANDALONE_SCRIPTS: Record<
  string,
  { action: string; category: ScriptCategory; tags: readonly string[] }
> = {
  'scripts/bot/gate.mts': {
    action: 'Evaluate /aiah bot gate',
    category: 'bot',
    tags: ['bot', 'gate', 'permissions', 'rate-limit', 'github'],
  },
  'scripts/bot/planner.mts': {
    action: 'Plan /aiah auto checks',
    category: 'bot',
    tags: ['bot', 'planner', 'auto', 'checks'],
  },
  'scripts/bot/reply.mts': {
    action: 'Generate /aiah bot reply',
    category: 'bot',
    tags: ['bot', 'reply', 'inference', 'github'],
  },
  'scripts/bot/run-check.mts': {
    action: 'Run isolated /aiah check',
    category: 'bot',
    tags: ['bot', 'check', 'isolated', 'sandbox'],
  },
  'scripts/submodule.mts': {
    action: 'Clone sparse llama.cpp',
    category: 'setup',
    tags: ['submodule', 'llama', 'sparse', 'git'],
  },
}

function unescapeStringLiteral(raw: string): string {
  return raw
    .replaceAll('\\n', '\n')
    .replaceAll('\\t', '\t')
    .replaceAll("\\'", "'")
    .replaceAll('\\"', '"')
    .replaceAll('\\\\', '\\')
}

function extractStringField(block: string, key: string): string | undefined {
  const literalPattern = new RegExp(
    `\\b${key}\\s*:\\s*(?:'((?:[^'\\\\]|\\\\.)*)'|"((?:[^"\\\\]|\\\\.)*)"|\`((?:[^\`\\\\]|\\\\.)*)\`)`,
  )
  const literalMatch = literalPattern.exec(block)
  if (literalMatch) {
    const value = literalMatch[1] ?? literalMatch[2] ?? literalMatch[3]
    return value === undefined ? undefined : unescapeStringLiteral(value).trim()
  }
  const joinPattern = new RegExp(
    `\\b${key}\\s*:\\s*\\[([\\s\\S]*?)\\]\\s*\\.join\\(\\s*(?:'((?:[^'\\\\]|\\\\.)*)'|"((?:[^"\\\\]|\\\\.)*)")\\s*\\)`,
  )
  const joinMatch = joinPattern.exec(block)
  if (!joinMatch?.[1]) {
    return undefined
  }
  const separator = unescapeStringLiteral(joinMatch[2] ?? joinMatch[3] ?? '')
  const parts: string[] = []
  for (const itemMatch of joinMatch[1].matchAll(
    /'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"/g,
  )) {
    const raw = itemMatch[1] ?? itemMatch[2]
    if (raw !== undefined) {
      parts.push(unescapeStringLiteral(raw))
    }
  }
  return parts.length > 0 ? parts.join(separator).trim() : undefined
}

function extractStringArrayField(
  block: string,
  key: string,
): string[] | undefined {
  const pattern = new RegExp(`\\b${key}\\s*:\\s*\\[([\\s\\S]*?)\\]`)
  const match = pattern.exec(block)
  if (!match?.[1]) {
    return undefined
  }
  const items: string[] = []
  for (const itemMatch of match[1].matchAll(
    /'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"/g,
  )) {
    const raw = itemMatch[1] ?? itemMatch[2]
    if (raw) {
      items.push(unescapeStringLiteral(raw))
    }
  }
  return items.length > 0 ? items : undefined
}

function skipQuotedLiteral(
  source: string,
  start: number,
  quote: string,
): number {
  let i = start + 1
  while (i < source.length) {
    const ch = source[i]
    if (ch === '\\') {
      i += 2
      continue
    }
    if (ch === quote) {
      return i
    }
    i += 1
  }
  return source.length - 1
}

function skipCommentIfPresent(
  source: string,
  start: number,
): number | undefined {
  const next = source[start + 1]
  if (source[start] === '/' && next === '/') {
    const nl = source.indexOf('\n', start + 2)
    return nl < 0 ? source.length - 1 : nl
  }
  if (source[start] === '/' && next === '*') {
    const end = source.indexOf('*/', start + 2)
    return end < 0 ? source.length - 1 : end + 1
  }
  return undefined
}

function locateMetaObjectBlock(source: string): string | undefined {
  const constMatch =
    /(?:export\s+)?const\s+SCRIPT_META(?:\s*:\s*[^=]+)?\s*=\s*\{/.exec(source)
  const inlineMatch = constMatch
    ? undefined
    : /runMain(?:Async)?\s*\([^,]+,\s*\{/.exec(source)
  const match = constMatch ?? inlineMatch
  if (!match) {
    return undefined
  }
  const openBrace = source.indexOf('{', match.index)
  if (openBrace < 0) {
    return undefined
  }
  let depth = 0
  for (let i = openBrace; i < source.length; i += 1) {
    const ch = source[i]!
    if (ch === "'" || ch === '"' || ch === '`') {
      i = skipQuotedLiteral(source, i, ch)
      continue
    }
    const commentEnd = skipCommentIfPresent(source, i)
    if (commentEnd !== undefined) {
      i = commentEnd
      continue
    }
    if (ch === '{') {
      depth += 1
    } else if (ch === '}') {
      depth -= 1
      if (depth === 0) {
        return source.slice(openBrace, i + 1)
      }
    }
  }
  return undefined
}

function extractBooleanField(block: string, key: string): boolean | undefined {
  const match = new RegExp(`\\b${key}\\s*:\\s*(true|false)\\b`).exec(block)
  if (!match) {
    return undefined
  }
  return match[1] === 'true'
}

function parseStaticCategory(
  raw: string | undefined,
): ScriptCategory | undefined {
  return raw && VALID_CATEGORIES.has(raw as ScriptCategory)
    ? (raw as ScriptCategory)
    : undefined
}

function parseStaticJsonMode(
  raw: string | undefined,
): 'native' | 'result' | undefined {
  return raw === 'native' || raw === 'result' ? raw : undefined
}

export function extractStaticScriptMeta(
  source: string,
): StaticScriptMeta | undefined {
  const block = locateMetaObjectBlock(source)
  if (!block) {
    return undefined
  }
  const meta: StaticScriptMeta = {
    describe: extractStringField(block, 'describe'),
    help: extractStringField(block, 'help'),
    category: parseStaticCategory(extractStringField(block, 'category')),
    tags: extractStringArrayField(block, 'tags'),
    npmScript: extractStringField(block, 'npmScript'),
    json: parseStaticJsonMode(extractStringField(block, 'json')),
  }
  const examples = extractStringArrayField(block, 'examples')
  if (examples) {
    meta.examples = examples
  }
  const mutates = extractBooleanField(block, 'mutates')
  if (mutates !== undefined) {
    meta.mutates = mutates
  }
  return Object.values(meta).some(v => v !== undefined) ? meta : undefined
}

export function extractNodeScriptTarget(command: string): string | undefined {
  const match = /^\s*node\s+(?:--[^\s]+\s+)*([^\s'"]+\.[cm]?[jt]s)\b/.exec(
    command,
  )
  return match?.[1]
}

const NAME_CATEGORY_PREFIXES: ReadonlyArray<readonly [string, ScriptCategory]> =
  [
    ['check', 'check'],
    ['fix', 'check'],
    ['format', 'check'],
    ['lint', 'check'],
    ['typecheck', 'check'],
    ['test', 'test'],
    ['fuzz', 'test'],
    ['coverage', 'test'],
    ['vowen', 'vowen'],
    ['update', 'vowen'],
    ['publish', 'release'],
    ['release', 'release'],
    ['npm:', 'release'],
    ['setup', 'setup'],
  ]

const PATH_CATEGORY_PREFIXES: ReadonlyArray<readonly [string, ScriptCategory]> =
  [
    ['scripts/bot/', 'bot'],
    ['scripts/boot/metal/', 'metal'],
    ['scripts/pullfrog/', 'pullfrog'],
    ['scripts/ship/', 'ship'],
    ['scripts/perf/', 'perf'],
  ]

function inferCategory(name: string, scriptFile?: string): ScriptCategory {
  for (const [prefix, category] of NAME_CATEGORY_PREFIXES) {
    if (name === prefix || name.startsWith(prefix)) {
      return category
    }
  }
  if (scriptFile) {
    for (const [prefix, category] of PATH_CATEGORY_PREFIXES) {
      if (scriptFile.startsWith(prefix)) {
        return category
      }
    }
  }
  return 'util'
}

function capitalizeSentence(text: string): string {
  if (!text) {
    return text
  }
  const trimmed = text.trim()
  const first = trimmed[0]!.toUpperCase() + trimmed.slice(1)
  return first.endsWith('.') ? first : `${first}.`
}

function defaultActionFromId(id: string): string {
  return id
    .replace(/^scripts\//, '')
    .replace(/\.mts$/, '')
    .replaceAll(/[/:_-]+/g, ' ')
    .replace(/^\w/, ch => ch.toUpperCase())
}

function readStaticMetaIfPresent(
  root: string,
  scriptFile?: string,
): StaticScriptMeta | undefined {
  if (!scriptFile) {
    return undefined
  }
  const absoluteTarget = path.resolve(root, scriptFile)
  return existsSync(absoluteTarget)
    ? extractStaticScriptMeta(readFileSync(absoluteTarget, 'utf8'))
    : undefined
}

function mergeTags(
  baseTags: readonly string[],
  builtinTags: readonly string[] | undefined,
  metaTags: readonly string[] | undefined,
): string[] {
  return [
    ...new Set([...baseTags, ...(builtinTags ?? []), ...(metaTags ?? [])]),
  ].toSorted()
}

function isSharedMultiCommandEntry(
  name: string,
  rawCommand: string,
  scriptFile: string | undefined,
  staticMeta: StaticScriptMeta | undefined,
): boolean {
  if (!scriptFile) {
    return false
  }
  const tokens = rawCommand.trim().split(/\s+/).filter(Boolean)
  if (tokens.length > 2) {
    return true
  }
  return Boolean(staticMeta?.npmScript && staticMeta.npmScript !== name)
}

function buildSharedBuiltinDetails(
  builtin: BuiltinScriptInfo,
  usage: string | undefined,
  staticMeta: StaticScriptMeta | undefined,
): {
  category: ScriptCategory
  action: string
  description: string
  usage: string | undefined
  supportsJson: boolean
  mutates: boolean
} {
  return {
    category: builtin.category,
    action: builtin.action,
    description: capitalizeSentence(builtin.description),
    usage,
    supportsJson: Boolean(builtin.supportsJson),
    mutates: builtin.mutates ?? Boolean(staticMeta?.mutates),
  }
}

function resolveEntryDetails(
  name: string,
  rawCommand: string,
  scriptFile: string | undefined,
  staticMeta: StaticScriptMeta | undefined,
  builtin: BuiltinScriptInfo | undefined,
): {
  category: ScriptCategory
  action: string
  description: string
  usage: string | undefined
  supportsJson: boolean
  mutates: boolean
} {
  const meta = staticMeta ?? {}
  const info: Partial<BuiltinScriptInfo> = builtin ?? {}
  return {
    category: meta.category ?? info.category ?? inferCategory(name, scriptFile),
    action: info.action ?? defaultActionFromId(name),
    description: capitalizeSentence(
      meta.describe ?? info.description ?? `Run ${rawCommand}`,
    ),
    usage: meta.help,
    supportsJson: meta.json !== undefined || Boolean(info.supportsJson),
    mutates: meta.mutates ?? Boolean(info.mutates),
  }
}

function buildPackageEntry(
  root: string,
  name: string,
  rawCommand: string,
): { entry: CatalogEntry; scriptFile?: string | undefined } {
  const scriptFile = extractNodeScriptTarget(rawCommand)
  const staticMeta = readStaticMetaIfPresent(root, scriptFile)
  const builtin = BUILTIN_PACKAGE_SCRIPTS[name]
  const details =
    builtin &&
    isSharedMultiCommandEntry(name, rawCommand, scriptFile, staticMeta)
      ? buildSharedBuiltinDetails(builtin, staticMeta?.help, staticMeta)
      : resolveEntryDetails(name, rawCommand, scriptFile, staticMeta, builtin)
  const entry: CatalogEntry = {
    id: name,
    command: `pnpm run ${name}`,
    rawCommand,
    scriptFile,
    source: 'package.json',
    ...details,
    ...(staticMeta?.examples ? { examples: staticMeta.examples } : {}),
    npmScript: name,
    tags: mergeTags(
      name.split(/[:-]+/).filter(Boolean),
      builtin?.tags,
      staticMeta?.tags,
    ),
    hasScriptMeta: staticMeta !== undefined,
  }
  return { scriptFile, entry }
}

function collectPackageEntries(
  root: string,
  scripts: Record<string, string>,
): { entries: CatalogEntry[]; coveredFiles: Set<string> } {
  const entries: CatalogEntry[] = []
  const coveredFiles = new Set<string>()
  for (const name of Object.keys(scripts).toSorted()) {
    const built = buildPackageEntry(root, name, scripts[name]!)
    if (built.scriptFile) {
      coveredFiles.add(built.scriptFile)
    }
    entries.push(built.entry)
  }
  return { entries, coveredFiles }
}

function buildStandaloneEntry(
  normalized: string,
  staticMeta: StaticScriptMeta,
): CatalogEntry {
  const curated = CURATED_STANDALONE_SCRIPTS[normalized]
  const category =
    staticMeta.category ??
    curated?.category ??
    inferCategory(normalized, normalized)
  const tagSet = new Set<string>([
    ...normalized
      .replace(/^scripts\//, '')
      .replace(/\.mts$/, '')
      .split(/[/_-]+/)
      .filter(Boolean),
    ...(curated?.tags ?? []),
    ...(staticMeta.tags ?? []),
  ])
  return {
    id: normalized,
    command: `node ${normalized}`,
    rawCommand: `node ${normalized}`,
    scriptFile: normalized,
    source: 'standalone',
    category,
    action: curated?.action ?? defaultActionFromId(normalized),
    description: capitalizeSentence(staticMeta.describe!),
    ...(staticMeta.help ? { usage: staticMeta.help } : {}),
    ...(staticMeta.examples ? { examples: staticMeta.examples } : {}),
    tags: [...tagSet].toSorted(),
    hasScriptMeta: true,
    supportsJson: staticMeta.json !== undefined,
    mutates: Boolean(staticMeta.mutates),
  }
}

function collectStandaloneEntries(
  root: string,
  coveredFiles: ReadonlySet<string>,
): CatalogEntry[] {
  const candidates = globSync('scripts/**/*.mts', { cwd: root }).toSorted()
  const entries: CatalogEntry[] = []
  for (const relPath of candidates) {
    const normalized = relPath.replaceAll('\\', '/')
    if (
      normalized === 'scripts/_shared/cli.mts' ||
      coveredFiles.has(normalized)
    ) {
      continue
    }
    const source = readFileSync(path.resolve(root, normalized), 'utf8')
    const staticMeta = extractStaticScriptMeta(source)
    if (!staticMeta?.describe) {
      continue
    }
    entries.push(buildStandaloneEntry(normalized, staticMeta))
  }
  return entries
}

export function buildScriptCatalog(root = REPO_ROOT): CatalogReport {
  const manifest = JSON.parse(
    readFileSync(path.resolve(root, 'package.json'), 'utf8'),
  ) as { version?: string; scripts?: Record<string, string> }
  const scripts = manifest.scripts ?? {}
  const { entries: pkgEntries, coveredFiles } = collectPackageEntries(
    root,
    scripts,
  )
  const standaloneEntries = collectStandaloneEntries(root, coveredFiles)
  const allEntries = [...pkgEntries, ...standaloneEntries]
  return {
    schemaVersion: CATALOG_SCHEMA_VERSION,
    version: manifest.version ?? '0.0.0',
    count: allEntries.length,
    packageScriptCount: pkgEntries.length,
    standaloneScriptCount: standaloneEntries.length,
    entries: allEntries,
  }
}

function tokenizeIntent(query: string): string[] {
  return query
    .toLowerCase()
    .split(/[^a-z0-9:._-]+/)
    .map(t => t.trim())
    .filter(Boolean)
}

function scoreSingleTerm(
  term: string,
  fields: {
    idLower: string
    cmdLower: string
    actionLower: string
    descLower: string
    catLower: string
    tagsLower: readonly string[]
  },
): number {
  let termScore = 0
  if (fields.idLower === term) {
    termScore += 30
  } else if (fields.idLower.includes(term)) {
    termScore += 18
  }
  if (fields.tagsLower.includes(term)) {
    termScore += 16
  } else if (fields.tagsLower.some(t => t.includes(term))) {
    termScore += 9
  }
  if (fields.catLower === term) {
    termScore += 12
  }
  if (fields.actionLower.includes(term)) {
    termScore += 10
  }
  if (fields.descLower.includes(term) || fields.cmdLower.includes(term)) {
    termScore += 6
  }
  return termScore
}

function scoreEntry(
  entry: CatalogEntry,
  rawQuery: string,
  terms: readonly string[],
): CatalogFindMatch | undefined {
  const fields = {
    idLower: entry.id.toLowerCase(),
    cmdLower: entry.command.toLowerCase(),
    actionLower: entry.action.toLowerCase(),
    descLower: entry.description.toLowerCase(),
    catLower: entry.category.toLowerCase(),
    tagsLower: entry.tags.map(t => t.toLowerCase()),
  }

  let score = 0
  const matched = new Set<string>()
  const normalizedQuery = rawQuery.trim().toLowerCase()
  if (normalizedQuery && fields.idLower === normalizedQuery) {
    score += 100
    matched.add(normalizedQuery)
  } else if (normalizedQuery && fields.idLower.includes(normalizedQuery)) {
    score += 40
    matched.add(normalizedQuery)
  }
  for (const term of terms) {
    const termScore = scoreSingleTerm(term, fields)
    if (termScore > 0) {
      score += termScore
      matched.add(term)
    }
  }
  if (score === 0) {
    return undefined
  }
  if (entry.source === 'package.json') {
    score += 2
  }
  return { entry, score, matchedTerms: [...matched] }
}

export function findCatalogEntries(
  entries: readonly CatalogEntry[],
  query: string,
): CatalogFindMatch[] {
  const terms = tokenizeIntent(query)
  if (terms.length === 0) {
    return []
  }
  const matches: CatalogFindMatch[] = []
  for (const entry of entries) {
    const scored = scoreEntry(entry, query, terms)
    if (scored) {
      matches.push(scored)
    }
  }
  return matches.toSorted(
    (a, b) => b.score - a.score || a.entry.id.localeCompare(b.entry.id),
  )
}

function formatMarkdownTable(
  headers: readonly string[],
  rows: ReadonlyArray<readonly string[]>,
): string {
  const widths = headers.map((h, i) =>
    Math.max(h.length, ...rows.map(r => (r[i] ?? '').length)),
  )
  const padRow = (cells: readonly string[]) =>
    `| ${cells.map((c, i) => c.padEnd(widths[i]!)).join(' | ')} |`
  const divider = `| ${widths.map(w => '-'.repeat(Math.max(3, w))).join(' | ')} |`
  return [padRow(headers), divider, ...rows.map(padRow)].join('\n')
}

export function loadScriptRecipes(root = REPO_ROOT): ScriptRecipe[] {
  const recipesPath = path.resolve(root, SCRIPT_RECIPES_PATH)
  if (!existsSync(recipesPath)) {
    return []
  }
  const parsed = JSON.parse(readFileSync(recipesPath, 'utf8')) as {
    recipes?: ScriptRecipe[]
  }
  return Array.isArray(parsed.recipes) ? parsed.recipes : []
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0
}

function validateRecipeStep(
  step: Partial<ScriptRecipeStep> | undefined,
  stepLoc: string,
  byId: ReadonlyMap<string, CatalogEntry>,
  errors: string[],
): void {
  if (
    typeof step?.scriptId !== 'string' ||
    typeof step?.command !== 'string' ||
    typeof step?.note !== 'string'
  ) {
    errors.push(`${stepLoc} must specify string scriptId, command, and note.`)
    return
  }
  const catalogEntry = byId.get(step.scriptId)
  if (!catalogEntry) {
    errors.push(`${stepLoc} references unknown scriptId "${step.scriptId}".`)
    return
  }
  if (
    step.command !== catalogEntry.command &&
    !step.command.startsWith(`${catalogEntry.command} `)
  ) {
    errors.push(
      `${stepLoc} command "${step.command}" does not start with "${catalogEntry.command}".`,
    )
  }
}

function validateSingleRecipe(
  raw: unknown,
  idx: number,
  seenRecipeIds: Set<string>,
  byId: ReadonlyMap<string, CatalogEntry>,
  errors: string[],
): void {
  const loc = `${SCRIPT_RECIPES_PATH} recipes[${idx}]`
  if (typeof raw !== 'object' || raw === null) {
    errors.push(`${loc} must be an object.`)
    return
  }
  const recipe = raw as Partial<ScriptRecipe>
  if (!isNonEmptyString(recipe.id)) {
    errors.push(`${loc} is missing non-empty string "id".`)
    return
  }
  if (seenRecipeIds.has(recipe.id)) {
    errors.push(
      `${SCRIPT_RECIPES_PATH} has duplicate recipe id "${recipe.id}".`,
    )
  }
  seenRecipeIds.add(recipe.id)
  if (!isNonEmptyString(recipe.title)) {
    errors.push(`${loc} ("${recipe.id}") is missing non-empty "title".`)
  }
  if (!isNonEmptyString(recipe.description)) {
    errors.push(`${loc} ("${recipe.id}") is missing non-empty "description".`)
  }
  if (
    !Array.isArray(recipe.intents) ||
    recipe.intents.length === 0 ||
    recipe.intents.some(i => !isNonEmptyString(i))
  ) {
    errors.push(
      `${loc} ("${recipe.id}") must define at least one non-empty intent phrase.`,
    )
  }
  if (!Array.isArray(recipe.steps) || recipe.steps.length === 0) {
    errors.push(
      `${loc} ("${recipe.id}") must define at least one ordered step.`,
    )
    return
  }
  for (const [stepIdx, step] of recipe.steps.entries()) {
    validateRecipeStep(
      step,
      `${loc} ("${recipe.id}") step[${stepIdx}]`,
      byId,
      errors,
    )
  }
}

function validateScriptRecipes(
  root: string,
  entries: readonly CatalogEntry[],
): string[] {
  const recipesPath = path.resolve(root, SCRIPT_RECIPES_PATH)
  if (!existsSync(recipesPath)) {
    return []
  }
  let parsed: { recipes?: unknown }
  try {
    parsed = JSON.parse(readFileSync(recipesPath, 'utf8')) as {
      recipes?: unknown
    }
  } catch (error) {
    return [
      `Failed to parse ${SCRIPT_RECIPES_PATH}: ${error instanceof Error ? error.message : String(error)}`,
    ]
  }
  if (!Array.isArray(parsed.recipes)) {
    return [`${SCRIPT_RECIPES_PATH} must contain a "recipes" array.`]
  }
  const errors: string[] = []
  const byId = new Map(entries.map(e => [e.id, e]))
  const seenRecipeIds = new Set<string>()
  for (const [idx, raw] of parsed.recipes.entries()) {
    validateSingleRecipe(raw, idx, seenRecipeIds, byId, errors)
  }
  return errors
}

function normalizePhrase(value: string): string {
  return tokenizeIntent(value).join(' ')
}

function scoreRecipeIntentPhrases(
  normalizedQuery: string,
  terms: readonly string[],
  intents: ReadonlyArray<{ raw: string; norm: string; terms: string[] }>,
  matchedTerms: Set<string>,
): { score: number; matchedIntent?: string | undefined } {
  let score = 0
  let matchedIntent: string | undefined
  for (const intent of intents) {
    if (intent.norm === normalizedQuery) {
      for (const t of terms) {
        matchedTerms.add(t)
      }
      return { score: 120, matchedIntent: intent.raw }
    }
    if (
      normalizedQuery.length >= 4 &&
      (intent.norm.includes(normalizedQuery) ||
        normalizedQuery.includes(intent.norm))
    ) {
      score += 60
      matchedIntent ??= intent.raw
      for (const t of terms) {
        if (intent.norm.includes(t)) {
          matchedTerms.add(t)
        }
      }
    }
  }
  return { score, matchedIntent }
}

function scoreRecipeTerm(
  term: string,
  intents: ReadonlyArray<{ norm: string; terms: string[] }>,
  fields: { idLower: string; titleLower: string; descLower: string },
): number {
  let termScore = 0
  if (intents.some(i => i.terms.includes(term))) {
    termScore += 20
  } else if (intents.some(i => i.norm.includes(term))) {
    termScore += 10
  }
  if (fields.idLower.includes(term)) {
    termScore += 14
  }
  if (fields.titleLower.includes(term)) {
    termScore += 10
  }
  if (fields.descLower.includes(term)) {
    termScore += 4
  }
  return termScore
}

function scoreSingleRecipe(
  recipe: ScriptRecipe,
  normalizedQuery: string,
  terms: readonly string[],
): ScriptRecipeMatch | undefined {
  const matchedTerms = new Set<string>()
  const fields = {
    idLower: recipe.id.toLowerCase(),
    titleLower: recipe.title.toLowerCase(),
    descLower: recipe.description.toLowerCase(),
  }
  const normalizedIntents = recipe.intents.map(intent => ({
    raw: intent,
    norm: normalizePhrase(intent),
    terms: tokenizeIntent(intent),
  }))

  let score = fields.idLower === normalizedQuery ? 120 : 0
  let matchedIntent = fields.idLower === normalizedQuery ? recipe.id : undefined
  if (matchedIntent) {
    matchedTerms.add(normalizedQuery)
  }

  const phrase = scoreRecipeIntentPhrases(
    normalizedQuery,
    terms,
    normalizedIntents,
    matchedTerms,
  )
  score += phrase.score
  matchedIntent ??= phrase.matchedIntent

  for (const term of terms) {
    const termScore = scoreRecipeTerm(term, normalizedIntents, fields)
    if (termScore > 0) {
      score += termScore
      matchedTerms.add(term)
    }
  }
  if (matchedTerms.size === terms.length && terms.length > 1) {
    score += 25
  }
  if (score < 20) {
    return undefined
  }
  return {
    recipe,
    score,
    ...(matchedIntent ? { matchedIntent } : {}),
    matchedTerms: [...matchedTerms],
  }
}

export function findScriptRecipes(
  recipes: readonly ScriptRecipe[],
  query: string,
): ScriptRecipeMatch[] {
  const terms = tokenizeIntent(query)
  if (terms.length === 0) {
    return []
  }
  const normalizedQuery = terms.join(' ')
  const matches: ScriptRecipeMatch[] = []
  for (const recipe of recipes) {
    const scored = scoreSingleRecipe(recipe, normalizedQuery, terms)
    if (scored) {
      matches.push(scored)
    }
  }
  return matches.toSorted(
    (a, b) => b.score - a.score || a.recipe.id.localeCompare(b.recipe.id),
  )
}

function tokenizeRecipeCommand(command: string): string[] {
  const tokens: string[] = []
  let current = ''
  let quote: '"' | "'" | undefined
  for (let i = 0; i < command.length; i += 1) {
    const ch = command[i]!
    if (quote) {
      if (ch === quote) {
        quote = undefined
      } else {
        current += ch
      }
      continue
    }
    if (ch === '"' || ch === "'") {
      quote = ch
      continue
    }
    if (/\s/.test(ch)) {
      if (current) {
        tokens.push(current)
        current = ''
      }
      continue
    }
    current += ch
  }
  if (current) {
    tokens.push(current)
  }
  return tokens
}

function findRecipePlaceholders(command: string): string[] {
  return [...command.matchAll(/<[^>\s]+>/g)].map(m => m[0])
}

function defaultExecRecipeStep(
  args: readonly string[],
  cwd: string,
  captureOutput: boolean,
): { exitCode: number; stdout?: string; stderr?: string; error?: string } {
  const [cmd, ...rest] = args
  if (!cmd) {
    return { exitCode: 1, error: 'Empty recipe step command.' }
  }
  const res = spawnSync(cmd, rest, {
    cwd,
    encoding: 'utf8',
    stdio: captureOutput ? ['ignore', 'pipe', 'pipe'] : 'inherit',
  })
  if (res.error) {
    return { exitCode: 1, error: res.error.message }
  }
  const exitCode = res.status ?? 1
  return {
    exitCode,
    ...(captureOutput && res.stdout ? { stdout: res.stdout.trim() } : {}),
    ...(captureOutput && res.stderr ? { stderr: res.stderr.trim() } : {}),
    ...(exitCode !== 0 && !res.error
      ? {
          error:
            (res.stderr || res.stdout || '')
              .trim()
              .split('\n')
              .slice(-4)
              .join(' | ') || `Exited with status ${exitCode}`,
        }
      : {}),
  }
}

export function runScriptRecipe(
  recipeId: string,
  options: RunScriptRecipeOptions = {},
): RecipeRunReport {
  const startedAt = performance.now()
  const root = options.root ?? REPO_ROOT
  const dryRun = Boolean(options.dryRun)
  const recipes = loadScriptRecipes(root)
  const recipe = recipes.find(r => r.id === recipeId)
  if (!recipe) {
    const validIds = recipes.map(r => r.id).join(', ')
    throw new Error(
      `Unknown recipe "${recipeId}". Valid recipes: ${validIds || '(none)'}`,
    )
  }
  const execStep = options.execStep ?? defaultExecRecipeStep
  const steps: RecipeStepExecution[] = []
  const errors: string[] = []

  for (let i = 0; i < recipe.steps.length; i += 1) {
    const step = recipe.steps[i]!
    const placeholders = findRecipePlaceholders(step.command)
    if (dryRun) {
      steps.push({
        index: i + 1,
        scriptId: step.scriptId,
        command: step.command,
        note: step.note,
        ok: true,
        exitCode: 0,
        durationMs: 0,
        dryRun: true,
        ...(placeholders.length > 0 ? { placeholders } : {}),
      })
      continue
    }
    if (placeholders.length > 0) {
      const msg = `Step ${i + 1} (${step.scriptId}) contains unresolved placeholder(s): ${placeholders.join(', ')}. Run the command manually with concrete values.`
      errors.push(msg)
      steps.push({
        index: i + 1,
        scriptId: step.scriptId,
        command: step.command,
        note: step.note,
        ok: false,
        exitCode: 2,
        durationMs: 0,
        dryRun: false,
        placeholders,
        error: msg,
      })
      break
    }
    const stepStart = performance.now()
    const tokens = tokenizeRecipeCommand(step.command)
    const outcome = execStep(tokens, root, Boolean(options.json))
    const ok = outcome.exitCode === 0
    steps.push({
      index: i + 1,
      scriptId: step.scriptId,
      command: step.command,
      note: step.note,
      ok,
      exitCode: outcome.exitCode,
      durationMs: Math.round(performance.now() - stepStart),
      dryRun: false,
      ...(outcome.stdout ? { stdout: outcome.stdout } : {}),
      ...(outcome.stderr ? { stderr: outcome.stderr } : {}),
      ...(outcome.error ? { error: outcome.error } : {}),
    })
    if (!ok) {
      errors.push(
        `Recipe "${recipe.id}" failed at step ${i + 1} (${step.command}): ${outcome.error ?? `exit ${outcome.exitCode}`}`,
      )
      break
    }
  }

  return {
    ok: errors.length === 0,
    recipeId: recipe.id,
    title: recipe.title,
    dryRun,
    durationMs: Math.round(performance.now() - startedAt),
    steps,
    errors,
  }
}

export function renderAgentsCatalogTable(
  entries: readonly CatalogEntry[],
  recipes: readonly ScriptRecipe[] = [],
): string {
  const pkgEntries = entries
    .filter(e => e.source === 'package.json' && e.id !== 'prepublishOnly')
    .toSorted(
      (a, b) =>
        CATEGORY_ORDER.indexOf(a.category) -
          CATEGORY_ORDER.indexOf(b.category) || a.id.localeCompare(b.id),
    )
  const rows = pkgEntries.map(e => [
    e.action,
    `\`${e.command}\``,
    e.description.replaceAll('|', '\\|'),
  ])
  const sections: string[] = [
    AGENTS_CATALOG_START,
    '',
    '## Action → Exact Script',
    '',
    'Auto-generated from `package.json`, `SCRIPT_META`, and `.config/script-recipes.json` via `pnpm run scripts --sync-docs` (verified by `pnpm run check:codify`). Use `pnpm run scripts --find "<intent>"` to route high-level intents to recipes and scripts.',
    '',
    formatMarkdownTable(['Action', 'Exact script', 'Purpose'], rows),
  ]
  if (recipes.length > 0) {
    const recipeRows = recipes.map(r => [
      r.intents[0] ?? r.title,
      r.steps.map(s => `\`${s.command}\``).join(' → '),
      r.description.replaceAll('|', '\\|'),
    ])
    sections.push(
      '',
      '### Intent → Recipe',
      '',
      formatMarkdownTable(
        ['Intent', 'Ordered sequence', 'Outcome'],
        recipeRows,
      ),
    )
  }
  sections.push('', AGENTS_CATALOG_END)
  return sections.join('\n')
}

export function renderCatalogMarkdown(
  entries: readonly CatalogEntry[],
  recipes: readonly ScriptRecipe[] = [],
): string {
  const lines: string[] = [
    '# Aiah Script Catalog',
    '',
    '> Auto-generated by `node scripts/catalog.mts --sync-docs`. Do not hand-edit.',
    '',
  ]
  if (recipes.length > 0) {
    lines.push('## Intent → Recipe', '')
    const recipeRows = recipes.map(r => [
      `\`${r.id}\``,
      r.intents.map(i => `\`${i}\``).join(', '),
      r.steps.map(s => `\`${s.command}\``).join(' → '),
      r.description.replaceAll('|', '\\|'),
    ])
    lines.push(
      formatMarkdownTable(
        ['Recipe', 'Intents', 'Ordered sequence', 'Description'],
        recipeRows,
      ),
      '',
    )
  }
  for (const category of CATEGORY_ORDER) {
    const group = entries.filter(e => e.category === category)
    if (group.length === 0) {
      continue
    }
    lines.push(`## ${CATEGORY_LABELS[category]}`, '')
    const rows = group.map(e => [
      e.action,
      `\`${e.command}\``,
      e.supportsJson ? '`--json`' : '—',
      e.description.replaceAll('|', '\\|'),
    ])
    lines.push(
      formatMarkdownTable(['Action', 'Command', 'JSON', 'Description'], rows),
      '',
    )
  }
  return `${lines.join('\n').trimEnd()}\n`
}

export function spliceAgentsCatalog(
  agentsMd: string,
  renderedBlock: string,
): string {
  const startIndex = agentsMd.indexOf(AGENTS_CATALOG_START)
  const endIndex = agentsMd.indexOf(AGENTS_CATALOG_END)
  if (startIndex >= 0 && endIndex > startIndex) {
    const before = agentsMd.slice(0, startIndex).trimEnd()
    const after = agentsMd
      .slice(endIndex + AGENTS_CATALOG_END.length)
      .trimStart()
    return after
      ? `${before}\n\n${renderedBlock}\n\n${after}`
      : `${before}\n\n${renderedBlock}\n`
  }
  return `${agentsMd.trimEnd()}\n\n${renderedBlock}\n`
}

export function syncCatalogDocs(root = REPO_ROOT): {
  agentsPath: string
  catalogPath: string
} {
  const report = buildScriptCatalog(root)
  const recipes = loadScriptRecipes(root)
  const agentsPath = path.resolve(root, 'AGENTS.md')
  const catalogPath = path.resolve(root, '.config/scripts-catalog.md')
  const currentAgents = readFileSync(agentsPath, 'utf8')
  const nextAgents = spliceAgentsCatalog(
    currentAgents,
    renderAgentsCatalogTable(report.entries, recipes),
  )
  writeFileSync(agentsPath, nextAgents, 'utf8')
  mkdirSync(path.dirname(catalogPath), { recursive: true })
  writeFileSync(
    catalogPath,
    renderCatalogMarkdown(report.entries, recipes),
    'utf8',
  )
  return { agentsPath, catalogPath }
}

function verifyPackageScriptTargets(
  root: string,
  scripts: Record<string, string>,
): string[] {
  const errors: string[] = []
  for (const [name, cmd] of Object.entries(scripts)) {
    const target = extractNodeScriptTarget(cmd)
    if (!target) {
      continue
    }
    const fullTarget = path.resolve(root, target)
    if (!existsSync(fullTarget)) {
      errors.push(
        `package.json script "${name}" references missing file: ${target}`,
      )
      continue
    }
    if (
      target.startsWith('scripts/') ||
      target.startsWith('test/scripts/') ||
      target.startsWith('.vowen/scripts/')
    ) {
      const meta = extractStaticScriptMeta(readFileSync(fullTarget, 'utf8'))
      if (!meta?.describe) {
        errors.push(
          `package.json script "${name}" target ${target} is missing SCRIPT_META.describe`,
        )
      }
    }
  }
  return errors
}

function verifyGeneratedCatalogFiles(
  root: string,
  entries: readonly CatalogEntry[],
  recipes: readonly ScriptRecipe[],
): string[] {
  const errors: string[] = []
  const agentsPath = path.resolve(root, 'AGENTS.md')
  if (!existsSync(agentsPath)) {
    errors.push('Missing AGENTS.md')
  } else {
    const currentAgents = readFileSync(agentsPath, 'utf8')
    const hasMarkers =
      currentAgents.includes(AGENTS_CATALOG_START) &&
      currentAgents.includes(AGENTS_CATALOG_END)
    const expectedAgents = spliceAgentsCatalog(
      currentAgents,
      renderAgentsCatalogTable(entries, recipes),
    )
    if (!hasMarkers) {
      errors.push(
        'AGENTS.md is missing generated scripts catalog block; run `pnpm run scripts --sync-docs`.',
      )
    } else if (currentAgents !== expectedAgents) {
      errors.push(
        'AGENTS.md scripts lookup table is out of sync; run `pnpm run scripts --sync-docs`.',
      )
    }
  }

  const catalogDocPath = path.resolve(root, '.config/scripts-catalog.md')
  if (!existsSync(catalogDocPath)) {
    errors.push(
      'Missing .config/scripts-catalog.md; run `pnpm run scripts --sync-docs`.',
    )
  } else if (
    readFileSync(catalogDocPath, 'utf8') !==
    renderCatalogMarkdown(entries, recipes)
  ) {
    errors.push(
      '.config/scripts-catalog.md is out of sync; run `pnpm run scripts --sync-docs`.',
    )
  }
  return errors
}

export function verifyCatalogIntegrity(root = REPO_ROOT): string[] {
  const manifestPath = path.resolve(root, 'package.json')
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
    scripts?: Record<string, string>
  }
  const scripts = manifest.scripts ?? {}
  const report = buildScriptCatalog(root)
  const recipeErrors = validateScriptRecipes(root, report.entries)
  const recipes = recipeErrors.length === 0 ? loadScriptRecipes(root) : []
  return [
    ...scriptAliasProblems(scripts).map(
      aliasError => `package.json script alias violation: ${aliasError}`,
    ),
    ...verifyPackageScriptTargets(root, scripts),
    ...recipeErrors,
    ...verifyGeneratedCatalogFiles(root, report.entries, recipes),
  ]
}

function formatTextCatalog(
  entries: readonly CatalogEntry[],
  header?: string,
): string {
  const lines: string[] = []
  if (header) {
    lines.push(header, '')
  }
  for (const category of CATEGORY_ORDER) {
    const group = entries.filter(e => e.category === category)
    if (group.length === 0) {
      continue
    }
    lines.push(`[${CATEGORY_LABELS[category]}]`)
    const maxCmd = Math.max(...group.map(e => e.command.length))
    for (const entry of group) {
      const jsonBadge = entry.supportsJson ? ' [json]' : ''
      lines.push(
        `  ${entry.command.padEnd(maxCmd + 2)}${entry.description}${jsonBadge}`,
      )
    }
    lines.push('')
  }
  return `${lines.join('\n').trimEnd()}\n`
}

async function smokeCheckSingleScript(
  root: string,
  scriptFile: string,
): Promise<ScriptSmokeCheckItem> {
  const startedAt = performance.now()
  try {
    const { stdout } = await execFileAsync(
      process.execPath,
      [path.resolve(root, scriptFile), '--describe', '--json'],
      { cwd: root, encoding: 'utf8', timeout: 15_000 },
    )
    const parsed = JSON.parse(stdout.trim()) as {
      name?: unknown
      version?: unknown
      description?: unknown
    }
    if (
      typeof parsed.name !== 'string' ||
      typeof parsed.version !== 'string' ||
      typeof parsed.description !== 'string' ||
      parsed.description.trim().length === 0
    ) {
      return {
        scriptFile,
        ok: false,
        durationMs: Math.round(performance.now() - startedAt),
        error:
          '--describe --json payload missing name, version, or description.',
      }
    }
    return {
      scriptFile,
      ok: true,
      durationMs: Math.round(performance.now() - startedAt),
      name: parsed.name,
    }
  } catch (error) {
    return {
      scriptFile,
      ok: false,
      durationMs: Math.round(performance.now() - startedAt),
      error: error instanceof Error ? error.message : String(error),
    }
  }
}

export function isMutatingContractEntry(entry: CatalogEntry): boolean {
  return entry.mutates && Boolean(entry.scriptFile)
}

function splitNodeScriptCommand(rawCommand: string): string[] | undefined {
  const tokens = rawCommand.trim().split(/\s+/).filter(Boolean)
  if (tokens[0] !== 'node' || !tokens[1]) {
    return undefined
  }
  return tokens.slice(1)
}

async function smokeCheckMutatingDryRun(
  root: string,
  entry: CatalogEntry,
): Promise<ScriptSmokeCheckItem> {
  const startedAt = performance.now()
  const label = `${entry.id} (--dry-run --json)`
  const nodeArgs = splitNodeScriptCommand(entry.rawCommand)
  if (!nodeArgs) {
    return {
      scriptFile: label,
      ok: false,
      durationMs: Math.round(performance.now() - startedAt),
      error: `Unable to parse node command for ${entry.id}: ${entry.rawCommand}`,
    }
  }
  try {
    const [target, ...rest] = nodeArgs
    const { stdout } = await execFileAsync(
      process.execPath,
      [path.resolve(root, target!), ...rest, '--dry-run', '--json'],
      { cwd: root, encoding: 'utf8', timeout: 15_000 },
    )
    const parsed = JSON.parse(stdout.trim()) as { ok?: unknown }
    if (parsed.ok !== true) {
      return {
        scriptFile: label,
        ok: false,
        durationMs: Math.round(performance.now() - startedAt),
        error: `--dry-run --json did not return ok=true.`,
      }
    }
    return {
      scriptFile: label,
      ok: true,
      durationMs: Math.round(performance.now() - startedAt),
      name: entry.id,
    }
  } catch (error) {
    return {
      scriptFile: label,
      ok: false,
      durationMs: Math.round(performance.now() - startedAt),
      error: error instanceof Error ? error.message : String(error),
    }
  }
}

async function runWithConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T) => Promise<R>,
): Promise<R[]> {
  const results = Array.from<R>({ length: items.length })
  let nextIndex = 0
  const workers = Array.from(
    { length: Math.min(Math.max(1, concurrency), items.length) },
    async () => {
      while (nextIndex < items.length) {
        const idx = nextIndex
        nextIndex += 1
        results[idx] = await fn(items[idx]!)
      }
    },
  )
  await Promise.all(workers)
  return results
}

export async function smokeCheckCatalogScripts(
  root = REPO_ROOT,
  concurrency = 10,
): Promise<ScriptSmokeCheckReport> {
  const startedAt = performance.now()
  const report = buildScriptCatalog(root)
  const scriptFiles = [
    ...new Set(
      report.entries
        .filter(
          e =>
            Boolean(e.scriptFile) &&
            (e.source === 'package.json' || e.hasScriptMeta),
        )
        .map(e => e.scriptFile!),
    ),
  ].toSorted()

  const mutatingEntries = report.entries.filter(isMutatingContractEntry)
  const tasks: Array<() => Promise<ScriptSmokeCheckItem>> = [
    ...scriptFiles.map(file => () => smokeCheckSingleScript(root, file)),
    ...mutatingEntries.map(
      entry => () => smokeCheckMutatingDryRun(root, entry),
    ),
  ]
  const results = await runWithConcurrency(tasks, concurrency, task => task())

  const failed = results.filter(r => !r.ok).length
  return {
    ok: failed === 0,
    checked: results.length,
    failed,
    durationMs: Math.round(performance.now() - startedAt),
    results,
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Discover, search, execute recipes, smoke-check, validate, and sync the self-describing Aiah script catalog.',
  help: [
    'Usage: pnpm run scripts [--all] [--find "<intent>"] [--run <recipe-id> [--dry-run]] [--category <name>] [--json] [--check] [--sync-docs] [--check-docs]',
    '',
    'Options:',
    '  --all               Include all standalone runnable scripts under scripts/ in listing output',
    '  --find <query>      Rank recipes and scripts matching a natural-language intent or keyword',
    '  --run <recipe-id>   Execute a recipe from .config/script-recipes.json step-by-step (fail-fast)',
    '  --dry-run           With --run, print the ordered recipe steps without executing them',
    '  --category <name>   Filter scripts by category (check, test, build, release, vowen, setup, bot, metal, ...)',
    '  --json              Emit machine-readable JSON catalog (schemaVersion 2) or search/run/check results',
    '  --check             Run subprocess --describe --json smoke tests across every self-describing script',
    '  --sync-docs         Regenerate AGENTS.md lookup table and .config/scripts-catalog.md',
    '  --check-docs        Verify AGENTS.md, .config/scripts-catalog.md, and package.json scripts are in sync',
  ].join('\n'),
  category: 'catalog',
  tags: [
    'scripts',
    'catalog',
    'discover',
    'find',
    'run',
    'recipes',
    'docs',
    'agents',
    'check',
  ],
  examples: [
    'pnpm run scripts',
    'pnpm run scripts --all',
    'pnpm run scripts --all --json',
    'pnpm run scripts --find "release tag"',
    'pnpm run scripts -- --run finish-release-after-2fa --dry-run --json',
    'pnpm run scripts --check --json',
    'pnpm run scripts --sync-docs',
    'pnpm run scripts --check-docs',
  ],
  npmScript: 'scripts',
  json: 'native',
  mutates: false,
}

function renderFindOutput(
  query: string,
  entries: readonly CatalogEntry[],
  recipes: readonly ScriptRecipe[],
  schemaVersion: number,
  json: boolean,
): number {
  const recipeMatches = findScriptRecipes(recipes, query)
  const matches = findCatalogEntries(entries, query)
  if (json) {
    process.stdout.write(
      `${JSON.stringify(
        {
          schemaVersion,
          query,
          count: matches.length,
          recipeCount: recipeMatches.length,
          recipes: recipeMatches.map(m => ({
            score: m.score,
            ...(m.matchedIntent ? { matchedIntent: m.matchedIntent } : {}),
            matchedTerms: m.matchedTerms,
            ...m.recipe,
          })),
          matches: matches.map(m => ({
            score: m.score,
            matchedTerms: m.matchedTerms,
            ...m.entry,
          })),
        },
        null,
        2,
      )}\n`,
    )
    return 0
  }
  if (recipeMatches.length === 0 && matches.length === 0) {
    process.stdout.write(`No recipes or scripts matched "${query}".\n`)
    return 0
  }
  if (recipeMatches.length > 0) {
    process.stdout.write('Recommended Recipe(s):\n')
    for (const rm of recipeMatches.slice(0, 3)) {
      process.stdout.write(
        `\n  [${rm.recipe.id}] ${rm.recipe.title} — ${rm.recipe.description}\n`,
      )
      rm.recipe.steps.forEach((step, idx) => {
        process.stdout.write(
          `    ${idx + 1}. ${step.command}  # ${step.note}\n`,
        )
      })
    }
    if (matches.length > 0) {
      process.stdout.write('\nMatching Scripts:\n')
    }
  }
  if (matches.length > 0) {
    const maxCmd = Math.max(...matches.map(m => m.entry.command.length))
    for (const m of matches) {
      process.stdout.write(
        `${m.entry.command.padEnd(maxCmd + 2)}${m.entry.description}\n`,
      )
    }
  }
  return 0
}

async function runCatalogCheckMode(
  root: string,
  json: boolean,
): Promise<number> {
  const smoke = await smokeCheckCatalogScripts(root)
  if (json) {
    process.stdout.write(`${JSON.stringify(smoke, null, 2)}\n`)
    return smoke.ok ? 0 : 1
  }
  for (const item of smoke.results) {
    if (!item.ok) {
      process.stderr.write(`✗ ${item.scriptFile}: ${item.error}\n`)
    }
  }
  process.stdout.write(
    `Script --describe --json smoke check ${smoke.ok ? 'passed' : 'failed'} (${smoke.checked - smoke.failed}/${smoke.checked} ok in ${smoke.durationMs}ms).\n`,
  )
  return smoke.ok ? 0 : 1
}

function runCatalogCheckDocsMode(root: string, json: boolean): number {
  const errors = verifyCatalogIntegrity(root)
  if (json) {
    process.stdout.write(
      `${JSON.stringify({ ok: errors.length === 0, errors }, null, 2)}\n`,
    )
  } else if (errors.length === 0) {
    process.stdout.write('Script catalog and AGENTS.md are in sync.\n')
  } else {
    for (const err of errors) {
      process.stderr.write(`✗ ${err}\n`)
    }
  }
  return errors.length === 0 ? 0 : 1
}

function runCatalogRecipeMode(
  recipeId: string,
  root: string,
  dryRun: boolean,
  json: boolean,
): number {
  let report: RecipeRunReport
  try {
    report = runScriptRecipe(recipeId, { root, dryRun, json })
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (json) {
      process.stdout.write(
        `${JSON.stringify({ ok: false, recipeId, dryRun, errors: [message] }, null, 2)}\n`,
      )
      return 1
    }
    throw error
  }
  if (json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
    return report.ok ? 0 : 1
  }
  process.stdout.write(
    `Recipe [${report.recipeId}] ${report.title} (${report.dryRun ? 'dry-run' : report.ok ? 'passed' : 'failed'}):\n`,
  )
  for (const step of report.steps) {
    const marker = step.dryRun ? '[dry-run]' : step.ok ? '[ok]' : '[fail]'
    process.stdout.write(
      `  ${step.index}. ${marker} ${step.command}  # ${step.note}\n`,
    )
  }
  for (const err of report.errors) {
    process.stderr.write(`✗ ${err}\n`)
  }
  return report.ok ? 0 : 1
}

async function main(): Promise<number> {
  const args = process.argv.slice(2).filter(arg => arg !== '--')
  const { values } = parseArgs({
    args,
    options: {
      all: { type: 'boolean', default: false },
      find: { type: 'string' },
      run: { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      category: { type: 'string' },
      json: { type: 'boolean', default: false },
      check: { type: 'boolean', default: false },
      'sync-docs': { type: 'boolean', default: false },
      'check-docs': { type: 'boolean', default: false },
      root: { type: 'string' },
    },
    strict: true,
    allowPositionals: false,
  })
  const root = values.root ? path.resolve(values.root) : REPO_ROOT

  if (values['sync-docs']) {
    const { agentsPath, catalogPath } = syncCatalogDocs(root)
    const msg = values.json
      ? `${JSON.stringify({ ok: true, synced: [agentsPath, catalogPath] }, null, 2)}\n`
      : 'Synced script catalog to AGENTS.md and .config/scripts-catalog.md.\n'
    process.stdout.write(msg)
    return 0
  }
  if (values['check-docs']) {
    return runCatalogCheckDocsMode(root, values.json)
  }
  if (values.check) {
    return runCatalogCheckMode(root, values.json)
  }
  if (values.run !== undefined) {
    return runCatalogRecipeMode(
      values.run,
      root,
      values['dry-run'],
      values.json,
    )
  }

  const report = buildScriptCatalog(root)
  let entries =
    !values.all && values.find === undefined && !values.category
      ? report.entries.filter(e => e.source === 'package.json')
      : report.entries
  if (values.category) {
    const wanted = values.category.toLowerCase()
    entries = entries.filter(e => e.category === wanted)
  }
  if (values.find !== undefined) {
    const recipes = loadScriptRecipes(root)
    return renderFindOutput(
      values.find,
      entries,
      recipes,
      report.schemaVersion,
      values.json,
    )
  }
  if (values.json) {
    process.stdout.write(
      `${JSON.stringify({ ...report, count: entries.length, entries }, null, 2)}\n`,
    )
    return 0
  }
  const header = values.all
    ? `Aiah Script Catalog (${entries.length} scripts: ${report.packageScriptCount} npm, ${report.standaloneScriptCount} standalone)`
    : `Aiah npm Scripts (${entries.length} npm scripts; pass --all to include ${report.standaloneScriptCount} standalone runnable scripts)`
  process.stdout.write(formatTextCatalog(entries, header))
  return 0
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
