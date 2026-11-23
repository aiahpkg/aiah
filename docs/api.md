# API Reference

The package exports a browser entrypoint, a Node entrypoint, and a benchmark subpath. The package export map in [`package.json`](../package.json) identifies their declarations. The browser entrypoint is `@jdalton/aiah`; Node-only tasks, CLI functions, setup, and server integration are available from `@jdalton/aiah/node`.

## Main model API

The main entrypoint exports model factories, task helpers, backend selection, and control-token utilities from [`src/index.mts`](../src/index.mts).

| Export                                                                      | Declaration                                                          |
| --------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `createAiahModel`                                                           | [Model construction and options](../src/model.mts)                   |
| `createBuiltinModel`                                                        | [Browser built-in model factory](../src/model.mts)                   |
| `probeBackendAvailability`                                                  | [Backend availability result](../src/availability.mts)               |
| `createBackend`, `selectBackend`, `backendNames`, `defaultProbeOrder`       | [Backend registry](../src/backends/registry.mts)                     |
| `createChromeBuiltinBackend`                                                | [Chrome built-in backend](../src/backends/chrome-builtin.mts)        |
| `createAppleFmBackend`                                                      | [Apple Foundation Models backend](../src/backends/apple-fm.mts)      |
| `createLlamaServerBackend`                                                  | [llama-server backend](../src/backends/llama-server.mts)             |
| `createSimulatorBackend`                                                    | [Simulator backend](../src/backends/simulator.mts)                   |
| `createWindowsPhiSilicaBackend`                                             | [Windows Phi Silica backend](../src/backends/windows-phi-silica.mts) |
| `classifyDependencyChange`, `classifyReleaseBump`, `dedupeDependencies`     | [Dependency task implementations](../src/tasks/classify-deps.mts)    |
| `assessHoistSafety`, `decideHoistVerdict`                                   | [Hoist task](../src/tasks/hoist.mts)                                 |
| `assessSecurityFix`, `decideSecurityFix`                                    | [Security-fix task](../src/tasks/security-fix.mts)                   |
| `generateCodePatch`                                                         | [Patch task](../src/tasks/patch.mts)                                 |
| `reasonAboutLockfile`, `analyzeLockstep`                                    | [Lockfile and lockstep tasks](../src/tasks/lockfile.mts)             |
| `summarizeText`, `triageAlerts`, `suggestCommitMessage`                     | [Text and finding tasks](../src/tasks/summarize.mts)                 |
| `createConversation`, `createBuiltinConversation`, `createAiahConversation` | [Conversation entrypoints](../src/conversation/create.mts)           |
| `CONTROL_TOKENS`, `formatControlTokens`, `parseControlTokens`               | [Control-token protocol](../src/control-tokens.mts)                  |

Function signatures, option fields, return types, and validation rules are documented in the linked declarations. The browser entrypoint does not export Node built-ins.

## Node API

The Node subpath exports task and prompt helpers, backend interfaces, CLI execution, Chrome setup, and conversation lifecycle helpers from [`src/node.mts`](../src/node.mts).

| Export group                                                        | Source                                                                                      |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `runCli`, `runBatchEntries`, `parseBatchManifest`                   | [CLI runtime](../src/cli/run.mts) and [batch parser](../src/cli/batch.mts)                  |
| `setupChromeBuiltin`                                                | [Chrome setup](../src/backends/chrome/setup.mts)                                            |
| `withAiahModel`                                                     | [Model lifecycle](../src/lifecycle.mts)                                                     |
| `createMockModel`, `createMockSession`, `LanguageModelSimulator`    | [Explicit simulators](../src/mock.mts) and [simulator implementation](../src/simulator.mts) |
| `createKevClient`, `assertKevLoopbackUrl`                           | [KEV client](../src/kev/client.mts)                                                         |
| `analyzeLockstep`, `parseLockstepInput`, `validateLockstepAnalysis` | [Lockstep operations](../src/tasks/lockstep.mts)                                            |

The same `src/node.mts` declaration lists Node-only option and result types. The package's [`types/`](../types/) directory provides the published API contract and helpers for consumers that need standalone type imports.

## Benchmark API

The `@jdalton/aiah/bench` subpath exports `allScenarios`, `runEval`, `formatReport`, and the `EvalRunOptions`, `EvalReport`, `Scenario`, and `ScenarioResult` types. See [`src/bench/index.mts`](../src/bench/index.mts) for the signatures. Evaluation can use the simulator or a supplied model; report evidence identifies whether results came from a real backend, simulator, or unverified source. A scenario that throws is recorded as a failure and evaluation continues. Cancellation ends the run. For scenarios with verified retries, `verification` reports whether the first attempt passed and which attempt was accepted. The lint-repair benchmark compares syntax trees to preserve behavior outside the diagnosed fixes.

## Runtime behavior and related references

- See the [command reference](./commands.md) for the CLI command set, input forms, and exit codes.
- See the [service reference](./service.md) for loopback HTTP routes and client compatibility.
- See the [keyless CI guide](./keyless-ci-ai.md) for backend provisioning and unattended use.

### Strict JSON with local Gemma

With Gemma 4 E2B served by llama.cpp, pass a JSON Schema as
`responseConstraint` to `promptStructured`. Use `required` for mandatory
fields, `additionalProperties: false` for fixed objects, and an `enum` for
a single-choice field. Aiah requests schema-constrained decoding, asks for
one JSON value without Markdown fences, and parses the complete reply.
Use the task's `schema.parse` to validate the result before acting on it.
