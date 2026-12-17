# API Reference

The `@aiah/core` package exports the runtime-agnostic entrypoint (`.`) and the benchmark subpath (`./bench`). Platform-specific packages build on top of `@aiah/core`: `@aiah/node` provides Node-only CLI, Kev decision client, and native backend helpers, and `@aiah/browser` provides the browser-safe bundle. The package export map in [`package.json`](../package.json) identifies the core declarations.

For local Qwen3.5-4B (`Q6_K`), use `createAiahModel({ backend: 'llama-server' })` or `createAiahConversation({ backend: 'llama-server' })` with a running loopback server. See the [local model setup instructions](../README.md#install).

Custom session adapters can declare `streamChunkMode: 'delta'` for new text
or `streamChunkMode: 'snapshot'` for the full response so far. Sessions that
omit the field keep the existing automatic detection.

## Main model API

The main entrypoint exports model factories, task helpers, backend selection, and control-token utilities from [`src/index.mts`](../src/index.mts).

| Export                                                                                                         | Declaration                                                           |
| -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `createAiahModel`                                                                                              | [Model construction and options](../src/model/index.mts)              |
| `probeBackendAvailability`                                                                                     | [Backend availability result](../src/availability.mts)                |
| `createBackend`, `selectBackend`, `backendNames`, `defaultProbeOrder`                                          | [Backend registry](../src/backends/registry.mts)                      |
| `createAppleFmBackend`                                                                                         | [Apple Foundation Models backend](../src/backends/apple-fm/index.mts) |
| `createLlamaServerBackend`                                                                                     | [llama-server backend](../src/backends/llama-server.mts)              |
| `createSimulatorBackend`                                                                                       | [Simulator backend](../src/backends/simulator.mts)                    |
| `createWindowsPhiSilicaBackend`                                                                                | [Windows Phi Silica backend](../src/backends/windows-phi-silica.mts)  |
| `classifyDependencyChange`, `classifyReleaseBump`, `dedupeDependencies`                                        | [Dependency task implementations](../src/tasks/classify/deps.mts)     |
| `assessHoistSafety`, `decideHoistVerdict`                                                                      | [Hoist task](../src/tasks/hoist.mts)                                  |
| `assessSecurityFix`, `decideSecurityFix`                                                                       | [Security-fix task](../src/tasks/security-fix.mts)                    |
| `generateCodePatch`                                                                                            | [Patch task](../src/tasks/patch.mts)                                  |
| `reasonAboutLockfile`, `analyzeLockstep`                                                                       | [Lockfile and lockstep tasks](../src/tasks/lockfile.mts)              |
| `summarizeText`, `triageAlerts`, `suggestCommitMessage`                                                        | [Text and finding tasks](../src/tasks/summarize.mts)                  |
| `createConversation`, `createAiahConversation`                                                                 | [Conversation entrypoints](../src/conversation/create.mts)            |
| `CONTROL_TOKENS`, `formatControlTokens`, `parseControlTokens`                                                  | [Control-token protocol](../src/control-tokens.mts)                   |
| `parseProofHeader`, `formatProofHeader`, `formatProofBadge`, `formatProofCommentBadge`, `readProofFromHeaders` | [Proof-of-Inference receipts](../src/proof.mts)                       |

Function signatures, option fields, return types, and validation rules are documented in the linked declarations. The browser entrypoint does not export Node built-ins.

## Node API

The Node subpath exports task and prompt helpers, backend interfaces, CLI execution, and conversation lifecycle helpers from [`src/node.mts`](../src/node.mts).

| Export group                                                                                                              | Source                                                                                      |
| ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `runCli`, `runBatchEntries`, `parseBatchManifest`                                                                         | [CLI runtime](../src/cli/run.mts) and [batch parser](../src/cli/batch.mts)                  |
| `withAiahModel`                                                                                                           | [Model lifecycle](../src/lifecycle.mts)                                                     |
| `createMockModel`, `createMockSession`, `LanguageModelSimulator`                                                          | [Explicit simulators](../src/mock.mts) and [simulator implementation](../src/simulator.mts) |
| `createKevClient`, `assertKevLoopbackUrl`                                                                                 | [KEV client](../src/kev.mts)                                                                |
| `analyzeLockstep`, `parseLockstepInput`, `validateLockstepAnalysis`                                                       | [Lockstep operations](../src/tasks/lockstep.mts)                                            |
| `computeInferenceReceipt`, `verifyInferenceReceipt`, `verifyProofHeader`, `verifyProofPayload`, `verifyReceiptTranscript` | [Offline proof verification](../src/proof-verify.mts)                                       |

The same `src/node.mts` declaration lists Node-only option and result types. The package's [`src/types.mts`](../src/types.mts) module provides the shared public API contract and helpers for consumers that need standalone type imports.

## Benchmark API

The `@aiah/core/bench` subpath exports `allScenarios`, `runEval`, `formatReport`, and the `EvalRunOptions`, `EvalReport`, `Scenario`, and `ScenarioResult` types. See [`src/bench/index.mts`](../src/bench/index.mts) for the signatures. Evaluation can use the simulator or a supplied model; report evidence identifies whether results came from a real backend, simulator, or unverified source. A scenario that throws is recorded as a failure and evaluation continues. Cancellation ends the run. For scenarios with verified retries, `verification` reports whether the first attempt passed and which attempt was accepted. The lint-repair benchmark compares syntax trees to preserve behavior outside the diagnosed fixes.

## Browser WebGPU streaming (`@aiah/browser`)

`@aiah/browser` builds on `@aiah/core` and adds `createWebGpuBackend`, `loadWebGpuModel`, `createWebGpuSession`, `createGgufTokenizer`, `formatChatMessages`, `probeWebGpuAvailability`, `ChunkedModelReader`, `createOpfsChunkStore`, `parseGgufHeader`, `extractModelConfig`, `planModelChunks`, `planTensorBuffers`, and WGSL compute shader builders (`buildQ6_KMatvecShader`, `buildQ8_0MatvecShader`, `buildSwiGluShader`, `buildConv1dSiluShader`, `buildDeltaNetShader`, `buildRmsNormShader`, `buildRopeShader`, `buildAttentionShader`, `buildResidualAddShader`, `buildArgmaxShader`, plus tree-shakeable Gemma 4 `buildQ4_0MatvecShader` and `buildGeGluShader`). Models stream in bounded chunks (`32 MiB` default, up to `256 MiB`) via HTTP `Range` requests or pre-split shards, verify optional SHA-256 digests, cache chunks in OPFS, slice large tensors to fit `maxStorageBufferBindingSize`, enforce bounded thinking (`DEFAULT_WEBGPU_REASONING_BUDGET = 256`), and run an autoregressive prefill/decode loop with the embedded GGUF GPT-2 BPE (or SentencePiece) tokenizer.

## Runtime behavior and related references

- See the [command reference](./commands.md) for the CLI command set, input forms, and exit codes.
- See the [service reference](./service.md) for loopback HTTP routes and client compatibility.
- See the [keyless CI guide](./keyless-ci-ai.md) for backend provisioning and unattended use.

### Strict JSON with local Qwen3.5-4B

With Qwen3.5-4B `Q6_K` served by llama.cpp (`--reasoning-budget 256`), pass a JSON Schema as
`responseConstraint` to `promptStructured`. Use `required` for mandatory
fields, `additionalProperties: false` for fixed objects, and an `enum` for
a single-choice field. Aiah requests schema-constrained decoding, asks for
one JSON value without Markdown fences, and parses the complete reply.
Use the task's `schema.parse` to validate the result before acting on it.
