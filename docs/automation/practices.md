# Automation practices

Aiah automation must work without an agent deciding which command to run next. A script discovers its supported inputs, checks the local state, performs bounded work, verifies the result, and reports a specific repair when it cannot continue. Public entrypoints support machine-readable output and return a nonzero exit code for an incomplete result.

Use deterministic code before asking a model. Formatting, linting, type checks, dependency checks, path checks, cache capacity, model availability, and cleanup have exact answers. Model calls are appropriate for bounded semantic work such as summarizing text or choosing among validated lockstep changes. The caller validates every model result before applying it.

Hooks protect commands through deterministic parsing and policy checks. A hook must not start Aiah to decide whether a command is allowed. Model-backed repair remains an explicit command after an ordinary checker has produced a bounded diagnostic.

The [Gemma preparation action](../../../.github/actions/prepare-gemma/action.yml)
owns model download and readiness in GitHub Actions. It assembles the pinned
GGUF and starts a job-scoped loopback server for inference.

Tests use temporary homes for spawned tools. Python setup and conformance share downloaded packages and Python installations under `.cache/python/`. The shared Python helper owns the version, dependency arguments, and isolated environment. It imports the cache root from `scripts/paths/python-cache.mts` and sets these paths after clearing personal cache overrides. Both commands disable project discovery so their working directories cannot change the selected Python project. Conformance still writes test files, reports, and home configuration inside its temporary staging directory. Clearing the shared cache requires running `pnpm run setup:e2e --conformance` again to warm it. Package validation creates a temporary consumer and uses `npm pack`, which avoids a dependency on Corepack's pnpm shim.

## Verify prepared Python caches

Run setup once, then require the conformance runner to resolve Python dependencies offline:

```sh
pnpm run setup:e2e --conformance
UV_OFFLINE=1 pnpm run test:conformance
```

The offline setting applies to `uv`. The conformance tests still contact the local shim server. A missing cached dependency must fail instead of downloading during this check.

The verified run reported 5 passing cases, 75 expected failures, and no unexpected failures. Expected failures describe unsupported upstream behavior. They are separate from dependency preparation and do not count as passing cases.

## Automation boundaries

| Entrypoint                               | Deterministic responsibility                                                              | Model use                                              |
| ---------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| Package preparation                      | Install locked dependencies and use the checked-in project tooling.                       | None.                                                  |
| Hooks, lint, formatting, and type checks | Parse inputs and enforce declared rules.                                                  | None for pass or fail decisions.                       |
| `setup:e2e --conformance`                | Prepare the pinned upstream files and shared Python dependencies.                         | None.                                                  |
| `setup:e2e --check`                      | Check the pinned upstream checkout and verify Python dependencies offline.                | None.                                                  |
| Gemma preparation action                 | Assemble the pinned GGUF and wait for server readiness.                                   | Inference starts after readiness.                      |
| Packed-package checks                    | Build and install the package in an isolated consumer, then exercise its exports.         | Deterministic providers.                               |
| Lockstep assistance                      | Validate evidence, restrict edits, construct patches, and reject invalid proposals.       | Bounded proposal generation.                           |
| Conversation comparisons                 | Alternate retained and replay sessions with identical history and validate each response. | Live generation, with failures retained in the report. |

Vowen manages shared repository commands and quality configuration. Project-specific workflows remain in this repository.
