# Smolmaxxing runtime prebake

Build Aiah’s complete Linux x64 runtime from the [Hyperion patch and Aiah overlays](../patches/smolmaxxing/README.md). The same shell recipe builds and verifies the artifact on GitHub-hosted runners, Depot GitHub Actions runners, and other Ubuntu 24.04 x64 CI workers.

## Run the recipe

From a normal Git checkout with submodule metadata, run:

```sh
scripts/prebake/smolmaxxing.sh prebake
```

The output directory must be new. Install Bash, Git with partial-clone support, GCC/G++, CMake, Ninja, GNU binutils and coreutils, the development libraries required by llama.cpp, curl and Python 3. Use a worker with two cores, room for the compiler and model, and network access to the pinned sources. To reuse a downloaded test model, set `AIAH_TEST_GGUF` to the verified Qwen3.5-4B `Q6_K` GGUF (`scripts/smolmaxxing/model.pin`).

The recipe strips the server, removes its temporary build tree, runs a live JSON test and writes the binary, Aiah and upstream licenses, source revisions and SHA256 checksums to the output directory. The test GGUF is separate. Once an artifact has been downloaded, run `sha256sum -c SHA256SUMS` inside its directory and restore the executable bit with `chmod +x llama-server`.

| Provider                    | How to run it                                                                                                                                                                                                                                     |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GitHub Actions              | The [workflow](../.github/workflows/smolmaxxing-prebake.yml) uses `ubuntu-24.04` by default and uploads the output.                                                                                                                               |
| Depot GitHub Actions runner | Connect Depot to the repository and set the Actions repository variable `AIAH_RUNTIME_RUNNER=depot-ubuntu-24.04`. The same workflow runs on Depot’s two-core x64 runner. [Depot runner types](https://depot.dev/docs/github-actions/runner-types) |
| Other Linux CI              | Invoke the shell command above and publish the resulting directory with the provider’s artifact storage. The recipe runs without GitHub tokens or Actions environment variables.                                                                  |

The GitHub workflow runs on `main` when published inputs change. This includes
the pinned runtime, patches, licenses, container recipe, and model pin
(`scripts/smolmaxxing/model.pin`). Other pushes and pull requests use pinned artifacts and regular CI
checks. Before allocating the build runner, a small job compares the exact
previous and new push tips. It skips unchanged inputs even after a squash or
force-push. If it cannot recover the previous tip, the build remains off.
Use a manual dispatch from the default branch when a build helper
changes the output or when recovering a missing image.

The workflow retains its build handoff artifact for three days. Dispatch a
full rebuild if an expired artifact prevents retrying a downstream job.

## Reclaim disk space quickly

On a **disposable Linux worker**, optionally run `scripts/prebake/reclaim-linux.sh --disposable-runner` before building. It unlinks named Android and .NET SDK files and prioritizes the Android NDK. The default deletion budget is roughly eight seconds. A job requiring a particular amount of free disk can set `AIAH_PREBAKE_MIN_FREE_GIB`. If free space is still below that target, the helper tries remaining SDK directories within the original 25-second total budget. It reports the actual change in free disk using `df`. The GitHub-hosted workflow does this automatically. For an equivalent disposable third-party runner, set `AIAH_PREBAKE_EPHEMERAL=true`. Persistent and shared hosts use only the recipe’s cleanup of its own temporary paths.

## Review an upstream update

An ordinary checkout leaves `upstream/smolmaxxing` uninitialized. The helper initializes a shallow, blob-filtered checkout of `patches/` when needed. Git cone mode also includes root files. The sparse version-pin row is `smolmaxxing-runtime-pin` in [the lockstep manifest](../.config/lockstep.json).

```sh
scripts/smolmaxxing/runtime.sh status
scripts/smolmaxxing/runtime.sh review
```

Status compares the indexed pin with upstream main without initializing the submodule. Review fetches upstream main and shows its patch-directory diff. To update the runtime pins, start from a commit containing your current overlays and run:

```sh
scripts/smolmaxxing/update.sh ../aiah-runtime-update
```

The updater uses GitHub’s latest listed tag for each repository. If no tags are listed, it checks published releases, then falls back to the default branch’s exact commit. The runtime pin records both full commit SHAs and their UTC committer timestamps. Use `--smol-ref REF` to override Hyperion’s revision. It creates a detached candidate worktree, pins both commits, regenerates the combined patch and includes, checks reproducibility, and tests applying them to clean sources. If upstream changes conflict, inspect the reported hunks in the candidate, adjust the integration, then rerun `runtime.sh generate` and `runtime.sh check`. Run the prebake before committing the candidate on a branch. The separate llama-server API conformance pin follows its own upgrade cycle.

Use `scripts/smolmaxxing/runtime.sh prepare NEW_DIRECTORY` to inspect the patched sources. Rebase or retire local overlay hunks as needed and commit the reviewed gitlink, overlays, generated patch and license notices together. Recheck model accuracy and peak memory before promoting a new pin.

## The aiah-llama container

`ghcr.io/aiahpkg/aiah-llama` runs the Linux x64 `llama-server` executable
from Aiah’s patched llama.cpp. The untagged pull resolves to `:latest` and
contains the runtime, which includes the loader, shared libraries, CA
certificates, and license notices. The prepare action downloads the model
in parallel and mounts it read-only. A model-only update can reuse the pinned
runtime after checking its build fingerprint and testing inference.

## Start a short-lived automation job

On Linux x64, check out Aiah. For a private package, grant `packages: read` and pass the job token as shown below. Public packages only need anonymous pull access. The action uses the runtime digest in `images.pin`. Pass `image` to override it.

```yaml
- id: gemma
  uses: ./.github/actions/prepare-gemma
  with:
    token: ${{ github.token }} # Omit for a public image.
    serve: 'true'
```

The action checks local disk for the verified GGUF while preparing the server image. On a fresh runner it downloads the model in pinned 32 MiB ranges, with up to 16 requests active at once. Each range is checked against its expected `Content-Range`, byte count, and SHA-256 before the complete model is published. Existing local and restored files use the whole-file SHA-256. Remote Actions caching of the full 3.53 GB (`3.28 GiB`) GGUF (`cache: 'true'`, key `aiah-gguf-v1-<digest>`) is rejected on `github-hosted` and `depot.dev` runners (to protect bounded hosted cache quotas; override with `AIAH_ALLOW_HOSTED_GGUF_CACHE=true`), when cache runtime credentials are unavailable, or when fewer than 6 GiB of free disk space remain; prefer `cache: 'false'` (default) or a persistent `AIAH_MODEL_CACHE_DIR` on self-hosted runners.

Transient HTTP, connection, and truncated-response failures retry up to three attempts. The downloader honors a bounded `Retry-After` value when supplied; otherwise it uses short exponential backoff with jitter. Invalid ranges, digest mismatches, and local file errors stop the download without retrying. Network operations use a 20-second timeout. On failure, queued work is canceled, active workers are drained before returning, and the model-preparation subprocess group is terminated and reaped. A worker already blocked on network I/O can take up to one request timeout to drain.

With `serve: 'true'`, the action starts one container, mounts the verified model read-only, and waits for readiness. Pass `${{ steps.gemma.outputs.endpoint }}` as the OpenAI-compatible base URL to subsequent steps. Multiple requests share the loaded model. The action removes the container at job teardown. For file-only preparation omit `serve` and use `${{ steps.gemma.outputs.model }}`.

Jobs in another repository can use the standalone [`aiahpkg/setup-gemma`](https://github.com/aiahpkg/setup-gemma) action, or reference the in-repo action as `aiahpkg/aiah/.github/actions/prepare-gemma@<commit>`.

The automation review workflow discovers work before authenticating to GHCR or preparing Gemma. Weekly and manual runs use Taze to apply patch-level updates in the disposable checkout. Aiah’s weekly-update CLI reviews the candidates. CI installs the updated lockfile and runs the Vitiate fuzzer before publishing a patch for review. Pull requests review added lines in changed Markdown, MDX, reStructuredText, and text files. Deletions and empty diffs skip inference. Review batches share one server and write suggestions to the job summary.

Cold-download logs report each range's bytes, retry count, time to first byte, and remaining transfer and verification time. Server startup reports time from container launch to successful health check alongside llama.cpp's model-loaded log timestamp.

## Backlog
