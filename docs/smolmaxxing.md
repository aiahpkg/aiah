# Smolmaxxing runtime prebake

Build Aiah's full Linux x64 runtime from the [Hyperion patch and Aiah overlays](../patches/smolmaxxing/README.md). The same shell script builds and tests the binary on GitHub-hosted runners, Depot runners, and other Ubuntu 24.04 x64 CI machines.

## Run the recipe

From a normal Git checkout with submodule metadata, run:

```sh
scripts/prebake/smolmaxxing.sh prebake
```

The output folder must be new. Install Bash, Git (with partial clone), GCC/G++, CMake, Ninja, GNU binutils and coreutils, llama.cpp dev libs, `curl`, and Python 3. Use a 2-core worker with disk room for the compiler and model, plus network access to the pinned sources. To reuse a local model, set `AIAH_TEST_GGUF` to the verified Qwen3.5-4B `Q6_K` GGUF (`scripts/smolmaxxing/model.pin`).

The script strips `llama-server`, deletes temp build files, runs a live JSON test, and writes the binary, licenses, source commits, and `SHA256SUMS` to the output folder. The test GGUF stays separate. After downloading an artifact, run `sha256sum -c SHA256SUMS` and `chmod +x llama-server`.

| Provider                    | How to run it                                                                                                                                                                                               |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GitHub Actions              | The [workflow](../.github/workflows/smolmaxxing-prebake.yml) runs on `ubuntu-24.04` and uploads the output.                                                                                                 |
| Depot GitHub Actions runner | Connect Depot and set repo variable `AIAH_RUNTIME_RUNNER=depot-ubuntu-24.04`. The same workflow runs on Depot's 2-core x64 runner. [Depot runner types](https://depot.dev/docs/github-actions/runner-types) |
| Other Linux CI              | Run the shell command above and upload the output folder with your CI's artifact store. No GitHub token or Actions env vars needed.                                                                         |

The GitHub workflow runs on `main` only when build inputs change: pinned runtime, patches, licenses, container recipe, or `scripts/smolmaxxing/model.pin`. Other pushes and PRs use pinned artifacts. A tiny pre-job compares the old and new push tips so unchanged inputs skip the build even after a squash or force-push. If it cannot find the old tip, the build stays off. Dispatch the workflow manually on `main` when a build script changes or an image is missing.

The build handoff artifact stays for 3 days. If it expires before a retry, run a full rebuild.

## Reclaim disk space quickly

On a **disposable Linux worker**, you can run `scripts/prebake/reclaim-linux.sh --disposable-runner` before building. It deletes unused Android and .NET SDKs (Android NDK first) within an ~8-second budget. Set `AIAH_PREBAKE_MIN_FREE_GIB` if a job needs more free disk; it will try more SDK folders up to a 25-second cap and print the `df` change. GitHub-hosted workflows run this automatically. On disposable third-party runners, set `AIAH_PREBAKE_EPHEMERAL=true`. Persistent or shared machines only clean up their own temp dirs.

## Review an upstream update

Normal checkouts leave `upstream/smolmaxxing` empty. The helper does a shallow, blob-filtered checkout of `patches/` (plus root files via Git cone mode) when needed. The sparse pin row is `smolmaxxing-runtime-pin` in [the lockstep manifest](../.config/lockstep.json).

```sh
scripts/smolmaxxing/runtime.sh status
scripts/smolmaxxing/runtime.sh review
```

`status` checks the pin against upstream `main` without checking out the submodule. `review` fetches upstream `main` and shows the `patches/` diff. To bump the runtime pins, start from a commit with your current overlays and run:

```sh
scripts/smolmaxxing/update.sh ../aiah-runtime-update
```

The updater picks GitHub's latest tag for each repo, then falls back to releases, then the default branch commit. The pin records both full SHAs and UTC commit timestamps. Use `--smol-ref REF` to pick a specific Hyperion commit. It creates a detached worktree, pins both commits, rebuilds the combined patch and includes, checks determinism, and test-applies them to clean sources. If hunks conflict, fix them in the candidate worktree, then run `runtime.sh generate` and `runtime.sh check`. Run the prebake before committing on a branch. The `llama-server` API conformance pin updates on its own schedule.

Run `scripts/smolmaxxing/runtime.sh prepare NEW_DIRECTORY` to inspect patched code. Rebase or drop old local hunks, then commit the gitlink, overlays, generated patch, and licenses together. Recheck model accuracy and peak RAM before shipping a new pin.

## The aiah-llama container

`ghcr.io/aiahpkg/aiah-llama` ships the Linux x64 `llama-server` built from Aiah's patched llama.cpp. Pulling without a tag fetches `:latest` with the loader, shared libs, CA certs, and licenses. The prepare action downloads the model in parallel and mounts it read-only. A model-only bump can reuse the pinned runtime after checking its fingerprint and running a live test.

## Start a short-lived automation job

On Linux x64, check out Aiah. For a private image, grant `packages: read` and pass `token`. Public images need no token. The action uses the digest in `images.pin` unless you pass `image`.

```yaml
- id: gemma
  uses: ./.github/actions/prepare-gemma
  with:
    token: ${{ github.token }} # Omit for a public image.
    serve: 'true'
```

The action checks local disk for the verified GGUF while pulling the server image. On a fresh runner, it fetches the model in pinned 32 MiB ranges with up to 16 parallel requests. Every range is verified for `Content-Range`, byte count, and SHA-256 before the file is saved. Local or restored files check the whole-file SHA-256. Remote Actions cache for the full 3.53 GB (`3.28 GiB`) GGUF (`cache: 'true'`, key `aiah-gguf-v1-<digest>`) is blocked on `github-hosted` and `depot.dev` runners to save cache quota (override with `AIAH_ALLOW_HOSTED_GGUF_CACHE=true`), when cache tokens are missing, or when free disk is under 6 GiB. Keep `cache: 'false'` (default) or use `AIAH_MODEL_CACHE_DIR` on self-hosted runners.

Network errors, disconnects, and cut-off replies retry up to 3 times. The downloader respects bounded `Retry-After` headers or uses short backoff with jitter. Bad ranges, hash mismatches, and disk errors stop right away with no retry. Network calls time out at 20s. On error, queued work cancels, active workers drain (up to one 20s timeout), and child processes are killed and reaped.

With `serve: 'true'`, the action starts one container, mounts the GGUF read-only, and waits until it is healthy. Pass `${{ steps.gemma.outputs.endpoint }}` as the OpenAI base URL to later steps. All calls share one loaded model, and the container stops at job teardown. Omit `serve` for file-only setup and read `${{ steps.gemma.outputs.model }}`.

Other repos can use [`aiahpkg/setup-gemma`](https://github.com/aiahpkg/setup-gemma) or `aiahpkg/aiah/.github/actions/prepare-gemma@<commit>`.

The automation review workflow checks for real work before logging in to GHCR or downloading the model. Weekly and manual runs use Taze to apply patch updates in a temp tree, let `aiah weekly-update` review them, install the updated lockfile, and run the Vitiate fuzzer before publishing a patch. PR runs review added lines in changed Markdown, MDX, reStructuredText, and text files, skipping deletes and empty diffs. Batches share one server and write suggestions to the job summary.

Cold-download logs print each range's bytes, retries, time to first byte, and transfer/verify time. Server startup logs container-to-health time next to llama.cpp's model-loaded timestamp.

## Backlog
