# Local AI in automation

Aiah can run model tasks without a cloud API key when a local backend and its
model are available. The default is a loopback `llama-server`. Apple
Foundation Models and Windows Phi Silica are also supported.
Use `aiah backends` to see what the current machine can run.

```sh
printf '%s\n' 'Summarize this change.' | aiah summarize --timeout 60000
```

The CLI reads a task from standard input and writes a structured result. Give
unattended tasks an explicit timeout and handle the unavailable-backend result
as a clean skip or use a documented local fallback. Aiah does not send prompts
to a hosted service or require provider API keys.

## Provisioning

Use the pinned on-disk Qwen3.5-4B `Q6_K` model with a loopback `llama-server`. The
[model preparation action](../.github/actions/prepare-gemma/action.yml)
downloads the pinned GGUF and starts a job-scoped server. The [runtime guide](smolmaxxing.md)
covers image selection, parallel downloads, and model caching.

## CI checks

Repository validation is managed by Pulk. Run `pnpm run check` for the
configured format, lint, typecheck, test, and build steps. Keep model inference
as a separate job from ordinary checks so backend availability does not hide a
code or test failure.

Measure a model/backend combination with `pnpm run bench`. Treat the result as
specific to the model, prompt, runtime, and hardware tested. A passing local
benchmark does not guarantee the same backend is available on every CI runner.

## Run local models in GitHub Actions

Use `./.github/actions/prepare-gemma` with `serve: 'true'`. Pass its `endpoint`
output to the next step or set `AIAH_LLAMA_URL` to the same URL without the
`/v1` suffix. The [Pullfrog workflow](../.github/workflows/pullfrog.yml) shows
how to start `aiah serve` against that endpoint. See the [`/aiah` bot guide](aiah-bot.md)
for interactive PR/issue replies, exact command grammar, config schema, and isolated check execution.

Select `runtime: metal` to use the prebuilt guest for inference. The same
GHCR package supplies its host tokenizer. Focused Pullfrog reviews and
automation reviews select metal by default, as does supervised repair with
standalone OpenCode v2. Manual runs can select either
runtime. An explicit automation server image selects `llama-server` on scheduled and PR runs. The job exposes a loopback endpoint
and cleans up the processes, model mount, and temporary credentials on exit.
See [Bare-metal boot](gemma-boot.md) for local setup and verification.

## Set up the PR, Release, and Check bots

Run `pnpm run setup:actions --workflow OWNER/REPO --bots` to walk through
creating three private GitHub Apps, installing each on the selected repository,
and saving their separate credentials. Add `--preview` to inspect the steps.
For 100% codified OpenCode `browse` + `gh` automation per role, run
`node scripts/bot/pr.mts`, `node scripts/bot/release.mts`, or
`node scripts/bot/check.mts` (defaults to `--dry-run`; pass `--apply` to
register, install exclusively on the target repository, generate and verify a
key, wire the variable/secret, and remove the local PEM).
Use the numeric App ID as a repository variable and its PEM as a repository
secret. GitHub supplies Metadata read for all three installations.

For the GitHub App name, use `@<user>/pr-bot`, `@<user>/release-bot`, and
`@<user>/check-bot`.
For example, `@jdalton/pr-bot` appears in the App settings and GitHub uses
`jdalton-pr-bot` in the App URL. Choose globally unique names within GitHub’s
34-character limit. Use the repository URL as the homepage, disable webhooks,
and choose **Only on this account**. During installation, select **Only select
repositories** and choose the repository that runs the workflow.
[GitHub App registration guide](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/registering-a-github-app)

Use Pulk’s `setting-up-private-github-apps/scripts/prepare-badge.mts`
with `--owner OWNER --out bot-avatar.png`. It resolves the GitHub avatar and
renders the shared robot SVG at 112 px on a 200 px badge with a 6 px white
silhouette contour. The contour sits 8 px from the right and 4 px from the
top or bottom. The generator selects the quieter corner by measuring detail
and contrast under the silhouette, preferring the bottom on a tie. Use the
printed background color and check the circular preview at 32 px.

In each App’s **General → Display information**, upload the generated PNG,
choose **Set new avatar**, and enter the printed hex value in **Badge
background color**.
[GitHub badge guide](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/creating-a-custom-badge-for-your-github-app)

| Bot     | App ID variable         | Private key secret           | Repository permissions                        |
| ------- | ----------------------- | ---------------------------- | --------------------------------------------- |
| PR      | AIAH_PR_BOT_APP_ID      | AIAH_PR_BOT_PRIVATE_KEY      | Contents write, Pull requests write           |
| Release | AIAH_RELEASE_BOT_APP_ID | AIAH_RELEASE_BOT_PRIVATE_KEY | Contents write                                |
| Check   | AIAH_CHECK_BOT_APP_ID   | AIAH_CHECK_BOT_PRIVATE_KEY   | Administration read-only, Variables read-only |

The Check bot holds zero write permissions and replaces any static PAT for
pre-flight verification: ship and automation workflows mint a short-lived token
from `AIAH_CHECK_BOT_APP_ID` / `AIAH_CHECK_BOT_PRIVATE_KEY` requesting only
`permission-administration: read` and `permission-actions-variables: read` to
verify repository rulesets or branch protection, native auto-merge settings,
and the live `AIAH_SHIP_ENABLED` stop switch before any write bot acts.

The Monday dependency review publishes its tested patch as an artifact. With
the PR bot configured, a separate job opens a pull request from that patch.
Run **Aiah automation review** manually on the default branch to exercise the
same flow. The Release bot publishes a GitHub release after a `v*` tag passes
release checks. Configure it before pushing a release tag. Each delivery job
mints a short-lived token for the current repository.

### Verify a weekly maintenance run locally

From the Aiah checkout, run `node scripts/update/check-brace-expansion.mts VERSION`
to test an unpatched candidate in an isolated package. Weekly discovery includes
eligible patched candidates in the review and holds their manifest changes
for patch maintenance. Run `pnpm install --frozen-lockfile`, `pnpm run check`,
and `node scripts/check/snapshot-files.mts` after refreshing a patch.
