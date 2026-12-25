# Local AI in automation

Aiah runs model tasks with no cloud API key whenever a local backend is ready. The default is a local `llama-server`. Apple Foundation Models and Windows Phi Silica also work. Run `aiah backends` to see what your machine can run.

```sh
printf '%s\n' 'Summarize this change.' | aiah summarize --timeout 60000
```

The CLI reads from stdin and prints structured JSON. Always set a timeout for unattended jobs. If no backend is ready, skip cleanly or use a documented local fallback. Aiah never sends prompts to a cloud service or asks for cloud API keys.

## Provisioning

Use the pinned Qwen3.5-4B `Q6_K` model on a local `llama-server`. The [model preparation action](../.github/actions/prepare-gemma/action.yml) downloads the pinned GGUF and starts a job-only server. See the [runtime guide](smolmaxxing.md) for image pins, parallel downloads, and caching.

## CI checks

Pulk manages repo checks. Run `pnpm run check` for format, lint, typecheck, test, and build. Keep AI jobs separate from normal CI checks so a missing backend never hides a real code bug.

Measure a model and backend with `pnpm run bench`. Scores apply only to that exact model, prompt, runtime, and hardware. A local pass does not mean every CI runner has the same backend.

## Run local models in GitHub Actions

Use `./.github/actions/prepare-gemma` with `serve: 'true'`. Pass its `endpoint` output to the next step, or set `AIAH_LLAMA_URL` without the `/v1` suffix. See [`.github/workflows/pullfrog.yml`](../.github/workflows/pullfrog.yml) for how `aiah serve` connects to it. See the [`/aiah` bot guide](aiah-bot.md) for PR/issue replies, command syntax, config schema, and isolated checks.

Set `runtime: metal` to run inference on our prebuilt bare-metal guest. The same GHCR image includes its host tokenizer. Focused Pullfrog reviews, automation reviews, and OpenCode v2 supervised repair use `metal` by default. Manual runs can pick either runtime. Setting an automation server image selects `llama-server` on scheduled and PR runs. The action exposes a local URL and cleans up processes, mounts, and temp tokens on exit. See [Bare-metal boot](gemma-boot.md) for local setup.

## Set up the PR, Release, and Check bots

Run `pnpm run setup:actions --workflow OWNER/REPO --bots` to create three private GitHub Apps, install each on one repo, and save their credentials. Add `--preview` to see the steps first. To automate each bot with OpenCode `browse` and `gh`, run `node scripts/bot/pr.mts`, `node scripts/bot/release.mts`, or `node scripts/bot/check.mts`. They default to `--dry-run`; pass `--apply` to create the app, install it on the target repo only, verify a new key, save the variable and secret, and delete the local PEM. Save the numeric App ID as a repo variable and the PEM as a repo secret. GitHub grants Metadata read to all three apps.

Name the apps `@<user>/pr-bot`, `@<user>/release-bot`, and `@<user>/check-bot` (for example, `@jdalton/pr-bot`, URL `jdalton-pr-bot`). Names must be globally unique and at most 34 chars. Use the repo URL as homepage, turn off webhooks, and choose **Only on this account**. During install, choose **Only select repositories** and pick the repo that runs the workflow. [GitHub App registration guide](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/registering-a-github-app)

Use Pulk's `setting-up-private-github-apps/scripts/prepare-badge.mts` with `--owner OWNER --out bot-avatar.png`. It fetches the GitHub avatar and draws the robot SVG at 112 px on a 200 px badge with a 6 px white outline, 8 px from the right and 4 px from the top or bottom. It picks the calmer corner (preferring the bottom on a tie). Check the printed hex color and the 32 px circle preview.

In each app's **General -> Display information**, upload the PNG under **Set new avatar** and paste the hex color into **Badge background color**. [GitHub badge guide](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/creating-a-custom-badge-for-your-github-app)

| Bot     | App ID variable         | Private key secret           | Repository permissions                        |
| ------- | ----------------------- | ---------------------------- | --------------------------------------------- |
| PR      | AIAH_PR_BOT_APP_ID      | AIAH_PR_BOT_PRIVATE_KEY      | Contents write, Pull requests write           |
| Release | AIAH_RELEASE_BOT_APP_ID | AIAH_RELEASE_BOT_PRIVATE_KEY | Contents write                                |
| Check   | AIAH_CHECK_BOT_APP_ID   | AIAH_CHECK_BOT_PRIVATE_KEY   | Administration read-only, Variables read-only |

The Check bot has zero write rights and replaces static PATs for preflight checks. Ship workflows mint a short-lived token from `AIAH_CHECK_BOT_APP_ID` / `AIAH_CHECK_BOT_PRIVATE_KEY` with only `permission-administration: read` and `permission-actions-variables: read`. It checks branch rulesets, auto-merge settings, and the `AIAH_SHIP_ENABLED` kill switch before any write bot runs.

The Monday dep review uploads a tested patch artifact. If the PR bot is configured, another job opens a PR from it. Run **Aiah automation review** manually on `main` to test the same flow. The Release bot creates the GitHub Release after a `v*` tag passes release checks, so configure it before pushing a tag. Every delivery job mints a short-lived token scoped to this repo.

### Verify a weekly maintenance run locally

Run `node scripts/update/check-brace-expansion.mts VERSION` from the Aiah checkout to test an unpatched version in a temp folder. Weekly runs include patched packages in the review and hold their `package.json` edits for manual patch checks. After updating a patch, run `pnpm install --frozen-lockfile`, `pnpm run check`, and `node scripts/check/snapshot-files.mts`.
