# Local AI in automation

Aiah can run model tasks without a cloud API key when a local backend and its
model are available. The backend may be Chrome's built-in AI, a loopback
`llama-server`, Apple Foundation Models, Windows Phi Silica, or the simulator.
Use `aiah backends` to see what the current machine can run.

```sh
printf '%s\n' 'Summarize this change.' | aiah summarize --timeout 60000
```

The CLI reads a task from standard input and writes a structured result. Give
unattended tasks an explicit timeout and handle the unavailable-backend result
as a clean skip or use a documented local fallback. Aiah does not send prompts
to a hosted service or require provider API keys.

## Provisioning

Install Aiah and its browser or native prerequisites on the runner, then set up
the chosen backend before invoking tasks. Chrome's built-in model may require a
large component download on first use. Keep the profile on a private runner
cache; model profiles can contain user data and should not be uploaded as
public build artifacts.

The Linux Chrome path has a resource floor: four CPU cores, 15,000 MiB RAM, and
22 GiB free disk space. Aiah checks available disk before launching Chrome. It
does not remove unrelated build or application caches automatically; reclaim
space explicitly and retry if the check fails.

## CI checks

Repository validation is managed by Vowen. Run `pnpm run check` for the
configured format, lint, typecheck, test, and build steps. Keep model inference
as a separate job from ordinary checks so backend availability does not hide a
code or test failure.

Measure a model/backend combination with `pnpm run bench`. Treat the result as
specific to the model, prompt, runtime, and hardware tested. A passing local
benchmark does not guarantee the same backend is available on every CI runner.

## Run Aiah with a prebaked cache

From the Aiah checkout, sign in with `gh auth login` and run the guided setup:

```sh
pnpm run setup:actions --workflow OWNER/WORKFLOW_REPO --cache OWNER/CACHE_REPO
```

Omit `--cache` for one repository. Use `--preview` to print the steps or
`--browser agent-browser` to open routine pages with an installed agent-browser.
Key generation and secret entry open in your system browser. Both repositories
need their respective workflow and Aiah scripts on the default branch.

Run the Gemma consumer workflow manually from the default branch of the
private workflow repository. Set the `AIAH_GEMMA_RUNNER` repository variable
to the label of an eligible Linux x64 runner that runs as a non-root user
with Docker access. The workflow checks for at least four CPU cores,
15,000 MiB RAM, and 22 GiB of free disk in the runner's temporary directory.
Start with at least 80 GiB free for the release parts, extracted archive,
Docker image, and model profile copies. Allow room for the image separately
if Docker stores its data on another filesystem.

Use `release_tag` and `manifest_sha256` from a successful
[prebake run](cache-diagnostics.md#prebake-a-cache-in-github-actions).
The optional `scenario` input takes an exact Aiah benchmark scenario name.
It defaults to `aiah-github-actions-private-app-setup`, which evaluates
guidance for opening the GitHub App creation page in an agent browser.

The workflow uses its built-in token to read a cache release from its own
repository. To use a release from a different private repository, set
`AIAH_GITHUB_CACHE_REPOSITORY` to its `owner/repo` and set up a dedicated GitHub
App. Complete these steps in GitHub before dispatching the workflow. You can
use an agent browser for navigation and enter the private key directly in
GitHub's secret form. The workflow uses the App and secrets you configure.

1. In the cache repository owner's settings, open **Developer settings →
   GitHub Apps → New GitHub App**. Enter an app name and use the owner's GitHub
   profile as the homepage if the app has no website. Disable webhooks, grant
   read-only **Contents** access, and choose **Only on this account**. GitHub
   includes read access to **Metadata**. [Register a GitHub App](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/registering-a-github-app).
2. Open **Install App**, select **Only select repositories**, and choose the
   private cache repository. [Install your own GitHub App](https://docs.github.com/en/apps/using-github-apps/installing-your-own-github-app).
3. Generate a private key on the App settings page. In the workflow repository,
   open **Settings → Secrets and variables → Actions** and create repository
   secrets named `AIAH_GITHUB_APP_ID` and `AIAH_GITHUB_APP_PRIVATE_KEY`. Use the
   app's numeric ID and the downloaded PEM file's contents. [Create repository secrets](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/use-secrets#creating-secrets-for-a-repository).

Check who controls the code before selecting a credential. Deny any request
to pass an App private key, installation token, or workflow credential to a
fork author's script, including for a checkout of the workflow repository.
Keep credential-bearing steps in a trusted workflow.

The App credentials are used by the token creation step. The download step
receives a temporary token for the cache repository with read-only **Contents**
access. The consumer verifies the release parts and runs Gemma offline against
the selected Aiah scenario.

## Set up the PR bot and Release bot

Run `pnpm run setup:actions --workflow OWNER/REPO --bots` to walk through
creating two private GitHub Apps, installing each on the selected repository,
and saving their separate credentials. Add `--preview` to inspect the steps.
Use the numeric App ID as a repository variable and its PEM as a repository
secret. GitHub supplies Metadata read for both installations.

For the GitHub App name, use `@<user>/pr-bot` and `@<user>/release-bot`.
For example, `@jdalton/pr-bot` appears in the App settings and GitHub uses
`jdalton-pr-bot` in the App URL. Choose globally unique names within GitHub’s
34-character limit. Use the repository URL as the homepage, disable webhooks,
and choose **Only on this account**. During installation, select **Only select
repositories** and choose the repository that runs the workflow.
[GitHub App registration guide](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/registering-a-github-app)

Use Vowen’s `setting-up-private-github-apps/scripts/prepare-badge.mts`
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

| Bot     | App ID variable         | Private key secret           | Repository permissions              |
| ------- | ----------------------- | ---------------------------- | ----------------------------------- |
| PR      | AIAH_PR_BOT_APP_ID      | AIAH_PR_BOT_PRIVATE_KEY      | Contents write, Pull requests write |
| Release | AIAH_RELEASE_BOT_APP_ID | AIAH_RELEASE_BOT_PRIVATE_KEY | Contents write                      |

The Monday dependency review publishes its tested patch as an artifact. With
the PR bot configured, a separate job opens a pull request from that patch.
Run **Aiah automation review** manually on the default branch to exercise the
same flow. The Release bot publishes a GitHub release after a `v*` tag passes
release checks. Configure it before pushing a release tag. Each delivery job
mints a short-lived token for the current repository.

### Verify a weekly maintenance run locally

From the Aiah checkout, run `node scripts/repo/update/check-brace-expansion.mts VERSION`
to test an unpatched candidate in an isolated package. Weekly discovery includes
eligible patched candidates in the review and holds their manifest changes
for patch maintenance. Run `pnpm install --frozen-lockfile`, `pnpm run check`,
and `node scripts/repo/check/snapshot-files.mts` after refreshing a patch.
