# `/aiah` GitHub Actions Bot

The `/aiah` bot runs local AI right inside GitHub Actions for pull requests and issues. It needs no cloud API key. It uses pinned Qwen3.5-4B through `./.github/actions/prepare-gemma` with `runtime: metal` by default (or `llama-server`).

One JSON file sets all bot rules: [`.config/aiah-bot.json`](../.config/aiah-bot.json). [`scripts/bot/config.mts`](../scripts/bot/config.mts) checks it against [`.config/aiah-bot.schema.json`](../.config/aiah-bot.schema.json). [`.github/workflows/aiah-bot.yml`](../.github/workflows/aiah-bot.yml) runs the bot using the files in [`scripts/bot/`](../scripts/bot/).

## Where people can ask

| GitHub Event                  | Actions                                     | Thread target                         | PR checks                                    |
| ----------------------------- | ------------------------------------------- | ------------------------------------- | -------------------------------------------- |
| `issue_comment` (on PR)       | `created`                                   | Top-level PR conversation             | Allowed                                      |
| `pull_request_review`         | `submitted`                                 | Top-level PR conversation             | Allowed                                      |
| `pull_request_review_comment` | `created`                                   | Same inline review thread (`replies`) | Allowed                                      |
| `issues` / `issue_comment`    | `opened` / `created` on issue               | Issue conversation                    | Skipped                                      |
| `pull_request` (optional)     | `opened`, `synchronize`, `ready_for_review` | Top-level PR conversation             | Skipped (controlled by `autoReview.enabled`) |
| `workflow_run` (optional)     | `completed` (`CI` failed on PR)             | Top-level PR conversation             | Skipped (controlled by `ciFailure.enabled`)  |

Issue posts get a read-only reply based on the default branch `HEAD`. They never run PR checks.

## Exact Command Grammar

### Trigger rules

Triggers ignore letter case and match `trigger.command` (default `/aiah`). So `/aiah`, `/AIAH`, and `/Aiah` all work the same way.

```ebnf
trigger        = line-trigger | sentence-trigger ;
line-trigger   = ( START | LF ) , [ " " , [ " " , [ " " ] ] ] , [ agent-prefix , HSPACE+ ] , command , boundary ;
sentence-trigger = ( "." | "?" | "!" ) , HSPACE+ , command , boundary ;
agent-prefix   = "[agent]" ;                       (* case-insensitive when trigger.allowAgentPrefix = true *)
command        = "/aiah" ;                         (* case-insensitive, configured via trigger.command *)
boundary       = END | HSPACE | LF ;               (* rejects lookalikes attached to punctuation/identifiers *)
```

### Ignored contexts

Before scanning for triggers, [`maskIgnoredRegions`](../scripts/bot/grammar.mts) hides ignored text in one pass. It keeps line breaks and offsets intact. A real command **below** an example still runs.

1. Markdown quotes (`>` / `>>`, up to 3 leading spaces) and 4-space or tab code blocks.
2. Fenced code blocks (` ``` ` and `~~~`, including ` ```suggestion ` blocks), matching the fence char and length.
3. Inline code spans (matching backtick runs, skipping escaped `` \` ``).
4. HTML comments (`<!-- ... -->`), single- or multi-line.
5. HTML `<code>...</code>` and `<pre>...</pre>` blocks (any case, with attributes or nesting).

### Rejected lookalikes and sign-offs

- **Lookalikes**: `/aiah.yaml`, `/aiah-bot`, `/aiah(blah)`, `/aiah/foo`, `scripts/aiah`, and `https://example.com/aiah` do not match the boundary or trigger rules. The bot ignores them.
- **Sign-off links alone**: Bare `/aiah` or `/aiah` with only Markdown links (`[aiah](https://...)`, `[aiah][1]`), raw URLs, autolinks, HTML comments, or punctuation is ignored.

### Command forms

```ebnf
request        = run-auto | run-named | structured-task | review-req | question ;

run-auto       = "run" , HSPACE+ , "auto" , [ ( HSPACE+ | LF ) , question-text ] ;

run-named      = "run" , HSPACE+ , [ "pnpm" , HSPACE+ , [ "run" , HSPACE+ ] ] ,
                 check-name , { HSPACE+ , ( approved-flag | single-file ) } ,
                 [ LF , note-text ] ;
check-name     = "lint" | "format" | "typecheck" | "build" | "test" | "check:package" ;
single-file    = safe-segment , { "/" , safe-segment } ;   (* same line only; only when allowSingleFile = true *)
safe-segment   = /[A-Za-z0-9._@+-]+/ excluding "." and ".." ;
approved-flag  = "--bail=1" | "--reporter=verbose" | "--maxWorkers=1" | "--maxWorkers=2" ;

structured-task = ( "summarize" | "triage" | "commit-msg" ) , [ ":" ] , [ whitespace , prompt-text ] ;
review-req      = "review" , [ ":" | "." | "," ] , [ whitespace , prompt-text ] ;
question        = non-empty-text ;
```

Rules for `run-named`:

- Only words on the **same line** as `/aiah run ...` count as check args. Extra lines go to the reply job as a `note` and never reach the check runner.
- Only one `single-file` path is allowed, and only when `allowSingleFile: true` (`test`).
- Every flag must match `allowFlags` word for word. Bad check names, bad flags, extra files, `..` paths, absolute paths, or shell symbols return a clear usage error and run no check.

### Examples

```markdown
/aiah Where is this error handled?
/AIAH Review this change for bugs.
[agent] /aiah run lint
/aiah run pnpm typecheck
/aiah run build
/aiah run check:package
/aiah run test test/unit/bot/grammar.test.mts --bail=1 --reporter=verbose
/aiah run test test/unit/bot/grammar.test.mts --maxWorkers=2
/aiah run auto Check whether the parser refactor broke anything.
/aiah summarize
/aiah triage
/aiah commit-msg
```

## Configuration Schema

[`.config/aiah-bot.schema.json`](../.config/aiah-bot.schema.json) defines the config shape. [`validateBotConfig`](../scripts/bot/config.mts) checks it at runtime and rejects unknown keys (`additionalProperties: false`).

| Section              | Key                                                                                                                            | Default in `.config/aiah-bot.json`                                              | Purpose                                                               |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `version`            | `version`                                                                                                                      | `1`                                                                             | Schema version (`const: 1`).                                          |
| `trigger`            | `command`                                                                                                                      | `"/aiah"`                                                                       | Slash command (`^/[a-z][a-z0-9_-]{0,31}$`), ignores case.             |
| `trigger`            | `allowAgentPrefix`                                                                                                             | `true`                                                                          | Allow `[agent]` before the command at line start.                     |
| `runtime`            | `default`                                                                                                                      | `"metal"`                                                                       | Default `prepare-gemma` runtime (`"metal"` or `"llama-server"`).      |
| `runtime`            | `model`                                                                                                                        | `"llama-server"`                                                                | OpenAI-style model name on localhost.                                 |
| `runtime`            | `modelFamily`                                                                                                                  | `"qwen35"`                                                                      | Metal guest model family (`"qwen35"`, `"gemma4"`, `"moe"`).           |
| `runtime`            | `contextTokens`                                                                                                                | `16384`                                                                         | Context size (`1024..131072`).                                        |
| `runtime`            | `temperature`                                                                                                                  | `0`                                                                             | Sampling temperature (`0..1`).                                        |
| `runtime`            | `topK`                                                                                                                         | `1`                                                                             | Greedy top-k (`1..100`).                                              |
| `runtime`            | `batchConcurrency`                                                                                                             | `2`                                                                             | Metal batch slots (`1..4`).                                           |
| `runtime`            | `showProofBadge`                                                                                                               | `true`                                                                          | Add a short `X-Aiah-Proof` badge when the backend sends one.          |
| `access`             | `allowedPermissions`                                                                                                           | `["admin", "maintain", "write"]`                                                | Live repo role needed for human users.                                |
| `access`             | `blockBots`                                                                                                                    | `true`                                                                          | Block `sender.type !== "User"` and `*[bot]` accounts.                 |
| `access`             | `blockForkPRs`                                                                                                                 | `true`                                                                          | Require `pr.head.repo.id === pr.base.repo.id` on a fresh PR lookup.   |
| `access.rateLimit`   | `maxRepliesPerHourPerThread` / `windowMinutes`                                                                                 | `5` / `60`                                                                      | Max bot replies per thread in a rolling window, counted by markers.   |
| `budgets`            | `maxRequestChars` / `maxContextChars` / `maxReplyChars` / `maxToolSteps`                                                       | `4000` / `24000` / `60000` / `6`                                                | Limits on input, prompt, reply, and tool steps.                       |
| `budgets.toolLimits` | `maxGrepQueryChars` / `maxToolOutputLines` / `maxToolOutputChars` / `maxChangedFiles` / `maxFileReadBytes` / `maxLogTailLines` | `256` / `50` / `16000` / `100` / `65536` / `120`                                | Hard limits on read-only git and CI log tools.                        |
| `interactive`        | `enabled`, `outputTokens`, `timeoutMs`, `events`, `structuredTasks`                                                            | `true`, `1024`, `120000`, all 4 events, `["summarize", "triage", "commit-msg"]` | Rules for interactive `/aiah` replies.                                |
| `autoReview`         | `enabled`, `outputTokens`, `timeoutMs`, `maxFiles`, `maxPatchChars`, `skipDrafts`, `excludePaths`                              | `true`, `1024`, `180000`, `25`, `16000`, `true`, lockfile/dist/snapshot globs   | Separate rules for auto `pull_request` reviews.                       |
| `ciFailure`          | `enabled`, `workflows`, `outputTokens`, `timeoutMs`, `skipDrafts`, `maxAnnotations`                                            | `true`, `["CI"]`, `1024`, `180000`, `true`, `10`                                | Auto-report failed PR `CI` runs with check runs and annotations.      |
| `checks`             | `maxAutoChecks`, `maxFollowUpChecks`, `maxAutoChangedFiles`, `timeoutMinutes`, `allowed`                                       | `3`, `1`, `100`, `15`, 6 checks                                                 | Allowed check commands, file/flag rules, and `/aiah run auto` limits. |

## Trust, Isolation, and Execution Flow

1. **Gate (`gate` job, trusted default branch)**:
   - If `vars.AIAH_BOT_APP_ID` and `secrets.AIAH_BOT_PRIVATE_KEY` are set (same-repo events only, never fork `pull_request` or `workflow_run` events), it mints a scoped `aiah-bot[bot]` token (`metadata: read`, `contents: read`, `issues: write`, `pull-requests: write`, plus `actions: read` in `reply`) as `AIAH_BOT_TOKEN`. If unset, it falls back to `github.token` (which also backs up read-only `checks: read` calls).
   - Checks that a human with `write`, `maintain`, or `admin` access sent the event. Blocks bots and fork PRs.
   - Pins `base_sha` and `head_sha`, checks the 1-hour per-thread reply limit, and posts one status comment with a run link.
   - Concurrency group `aiah-bot-<number>` (`cancel-in-progress: false`) runs one reply per thread at a time.
2. **Auto-check planning (`plan-auto` job, trusted default branch)**:
   - Fetches pinned git objects without checking out PR files.
   - Sends the question and up to 100 changed files to the local model. Picks up to 3 checks allowed by `.config/aiah-bot.json`, or falls back to safe default checks.
3. **Isolated install & checks (`install`, `checks`, `followup-check` jobs)**:
   - Runs on separate runners from the `reply` job.
   - Checks out trusted `.config/aiah-bot.json` and `scripts/bot/run-check.mts` from the default branch. Checks out pinned `head_sha` into `_pr-worktree` with `persist-credentials: false`.
   - Blanks `GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_ENV`, `GITHUB_PATH`, `GITHUB_OUTPUT`, `GITHUB_STATE`, `GITHUB_STEP_SUMMARY`, and all `ACTIONS_*` vars. `scripts/bot/run-check.mts` also strips secret and workflow vars before running checks without a shell.
   - `install` installs pinned `pnpm@12.12.0` outside `_pr-worktree` and uploads one shared artifact (`node_modules` and `pnpm`) for `checks` and `followup-check`.
   - After `auto` checks finish, `plan-followup` may pick at most **1 new** check that has not run yet.
4. **Reply (`reply` job, trusted default branch only)**:
   - Never checks out untrusted PR files. Fetches pinned `base_sha`/`head_sha` into `.git` objects only.
   - Gives the model five read-only tools (`git_diff`, `git_log`, `git_grep` with `-F`, `read_file` via `git show <sha>:<path>`, and `ci_logs`). No shell or push access.
   - Re-checks the PR head before posting. If a new commit arrived mid-run, the reply shows both the checked SHA and the new head SHA.
   - Updates the single status comment with the final reply. Adds a warning if a check job failed, or an error note if `reply` fails or cancels.
   - Posts inline PR review comments with GitHub ` ```suggestion ` blocks for bug fixes and `.md` spelling or proofreading fixes on changed lines so people can click **Commit suggestion**.
   - Writes reviews, replies, and `.md` edits in a pithy style at a 3rd-grade reading level (short sentences and plain words).
   - When `autoReview.enabled` is `true`, `gate` tracks auto reviews per `head_sha` with the `:mode=auto-review` marker so interactive `/aiah` replies or failed runs never block a real review. On new pushes, it updates that single auto-review comment in place instead of posting a new comment each time.
   - Before and after inference, `reply` checks non-bot GitHub Check Runs on `head_sha` (`checks: read`). If any non-bot check failed, a hard rule blocks `approve` and sets `request-changes` with the failing checks and annotations.
   - When `CI` fails on an open same-repo PR (`workflow_run`), the bot posts or updates one `:mode=ci-failure` comment with failing checks, annotations, job log tails, and a short fix diagnosis.

## Scoped GitHub Apps and Avatars

Run `node scripts/bot/avatars.mts` to build and optimize the SVG avatars in [`assets/`](../assets/):

| App                   | Avatar                                                                        | Description                          |
| --------------------- | ----------------------------------------------------------------------------- | ------------------------------------ |
| `aiah-bot`            | [`aiah-bot-avatar.svg`](../assets/aiah-bot-avatar.svg) (Mint)                 | Local AI that reviews PRs and helps. |
| `aiahpkg-check-bot`   | [`aiah-check-bot-avatar.svg`](../assets/aiah-check-bot-avatar.svg) (Lavender) | Checks repo rules before a release.  |
| `aiahpkg-pr-bot`      | [`aiah-pr-bot-avatar.svg`](../assets/aiah-pr-bot-avatar.svg) (Blue)           | Opens and merges bot pull requests.  |
| `aiahpkg-release-bot` | [`aiah-release-bot-avatar.svg`](../assets/aiah-release-bot-avatar.svg) (Pink) | Ships tags, releases, and Homebrew.  |
