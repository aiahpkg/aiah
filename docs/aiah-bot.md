# `/aiah` GitHub Actions Bot

The `/aiah` bot runs keyless local inference (pinned Qwen3.5-4B via `./.github/actions/prepare-gemma` with `runtime: metal` by default, or `llama-server`) directly inside GitHub Actions for pull requests and issues.

All bot behavior is driven by one validated JSON configuration file, [`.config/aiah-bot.json`](../.config/aiah-bot.json) (validated against [`.config/aiah-bot.schema.json`](../.config/aiah-bot.schema.json) by [`scripts/bot/config.mts`](../scripts/bot/config.mts)), and executed by [`.github/workflows/aiah-bot.yml`](../.github/workflows/aiah-bot.yml) using the modules in [`scripts/bot/`](../scripts/bot/).

## Where people can ask

| GitHub Event                  | Actions                                     | Thread target                         | PR checks                                    |
| ----------------------------- | ------------------------------------------- | ------------------------------------- | -------------------------------------------- |
| `issue_comment` (on PR)       | `created`                                   | Top-level PR conversation             | Allowed                                      |
| `pull_request_review`         | `submitted`                                 | Top-level PR conversation             | Allowed                                      |
| `pull_request_review_comment` | `created`                                   | Same inline review thread (`replies`) | Allowed                                      |
| `issues` / `issue_comment`    | `opened` / `created` on issue               | Issue conversation                    | Skipped                                      |
| `pull_request` (optional)     | `opened`, `synchronize`, `ready_for_review` | Top-level PR conversation             | Skipped (controlled by `autoReview.enabled`) |

Issue requests receive a reply using read-only inspection against the default branch HEAD and skip PR check execution.

## Exact Command Grammar

### Trigger rules

Triggers are matched case-insensitively against `trigger.command` (default `/aiah`, so `/aiah`, `/AIAH`, and `/Aiah` are equivalent).

```ebnf
trigger        = line-trigger | sentence-trigger ;
line-trigger   = ( START | LF ) , [ " " , [ " " , [ " " ] ] ] , [ agent-prefix , HSPACE+ ] , command , boundary ;
sentence-trigger = ( "." | "?" | "!" ) , HSPACE+ , command , boundary ;
agent-prefix   = "[agent]" ;                       (* case-insensitive when trigger.allowAgentPrefix = true *)
command        = "/aiah" ;                         (* case-insensitive, configured via trigger.command *)
boundary       = END | HSPACE | LF ;               (* rejects lookalikes attached to punctuation/identifiers *)
```

### Ignored contexts

Before scanning for triggers, [`maskIgnoredRegions`](../scripts/bot/grammar.mts) performs a single forward pass that masks all of the following while preserving newlines and character offsets, so a real command placed **below** an example is still accepted:

1. Markdown block quotes (`>` / `>>`, with up to 3 leading spaces) and 4-space/tab-indented code blocks.
2. Fenced code blocks (` ``` ` and `~~~`, including GitHub ` ```suggestion ` blocks, respecting opening fence character and length).
3. CommonMark inline code spans (matching N-backtick runs, respecting backslash-escaped `` \` ``).
4. HTML comments (`<!-- ... -->`, single- or multi-line).
5. HTML `<code>...</code>` and `<pre>...</pre>` blocks (case-insensitive, with attributes and nesting).

### Rejected lookalikes and sign-offs

- **Lookalikes**: `/aiah.yaml`, `/aiah-bot`, `/aiah(blah)`, `/aiah/foo`, `scripts/aiah`, and `https://example.com/aiah` fail the `boundary` or `line-trigger` / `sentence-trigger` rules and are ignored.
- **Sign-off links alone**: bare `/aiah` or `/aiah` followed only by inline or reference-style Markdown links (`[aiah](https://...)`, `[aiah][1]`), bare URLs, autolinks, HTML comments, or separator punctuation are ignored.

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

- Only tokens on the **same line** as `/aiah run ...` are parsed as check arguments. Any following lines are preserved as `note` context for the reply job and are never passed to the check runner.
- At most one `single-file` path is accepted, and only for checks with `allowSingleFile: true` (`test`).
- Every flag must match `allowFlags` verbatim. Unknown checks, unapproved flags, multiple files, `..` traversal, absolute paths, or shell metacharacters produce a structured usage error reply without scheduling any check runner.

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

The schema is defined in [`.config/aiah-bot.schema.json`](../.config/aiah-bot.schema.json) and enforced at runtime by [`validateBotConfig`](../scripts/bot/config.mts). Unknown properties are rejected (`additionalProperties: false`).

| Section              | Key                                                                                                                            | Default in `.config/aiah-bot.json`                                              | Purpose                                                                                              |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `version`            | `version`                                                                                                                      | `1`                                                                             | Schema major version (`const: 1`).                                                                   |
| `trigger`            | `command`                                                                                                                      | `"/aiah"`                                                                       | Case-insensitive slash command (`^/[a-z][a-z0-9_-]{0,31}$`).                                         |
| `trigger`            | `allowAgentPrefix`                                                                                                             | `true`                                                                          | Permit `[agent]` before the command at line starts.                                                  |
| `runtime`            | `default`                                                                                                                      | `"metal"`                                                                       | Default `prepare-gemma` runtime (`"metal"` or `"llama-server"`).                                     |
| `runtime`            | `model`                                                                                                                        | `"llama-server"`                                                                | OpenAI-compatible model identifier served on loopback.                                               |
| `runtime`            | `modelFamily`                                                                                                                  | `"qwen35"`                                                                      | Metal guest model family (`"qwen35"`, `"gemma4"`, `"moe"`).                                          |
| `runtime`            | `contextTokens`                                                                                                                | `16384`                                                                         | Context window (`1024..131072`).                                                                     |
| `runtime`            | `temperature`                                                                                                                  | `0`                                                                             | Deterministic sampling (`0..1`).                                                                     |
| `runtime`            | `topK`                                                                                                                         | `1`                                                                             | Greedy top-k (`1..100`).                                                                             |
| `runtime`            | `batchConcurrency`                                                                                                             | `2`                                                                             | Metal continuous batching slots (`1..4`).                                                            |
| `runtime`            | `showProofBadge`                                                                                                               | `true`                                                                          | Append compact `X-Aiah-Proof` badge when returned by the backend.                                    |
| `access`             | `allowedPermissions`                                                                                                           | `["admin", "maintain", "write"]`                                                | Required live repository permission for human actors.                                                |
| `access`             | `blockBots`                                                                                                                    | `true`                                                                          | Reject `sender.type !== "User"` and `*[bot]` logins.                                                 |
| `access`             | `blockForkPRs`                                                                                                                 | `true`                                                                          | Require `pr.head.repo.id === pr.base.repo.id` on fresh PR lookup.                                    |
| `access.rateLimit`   | `maxRepliesPerHourPerThread` / `windowMinutes`                                                                                 | `5` / `60`                                                                      | Rolling per-thread reply limit counted by hidden bot reply markers.                                  |
| `budgets`            | `maxRequestChars` / `maxContextChars` / `maxReplyChars` / `maxToolSteps`                                                       | `4000` / `24000` / `60000` / `6`                                                | Input, prompt, reply, and tool-loop budgets.                                                         |
| `budgets.toolLimits` | `maxGrepQueryChars` / `maxToolOutputLines` / `maxToolOutputChars` / `maxChangedFiles` / `maxFileReadBytes` / `maxLogTailLines` | `256` / `50` / `16000` / `100` / `65536` / `120`                                | Hard bounds on read-only git and CI log tools.                                                       |
| `interactive`        | `enabled`, `outputTokens`, `timeoutMs`, `events`, `structuredTasks`                                                            | `true`, `1024`, `120000`, all 4 events, `["summarize", "triage", "commit-msg"]` | Settings exclusively for interactive `/aiah` replies.                                                |
| `autoReview`         | `enabled`, `outputTokens`, `timeoutMs`, `maxFiles`, `maxPatchChars`, `skipDrafts`, `excludePaths`                              | `true`, `1024`, `180000`, `25`, `16000`, `true`, lockfile/dist/snapshot globs   | Separate settings for automatic `pull_request` reviews.                                              |
| `checks`             | `maxAutoChecks`, `maxFollowUpChecks`, `maxAutoChangedFiles`, `timeoutMinutes`, `allowed`                                       | `3`, `1`, `100`, `15`, 6 checks                                                 | Allowlisted argv commands, per-check single-file & flag policies, and `/aiah run auto` planner caps. |

## Trust, Isolation, and Execution Flow

1. **Gate (`gate` job, trusted default branch)**:
   - When `vars.AIAH_BOT_APP_ID` and `secrets.AIAH_BOT_PRIVATE_KEY` are configured (on same-repo events, never on fork `pull_request` events), mints a scoped `aiah-bot[bot]` installation token (`metadata: read`, `contents: read`, `issues: write`, `pull-requests: write`; plus `actions: read` in `reply`) and passes it via `AIAH_BOT_TOKEN`, falling back to `github.token` when unset.
   - Verifies live human actor permission (`write`, `maintain`, or `admin`), blocks bots, and fetches the PR to confirm a same-repo source.
   - Pins `base_sha` and `head_sha`, enforces the rolling 1-hour per-thread reply limit, and posts one progress comment with a workflow run link.
   - Per-issue/PR concurrency (`aiah-bot-<number>`, `cancel-in-progress: false`) keeps one active reply per thread at a time.
2. **Auto-check planning (`plan-auto` job, trusted default branch)**:
   - Fetches pinned git objects without checking out PR files.
   - Sends the question and up to 100 changed files to the local model, validates up to 3 checks against `.config/aiah-bot.json`, and falls back deterministically if needed.
3. **Isolated install & checks (`install`, `checks`, `followup-check` jobs)**:
   - Run on separate runners from the reply job.
   - Check out trusted `.config/aiah-bot.json` and `scripts/bot/run-check.mts` from the default branch. Check out pinned `head_sha` into `_pr-worktree` with `persist-credentials: false`.
   - The workflow blanks `GITHUB_TOKEN`, `GH_TOKEN`, `GITHUB_ENV`, `GITHUB_PATH`, `GITHUB_OUTPUT`, `GITHUB_STATE`, `GITHUB_STEP_SUMMARY`, and all `ACTIONS_*` variables. `scripts/bot/run-check.mts` also strips secret and workflow variables before spawning check argv without a shell.
   - `install` installs pinned `pnpm@12.12.0` outside `_pr-worktree` and uploads one shared artifact with `node_modules` and `pnpm`. Matrix checks and `followup-check` reuse that artifact.
   - After initial `auto` checks complete, `plan-followup` may choose at most **1 different** validated check (excluding any already-run check key).
4. **Reply (`reply` job, trusted default branch only)**:
   - Never checks out untrusted PR files into its working directory; fetches pinned `base_sha`/`head_sha` into `.git` objects only.
   - Exposes five bounded read-only tools (`git_diff`, `git_log`, `git_grep` with `-F`, `read_file` via `git show <sha>:<path>`, and `ci_logs`) with no shell or push capability.
   - Re-checks the PR head before posting. If a new push arrived mid-run, the reply notes both the checked commit SHA and the new head SHA.
   - Patches the single progress comment into the final reply, adding warning banners if upstream jobs failed or a failure notice if the reply step fails or cancels.
   - When `autoReview.enabled` is `true`, `gate` deduplicates automatic reviews per pinned `head_sha` using the `:mode=auto-review` marker so interactive `/aiah` replies or failed runs do not block a real review.

## Scoped GitHub Apps and Avatars

SVG avatars are generated and optimized via `node scripts/bot/avatars.mts` into [`assets/`](../assets/):

| App                   | Avatar                                                                        | Description                          |
| --------------------- | ----------------------------------------------------------------------------- | ------------------------------------ |
| `aiah-bot`            | [`aiah-bot-avatar.svg`](../assets/aiah-bot-avatar.svg) (Mint)                 | Local AI that reviews PRs and helps. |
| `aiahpkg-check-bot`   | [`aiah-check-bot-avatar.svg`](../assets/aiah-check-bot-avatar.svg) (Lavender) | Checks repo rules before a release.  |
| `aiahpkg-pr-bot`      | [`aiah-pr-bot-avatar.svg`](../assets/aiah-pr-bot-avatar.svg) (Blue)           | Opens and merges bot pull requests.  |
| `aiahpkg-release-bot` | [`aiah-release-bot-avatar.svg`](../assets/aiah-release-bot-avatar.svg) (Pink) | Ships tags, releases, and Homebrew.  |
