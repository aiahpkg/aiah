# Pull requests

Keep every open pull request to **one commit** ahead of `main` (`git rev-list --count origin/main..HEAD == 1`).

- When updating an open PR branch (fixing CI, addressing review comments, or iterating in a subagent), amend or squash into the single commit (`git commit --amend` or `git reset --soft origin/main && git commit`) and push with `git push --force-with-lease`.
- Never stack follow-up fixup commits onto an open PR branch.
- Bot PR openers (`scripts/ci/automation-open-pr.mts`, `scripts/ship/repair/index.mts`) enforce the single-commit invariant before pushing, and `aiah-bot` flags multi-commit PRs during reviews.
