# Pull requests

Keep every open PR to **one commit** ahead of `main` (`git rev-list --count origin/main..HEAD == 1`).

- When you update an open PR branch, amend or squash into that one commit (`git commit --amend` or `git reset --soft origin/main && git commit`), then push with `git push --force-with-lease`.
- Never stack fixup commits on an open PR branch.
- Bot PR scripts (`scripts/ci/automation-open-pr.mts`, `scripts/ship/repair/index.mts`) block multi-commit pushes, and `aiah-bot` flags multi-commit PRs in reviews.
