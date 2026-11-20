#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 && ( $# != 3 || $2 != --smol-ref ) ]]; then
  echo "Usage: $0 NEW_WORKTREE [--smol-ref REF]" >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/../../.." && pwd)
destination=$1
[[ ! -e $destination && ! -L $destination ]] || { echo "Choose a new worktree path." >&2; exit 2; }
latest_ref() {
  local repo=$1 tag
  tag=$(gh api "repos/$repo/tags?per_page=1" --jq '.[0].name // empty') || return 1
  if [[ -z $tag ]]; then
    tag=$(gh api --paginate "repos/$repo/releases?per_page=100" --jq '.[] | select(.draft == false) | .tag_name' | sed -n '1p') || return 1
  fi
  if [[ -n $tag ]]; then
    printf 'refs/tags/%s\n' "$tag"
  else
    # GitHub defaults this query to the repository's default branch.
    gh api "repos/$repo/commits?per_page=1" --jq '.[0].sha'
  fi
}
llama_ref=$(latest_ref ggml-org/llama.cpp)
if [[ $# == 3 ]]; then smol_ref=$3; else smol_ref=$(latest_ref hyperionaidev/smolmaxxing); fi
git -C "$root" worktree add --detach "$(mkdir -p "$(dirname "$destination")" && cd "$(dirname "$destination")" && pwd)/$(basename "$destination")" HEAD
cd "$destination"
echo "Candidate worktree: $PWD"
runtime=scripts/repo/smolmaxxing/runtime.sh
"$runtime" init
git -C upstream/smolmaxxing fetch --depth 1 --filter=blob:none origin "$smol_ref"
git -C upstream/smolmaxxing checkout --detach FETCH_HEAD
git add upstream/smolmaxxing
if [[ $llama_ref == refs/tags/* ]]; then
  base=$(git ls-remote --exit-code https://github.com/ggml-org/llama.cpp.git "$llama_ref" "$llama_ref^{}" | awk 'END {print $1}')
else
  base=$llama_ref
fi
[[ $base =~ ^[0-9a-f]{40}$ ]]
llama_date=$(gh api "repos/ggml-org/llama.cpp/commits/$base" --jq '.commit.committer.date')
smol_pin=$(git -C upstream/smolmaxxing rev-parse HEAD)
smol_date=$(TZ=UTC git -C upstream/smolmaxxing show -s --date='format-local:%Y-%m-%dT%H:%M:%SZ' --format=%cd HEAD)
paths=$(git -C upstream/smolmaxxing ls-tree -r --name-only HEAD patches | awk '/\/llama\.cpp-.*-tvbox\.patch$/')
if [[ -z $paths || $paths == *$'\n'* ]]; then
  echo "Review the upstream patch selection in the candidate worktree." >&2
  exit 1
fi
printf '%s\n%s\nllama.cpp %s %s\nsmolmaxxing %s %s\n' "$base" "$paths" "$base" "$llama_date" "$smol_pin" "$smol_date" > scripts/repo/smolmaxxing/runtime.pin
echo "Testing llama.cpp $llama_ref ($base, $llama_date) and smolmaxxing $smol_ref ($smol_pin, $smol_date)"
"$runtime" generate
"$runtime" check
verify_dir=$(mktemp -d)
trap 'rm -rf "$verify_dir"' EXIT
"$runtime" prepare "$verify_dir/source"
echo "Patch verified. Review and commit the candidate in $PWD."
