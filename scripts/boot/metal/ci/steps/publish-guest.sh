#!/usr/bin/env bash
set -euo pipefail

set -euo pipefail
(
  curl -fsSL -H "Authorization: Bearer $TOKEN" \
    -H "Accept: application/vnd.github.raw+json" \
    "https://api.github.com/repos/$GITHUB_REPOSITORY/contents/scripts/boot/metal/publish-oci.mts?ref=$GITHUB_SHA" \
    -o "$RUNNER_TEMP/publish-oci.mts"
) &
script_pid=$!
artifact_url=''
for _ in 1 2 3; do
  artifact_url=$(curl -fsSL \
    -H "Authorization: Bearer $TOKEN" \
    -H "Accept: application/vnd.github+json" \
    -H "X-GitHub-Api-Version: 2022-11-28" \
    "https://api.github.com/repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/artifacts?name=tested-guest" \
    | jq -er '[.artifacts[] | select(.name == "tested-guest" and .expired == false)] | sort_by(.created_at) | last | .archive_download_url' 2>/dev/null) && break || true
  sleep 1
done
[[ -n "$artifact_url" ]]
curl -fsSL \
  -H "Authorization: Bearer $TOKEN" \
  -H "Accept: application/vnd.github+json" \
  "$artifact_url" -o "$RUNNER_TEMP/tested-guest.zip"
mkdir -p guest
unzip -q "$RUNNER_TEMP/tested-guest.zip" -d guest
rm -f -- "$RUNNER_TEMP/tested-guest.zip"
wait "$script_pid"
node "$RUNNER_TEMP/publish-oci.mts" guest
