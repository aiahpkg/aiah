#!/usr/bin/env bash
# Tune throwaway GitHub-hosted Linux runners for fast ephemeral writes, deletes,
# and apt/dpkg installs. Strictly a no-op outside GitHub Actions Linux runners.
set -euo pipefail

if [[ ${GITHUB_ACTIONS:-false} != true && ${AIAH_FORCE_RUNNER_TUNE:-0} != 1 ]]; then
  exit 0
fi
if [[ ${AIAH_SKIP_RUNNER_TUNE:-0} == 1 || $(uname -s) != Linux ]]; then
  exit 0
fi
if [[ -f /tmp/.aiah-runner-tuned ]]; then
  exit 0
fi
if ! sudo -n true 2>/dev/null; then
  exit 0
fi

# 1. Disable synchronous TRIM on delete (large Azure network-disk win).
sudo -n mount -o remount,nodiscard / >/dev/null 2>&1 || true

# 2. Keep ephemeral writes (CoW snapshots, cache unpacks) in page cache.
sudo -n sysctl -wq \
  vm.dirty_background_ratio=50 \
  vm.dirty_ratio=80 \
  vm.dirty_expire_centisecs=60000 \
  vm.dirty_writeback_centisecs=60000 >/dev/null 2>&1 || true

# 3. Skip translations, PDiffs, recommends, dpkg fsync, and man-db indexers.
if [[ -d /etc/apt/apt.conf.d ]]; then
  sudo -n tee /etc/apt/apt.conf.d/99aiah-ci >/dev/null <<'EOF' || true
Acquire::Languages "none";
Acquire::PDiffs "false";
Acquire::GzipIndexes "true";
APT::Install-Recommends "false";
EOF
fi
if [[ -d /etc/dpkg/dpkg.cfg.d ]]; then
  printf 'force-unsafe-io\n' | sudo -n tee /etc/dpkg/dpkg.cfg.d/99aiah-ci >/dev/null || true
fi
sudo -n rm -f /var/lib/man-db/auto-update >/dev/null 2>&1 || true

touch /tmp/.aiah-runner-tuned 2>/dev/null || true
