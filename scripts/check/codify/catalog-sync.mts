import { verifyCatalogIntegrity } from '../../catalog.mts'
import { REPO_ROOT } from '../../paths/root.mts'
import type { CodifyCheckResult } from './types.mts'

export function checkCatalogSync(root = REPO_ROOT): CodifyCheckResult {
  const errors = verifyCatalogIntegrity(root)
  return {
    id: 'catalog-sync',
    ok: errors.length === 0,
    summary:
      errors.length === 0
        ? 'package.json scripts, SCRIPT_META, AGENTS.md, and .config/scripts-catalog.md are in sync.'
        : `${errors.length} script catalog violation(s).`,
    errors,
  }
}
