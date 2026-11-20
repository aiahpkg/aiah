import path from 'node:path'
import { fileURLToPath } from 'node:url'

export const REPO_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '../..',
)
export const REPO_CACHE_DIR = path.join(REPO_ROOT, '.cache', 'aiah')
export const AIAH_CACHE_DIR = REPO_CACHE_DIR
export const PYTHON_CACHE_ROOT = path.join(REPO_ROOT, '.cache', 'python')
