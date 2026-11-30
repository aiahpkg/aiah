import path from 'node:path'

import { REPO_ROOT } from './root.mts'

export const PYTHON_CACHE_ROOT = path.join(REPO_ROOT, '.cache', 'python')
