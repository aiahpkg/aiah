/**
 * @file Vowen copypasta: safe recursive deletion helper for scripts/tests.
 */

import { rm } from 'node:fs/promises'

export async function safeDelete(target: string): Promise<void> {
  await rm(target, { recursive: true, force: true })
}
