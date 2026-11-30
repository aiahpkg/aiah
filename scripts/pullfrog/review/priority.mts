import { testPath } from './evidence.mts'

export const MAX_MODEL_REQUEST_HUNKS = 10

export function modelHunkPriority(path: string): number {
  if (
    testPath(path) ||
    /(?:^|\/)(?:__fixtures__|fixtures?|test-files|examples?|bench(?:mark)?s?|docs?|wiki|changelog\.d|\.changeset)(?:\/|$)/i.test(
      path,
    )
  ) {
    return 2
  }
  return /\.(?:[cm]?[jt]sx?|py|rs|go|swift|[ch](?:pp|xx)?|cc|java|kt|rb|sh)$/i.test(
    path,
  )
    ? 0
    : 1
}
