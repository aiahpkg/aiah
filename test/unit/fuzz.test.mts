import path from 'node:path'

import { spawn } from '../../src/_vowen/process/spawn.mts'
import { expect, test } from 'vitest'

import packageJson from '../../package.json' with { type: 'json' }
import { parseShmRows, sweepOrphanedShmSegments } from '../../scripts/fuzz.mts'

test('describes the fuzz runner without starting Vitest', async () => {
  const result = await spawn(
    process.execPath,
    [path.join(process.cwd(), 'scripts/fuzz.mts'), '--describe', '--json'],
    { stdioString: true, throws: false },
  )
  expect(result.code).toBe(0)
  expect(JSON.parse(result.stdout)).toMatchObject({
    name: 'fuzz.mts',
    version: packageJson.version,
  })
})

test('parses ipcs shm rows and safely runs sweepOrphanedShmSegments', () => {
  const sample = [
    'IPC status from <running system> as of Sat Dec 20 00:00:00 UTC 2026',
    'T     ID     KEY        MODE       OWNER    GROUP  CREATOR   CGROUP NATTCH  SEGSZ  CPID  LPID',
    'm  65536 0x00000000 --rw-------  alice    staff    alice    staff      0   4096 99999 99999',
    'm  badid 0x00000000 --rw-------  alice    staff    alice    staff      0   4096 99999 99999',
  ].join('\n')
  expect(parseShmRows(sample)).toEqual([
    { cpid: 99_999, nattch: 0, owner: 'alice', shmid: 65_536 },
  ])
  expect(() => sweepOrphanedShmSegments()).not.toThrow()
})
