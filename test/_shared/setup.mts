import process from 'node:process'

import nock from 'nock'
import { afterEach } from 'vitest'

if (process.env['NOCK_OFF'] === 'true') {
  throw new Error('Unset NOCK_OFF to run Vitest with the HTTP guard.')
}

nock.disableNetConnect()
nock.enableNetConnect(/^(?:127(?:\.\d{1,3}){3}|\[::1\]|localhost)(?::\d+)?$/)

afterEach(() => {
  nock.cleanAll()
})
