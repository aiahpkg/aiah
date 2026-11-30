import nock from 'nock'
import { expect, it } from 'vitest'

const fixtureOrigin = 'https://network-fixture.invalid'

it('blocks unmatched HTTP requests and allows an explicit Nock fixture', async () => {
  const response = nock(fixtureOrigin).get('/stub').reply(200, { ok: true })

  // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- check the fetch interceptor
  const matched = await fetch(fixtureOrigin + '/stub')
  await expect(matched.json()).resolves.toEqual({ ok: true })
  expect(response.isDone()).toBe(true)

  // oxlint-disable-next-line socket/no-fetch-prefer-http-request -- check the fetch interceptor
  await expect(fetch('https://unmocked-network.invalid/')).rejects.toThrow(
    /disallowed net connect/i,
  )
})
