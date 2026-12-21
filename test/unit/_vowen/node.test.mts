import { EventEmitter } from 'node:events'
import http from 'node:http'
import https from 'node:https'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { httpRequest } from '../../../src/_vowen/http-request.mts'
import { isPlainObject } from '../../../src/_vowen/objects/predicates.mts'
import { spawn } from '../../../src/_vowen/process/spawn.mts'

afterEach(() => {
  vi.restoreAllMocks()
})

describe('_vowen node helpers', () => {
  it('identifies plain objects', () => {
    expect(isPlainObject({})).toBe(true)
    expect(isPlainObject(Object.create(null))).toBe(true)
    expect(isPlainObject(null)).toBe(false)
    expect(isPlainObject([])).toBe(false)
    expect(isPlainObject(new Date())).toBe(false)
    expect(isPlainObject('str')).toBe(false)
  })

  it('performs http and https requests, handles non-buffer chunks and timeout', async () => {
    const mockTransport = (
      mod: typeof http | typeof https,
      behavior: 'ok' | 'timeout' | 'no-status',
    ) => {
      vi.spyOn(mod, 'request').mockImplementation(((
        _url: unknown,
        _opts: unknown,
        cb?: (res: http.IncomingMessage) => void,
      ) => {
        const req = new EventEmitter() as EventEmitter & {
          destroy: (err?: Error) => void
          end: () => void
        }
        req.destroy = err => {
          if (err) {
            req.emit('error', err)
          }
        }
        req.end = () => {
          if (behavior === 'timeout') {
            req.emit('timeout')
            return
          }
          const res = new EventEmitter() as unknown as http.IncomingMessage
          if (behavior === 'ok') {
            res.statusCode = 200
          }
          cb?.(res)
          res.emit('data', Buffer.from('hi '))
          res.emit('data', 'there')
          res.emit('end')
        }
        return req
      }) as unknown as typeof http.request)
    }

    mockTransport(http, 'ok')
    const httpRes = await httpRequest('http://example.invalid/ok', {
      headers: { accept: 'text/plain' },
      timeout: 500,
    })
    expect(httpRes.status).toBe(200)
    expect(httpRes.body.toString('utf8')).toBe('hi there')

    vi.restoreAllMocks()
    mockTransport(https, 'no-status')
    const httpsRes = await httpRequest('https://example.invalid/empty')
    expect(httpsRes.status).toBe(0)

    vi.restoreAllMocks()
    mockTransport(https, 'timeout')
    await expect(
      httpRequest('https://example.invalid/slow', { timeout: 10 }),
    ).rejects.toThrow('HTTP request timed out')

    await expect(httpRequest('file:///etc/passwd')).rejects.toThrow(
      new TypeError('Unsupported HTTP protocol: file:'),
    )
  })

  it('follows redirects, strips sensitive headers cross-origin, and enforces maxRedirects', async () => {
    const seenHeaders: Array<Record<string, string> | undefined> = []
    let step = 0
    vi.spyOn(https, 'request').mockImplementation(((
      _url: unknown,
      opts: { headers?: Record<string, string> },
      cb?: (res: http.IncomingMessage) => void,
    ) => {
      seenHeaders.push(opts.headers)
      const req = new EventEmitter() as EventEmitter & {
        destroy: (err?: Error) => void
        end: () => void
      }
      req.destroy = () => {}
      req.end = () => {
        const res = new EventEmitter() as unknown as http.IncomingMessage
        if (step === 0) {
          step += 1
          res.statusCode = 302
          res.headers = { location: '/same-origin' }
        } else if (step === 1) {
          step += 1
          res.statusCode = 301
          res.headers = { location: 'https://other.invalid/final' }
        } else {
          res.statusCode = 200
          res.headers = {}
        }
        cb?.(res)
        res.emit('data', Buffer.from('done'))
        res.emit('end')
      }
      return req
    }) as unknown as typeof https.request)

    const redirected = await httpRequest('https://origin.invalid/start', {
      headers: {
        Authorization: 'Bearer secret',
        Cookie: 'sid=1',
        Accept: 'application/json',
      },
    })
    expect(redirected.status).toBe(200)
    expect(redirected.body.toString('utf8')).toBe('done')
    expect(seenHeaders[0]).toEqual({
      Authorization: 'Bearer secret',
      Cookie: 'sid=1',
      Accept: 'application/json',
    })
    expect(seenHeaders[1]).toEqual({
      Authorization: 'Bearer secret',
      Cookie: 'sid=1',
      Accept: 'application/json',
    })
    expect(seenHeaders[2]).toEqual({ Accept: 'application/json' })

    // Cross-origin redirect with no initial headers.
    vi.restoreAllMocks()
    let hop = 0
    vi.spyOn(https, 'request').mockImplementation(((
      _url: unknown,
      _opts: unknown,
      cb?: (res: http.IncomingMessage) => void,
    ) => {
      const req = new EventEmitter() as EventEmitter & {
        destroy: () => void
        end: () => void
      }
      req.destroy = () => {}
      req.end = () => {
        const res = new EventEmitter() as unknown as http.IncomingMessage
        if (hop === 0) {
          hop += 1
          res.statusCode = 307
          res.headers = { location: 'https://other.invalid/no-headers' }
        } else {
          res.statusCode = 200
          res.headers = {}
        }
        cb?.(res)
        res.emit('end')
      }
      return req
    }) as unknown as typeof https.request)
    const noHeadersRes = await httpRequest('https://origin.invalid/no-headers')
    expect(noHeadersRes.status).toBe(200)

    // Exceeding maxRedirects rejects cleanly.
    vi.restoreAllMocks()
    vi.spyOn(https, 'request').mockImplementation(((
      _url: unknown,
      _opts: unknown,
      cb?: (res: http.IncomingMessage) => void,
    ) => {
      const req = new EventEmitter() as EventEmitter & {
        destroy: () => void
        end: () => void
      }
      req.destroy = () => {}
      req.end = () => {
        const res = new EventEmitter() as unknown as http.IncomingMessage
        res.statusCode = 302
        res.headers = { location: 'https://loop.invalid/next' }
        cb?.(res)
        res.emit('end')
      }
      return req
    }) as unknown as typeof https.request)
    await expect(
      httpRequest('https://loop.invalid/start', { maxRedirects: 1 }),
    ).rejects.toThrow('Too many redirects (max 1)')
  })

  it('spawns child processes with string, buffer, non-zero, and timeout modes', async () => {
    const ok = await spawn(process.execPath, ['-e', 'console.log("hello")'])
    expect(ok.code).toBe(0)
    expect(ok.stdout).toBe('hello\n')

    const ignored = await spawn(process.execPath, ['-e', ''], {
      stdio: 'ignore',
    })
    expect(ignored.code).toBe(0)
    expect(ignored.stdout).toBe('')
    expect(ignored.stderr).toBe('')

    const buf = await spawn(
      process.execPath,
      ['-e', 'process.stderr.write("err")'],
      { stdioString: false },
    )
    expect(Buffer.isBuffer(buf.stderr)).toBe(true)
    expect((buf.stderr as Buffer).toString('utf8')).toBe('err')

    const nonZero = await spawn(process.execPath, ['-e', 'process.exit(2)'], {
      throws: false,
    })
    expect(nonZero.code).toBe(2)

    await expect(
      spawn(process.execPath, ['-e', 'process.exit(3)']),
    ).rejects.toThrow('exited with code 3')

    const fastWithTimeout = await spawn(process.execPath, ['-e', ''], {
      timeout: 5000,
    })
    expect(fastWithTimeout.code).toBe(0)

    const killed = await spawn(
      process.execPath,
      ['-e', 'setTimeout(() => {}, 10000)'],
      { throws: false, timeout: 50 },
    )
    expect(killed.signal).toBe('SIGTERM')

    await expect(
      spawn(process.execPath, ['-e', 'setTimeout(() => {}, 10000)'], {
        timeout: 50,
      }),
    ).rejects.toThrow('exited with code SIGTERM')

    await expect(
      spawn('aiah-nonexistent-binary-for-spawn-test', [], { timeout: 60_000 }),
    ).rejects.toThrow()
  })
})
