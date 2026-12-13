import type { ChildProcess, SpawnOptions } from 'node:child_process'
import { EventEmitter } from 'node:events'
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { createServer } from 'node:net'
import type { Socket } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { PassThrough, Writable } from 'node:stream'
import { afterEach, describe, expect, it } from 'vitest'

import {
  openModelForKvm,
  resolveRepackStorageArgs,
} from '../../../../../scripts/boot/metal/check/multireq-verify.mts'
import { MetalAdapter } from '../../../../../scripts/boot/metal/serve/adapter.mts'
import type { SpawnLike } from '../../../../../scripts/boot/metal/serve/adapter.mts'
import { TokenizerSocketClient } from '../../../../../scripts/boot/metal/serve/tokenizer.mts'

const tempDirs: string[] = []

function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix))
  tempDirs.push(dir)
  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    rmSync(dir, { recursive: true, force: true })
  }
})

describe('Wave I #5: TokenizerSocketClient persistent Unix sidecar', () => {
  it('serves sequential clients over a shared Unix socket with sampler_ipc_sock discovery', async () => {
    const dir = makeTempDir('aiah-tok-sock-')
    const sockPath = join(dir, 'control.sock')
    const samplerSockPath = join(dir, 'sampler.sock')
    let connections = 0

    const openSockets = new Set<Socket>()
    const server = createServer(socket => {
      openSockets.add(socket)
      socket.once('close', () => openSockets.delete(socket))
      connections++
      let buf = ''
      socket.setEncoding('utf8')
      socket.on('data', chunk => {
        buf += chunk
        for (;;) {
          const nl = buf.indexOf('\n')
          if (nl === -1) {
            break
          }
          const line = buf.slice(0, nl)
          buf = buf.slice(nl + 1)
          if (line === 'S') {
            socket.write('42\n')
          } else if (line === 'P') {
            socket.write('7,8,9\n')
          } else {
            const req = JSON.parse(line) as { op?: string; text?: string }
            if (req.op === 'ready') {
              socket.write(
                `${JSON.stringify({
                  ready: true,
                  vocab_size: 248_320,
                  eos_id: 248_044,
                  eog_ids: [248_044],
                  sampler_ipc_sock: samplerSockPath,
                })}\n`,
              )
            } else if (req.op === 'tokenize') {
              socket.write(`${JSON.stringify({ tokens: [1, 2, 3] })}\n`)
            } else {
              socket.write(`${JSON.stringify({ ok: true })}\n`)
            }
          }
        }
      })
    })

    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(sockPath, () => resolve())
    })

    try {
      const client1 = await TokenizerSocketClient.connect(sockPath, {
        connectTimeoutMs: 2000,
      })
      try {
        expect(client1.samplerIpcSock).toBe(samplerSockPath)
        expect(client1.modelInfo?.eosId).toBe(248_044)
        expect(await client1.sampleFast()).toBe(42)
        expect(await client1.sampleSpecFast()).toEqual([7, 8, 9])
        const tok1 = await client1.request({ op: 'tokenize', text: 'hello' })
        expect(tok1['tokens']).toEqual([1, 2, 3])
      } finally {
        await client1.close()
      }

      // Second CoW-restarted client reconnects to the exact same warm sidecar.
      const client2 = await TokenizerSocketClient.connect(sockPath, {
        connectTimeoutMs: 2000,
      })
      try {
        expect(client2.samplerIpcSock).toBe(samplerSockPath)
        expect(await client2.sampleFast()).toBe(42)
      } finally {
        await client2.close()
      }

      expect(connections).toBe(2)
    } finally {
      for (const s of openSockets) {
        s.destroy()
      }
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  })

  it('rejects cleanly when control socket does not exist', async () => {
    const dir = makeTempDir('aiah-tok-missing-')
    const missing = join(dir, 'missing.sock')
    await expect(
      TokenizerSocketClient.connect(missing, { connectTimeoutMs: 500 }),
    ).rejects.toThrow()
  })

  it('times out cleanly when sidecar accepts socket but never replies to ready', async () => {
    const dir = makeTempDir('aiah-tok-hang-')
    const sockPath = join(dir, 'hang.sock')
    const openSockets = new Set<Socket>()
    const server = createServer(socket => {
      openSockets.add(socket)
      socket.once('close', () => openSockets.delete(socket))
      // Intentionally accept and never reply to ready.
    })
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(sockPath, () => resolve())
    })
    try {
      const started = Date.now()
      await expect(
        TokenizerSocketClient.connect(sockPath, { connectTimeoutMs: 150 }),
      ).rejects.toThrow(/Could not attach to tokenizer sidecar socket/)
      expect(Date.now() - started).toBeLessThan(1500)
    } finally {
      for (const s of openSockets) {
        s.destroy()
      }
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  })

  it('passes sidecar sampler_ipc_sock to aiah-kvm on CoW boot and never unlinks it on close', async () => {
    const dir = makeTempDir('aiah-cow-sidecar-')
    const controlSockPath = join(dir, 'control.sock')
    const samplerSockPath = join(dir, 'sidecar-sampler.sock')
    const guestDir = join(dir, 'guest')
    const modelPath = join(dir, 'model.gguf')
    const snapPath = join(dir, 'warm-v2.snap')
    const kvmBin = join(dir, 'aiah-kvm')
    const devKvm = join(dir, 'dev-kvm')
    const tokBin = join(dir, 'aiah-metal-tokenizer')
    writeFileSync(samplerSockPath, '')
    writeFileSync(modelPath, Buffer.alloc(4096, 0x11))
    writeFileSync(snapPath, Buffer.alloc(64, 0x22))
    writeFileSync(kvmBin, '#!/bin/sh\n')
    chmodSync(kvmBin, 0o755)
    writeFileSync(tokBin, '#!/bin/sh\n')
    chmodSync(tokBin, 0o755)
    writeFileSync(devKvm, '')
    const elfPath = join(guestDir, 'aiah-metal.elf')
    mkdirSync(guestDir, { recursive: true })
    writeFileSync(elfPath, Buffer.alloc(64, 0x33))

    const openSockets = new Set<Socket>()
    const server = createServer(socket => {
      openSockets.add(socket)
      socket.once('close', () => openSockets.delete(socket))
      let buf = ''
      socket.setEncoding('utf8')
      socket.on('data', chunk => {
        buf += chunk
        for (;;) {
          const nl = buf.indexOf('\n')
          if (nl === -1) {
            break
          }
          const line = buf.slice(0, nl)
          buf = buf.slice(nl + 1)
          const req = JSON.parse(line) as { op?: string }
          if (req.op === 'ready') {
            socket.write(
              `${JSON.stringify({
                ready: true,
                vocab_size: 248_320,
                eos_id: 248_044,
                eog_ids: [248_044],
                sampler_ipc_sock: samplerSockPath,
              })}\n`,
            )
          } else {
            socket.write(`${JSON.stringify({ ok: true })}\n`)
          }
        }
      })
    })

    await new Promise<void>((resolve, reject) => {
      server.once('error', reject)
      server.listen(controlSockPath, () => resolve())
    })

    const spawnedCalls: Array<{
      readonly cmd: string
      readonly args: readonly string[]
    }> = []
    let resolveKvmSpawned!: () => void
    const kvmSpawned = new Promise<void>(resolve => {
      resolveKvmSpawned = resolve
    })
    const fakeSpawn: SpawnLike = (
      cmd: string,
      args?: readonly string[],
      _options?: SpawnOptions,
    ): ChildProcess => {
      const argList = args ? [...args] : []
      spawnedCalls.push({ cmd, args: argList })
      const proc = new EventEmitter() as ChildProcess & {
        stdin: Writable
        stdout: PassThrough
        exitCode: number | null
        signalCode: NodeJS.Signals | null
        killed: boolean
        pid: number | undefined
      }
      proc.stdin = new Writable({
        write(_chunk, _enc, cb) {
          cb()
        },
      })
      proc.stdout = new PassThrough()
      proc.exitCode = null
      proc.signalCode = null
      proc.killed = false
      proc.pid = undefined
      proc.kill = (signal?: NodeJS.Signals | number): boolean => {
        proc.killed = true
        proc.signalCode = typeof signal === 'string' ? signal : 'SIGTERM'
        proc.stdout.end()
        proc.emit('exit', null, proc.signalCode)
        proc.emit('close', null, proc.signalCode)
        return true
      }
      if (cmd === kvmBin) {
        proc.stdout.write('Aiah Metal Guest ready (isa=avx2-f16c)\nready\n')
        resolveKvmSpawned()
      }
      return proc
    }

    try {
      const adapter = await MetalAdapter.create({
        guestDir,
        model: modelPath,
        tokenizerBin: tokBin,
        tokenizerSock: controlSockPath,
        kvmBin,
        devKvmPath: devKvm,
        snapshotCowPath: snapPath,
        startWarmGuest: true,
        deferWarmGuest: false,
        spawnImpl: fakeSpawn,
        env: {},
      })
      try {
        await kvmSpawned
        const kvmCall = spawnedCalls.find(c => c.cmd === kvmBin)
        expect(kvmCall).toBeDefined()
        const sockIdx = kvmCall!.args.indexOf('--sampler-ipc-sock')
        expect(sockIdx).toBeGreaterThanOrEqual(0)
        expect(kvmCall!.args[sockIdx + 1]).toBe(samplerSockPath)
        expect(spawnedCalls.some(c => c.cmd === tokBin)).toBe(false)
      } finally {
        await adapter.close()
      }
      // Sidecar owns samplerSockPath; adapter.close() must not unlink it.
      expect(existsSync(samplerSockPath)).toBe(true)
    } finally {
      for (const s of openSockets) {
        s.destroy()
      }
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  })
})

describe('Wave H #3: resolveRepackStorageArgs & openModelForKvm', () => {
  it('prefers --repack-cache over --repack-in-place and env vars', () => {
    const res = resolveRepackStorageArgs({
      modelPath: '/dev/shm/model.gguf',
      env: { AIAH_METAL_REPACK_IN_PLACE: '1' },
      repackInPlace: true,
      repackCache: '/dev/shm/model.repack',
      llamaServer: 'http://127.0.0.1:8080',
    })
    expect(res.repackCache).toBe('/dev/shm/model.repack')
    expect(res.repackInPlace).toBe(false)
    expect(res.args).toEqual(['--repack-cache', '/dev/shm/model.repack'])
  })

  it('disables --repack-in-place when sharing model with external HTTP llama-server', () => {
    const res = resolveRepackStorageArgs({
      modelPath: '/dev/shm/model.gguf',
      env: { AIAH_METAL_REPACK_IN_PLACE: '1' },
      repackInPlace: true,
      llamaServer: 'http://127.0.0.1:8080',
    })
    expect(res.repackInPlace).toBe(false)
    expect(res.args).toEqual([])
  })

  it('enables --repack-in-place when llama-server is a local binary (runs before aiah-kvm)', () => {
    const res = resolveRepackStorageArgs({
      modelPath: '/tmp/model.gguf',
      env: {},
      repackInPlace: true,
      llamaServer: '/usr/local/bin/llama-server',
    })
    expect(res.repackInPlace).toBe(true)
    expect(res.args).toEqual(['--repack-in-place'])
  })

  it('keeps --repack-in-place strictly opt-in for /dev/shm models to preserve 2 MiB anon_thp', () => {
    const defaultOff = resolveRepackStorageArgs({
      modelPath: '/dev/shm/gemma4.gguf',
      env: {},
      llamaServer: '/usr/local/bin/llama-server',
    })
    expect(defaultOff.repackInPlace).toBe(false)
    expect(defaultOff.args).toEqual([])

    const envOptIn = resolveRepackStorageArgs({
      modelPath: '/dev/shm/gemma4.gguf',
      env: { AIAH_METAL_REPACK_IN_PLACE: '1' },
      llamaServer: '/usr/local/bin/llama-server',
    })
    expect(envOptIn.repackInPlace).toBe(true)
    expect(envOptIn.args).toEqual(['--repack-in-place'])

    const flagOptOut = resolveRepackStorageArgs({
      modelPath: '/dev/shm/gemma4.gguf',
      env: { AIAH_METAL_REPACK_IN_PLACE: '1' },
      repackInPlace: false,
      llamaServer: '/usr/local/bin/llama-server',
    })
    expect(flagOptOut.repackInPlace).toBe(false)
    expect(flagOptOut.args).toEqual([])

    const envDisabled = resolveRepackStorageArgs({
      modelPath: '/dev/shm/gemma4.gguf',
      env: { AIAH_METAL_REPACK_IN_PLACE: '0' },
      llamaServer: '/usr/local/bin/llama-server',
    })
    expect(envDisabled.repackInPlace).toBe(false)
    expect(envDisabled.args).toEqual([])
  })

  it('opens writable models r+ and automatically falls back to r on read-only models', async () => {
    const dir = makeTempDir('aiah-repack-open-')
    const modelPath = join(dir, 'model.gguf')
    writeFileSync(modelPath, Buffer.alloc(64, 0xaa))

    const rw = await openModelForKvm(modelPath, true)
    try {
      expect(rw.writable).toBe(true)
    } finally {
      await rw.file.close()
    }

    chmodSync(modelPath, 0o444)
    try {
      const ro = await openModelForKvm(modelPath, true)
      try {
        // When running as root in some containers, r+ may still succeed; on
        // non-root hosts it falls back cleanly to read-only.
        expect(typeof ro.writable).toBe('boolean')
        if (process.getuid?.() !== 0) {
          expect(ro.writable).toBe(false)
        }
        expect(existsSync(modelPath)).toBe(true)
      } finally {
        await ro.file.close()
      }
    } finally {
      chmodSync(modelPath, 0o644)
    }
  })
})
