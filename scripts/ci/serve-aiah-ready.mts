import { spawn } from 'node:child_process'
import { closeSync, openSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { parseArgs } from 'node:util'

import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'
import { REPO_ROOT } from '../paths/root.mts'

export interface ServeReadyOptions {
  readonly endpoint: string
  readonly port: number
  readonly logFile: string
  readonly pidFile: string
  readonly verifyModel?: string | undefined
  readonly maxAttempts: number
  readonly intervalMs: number
}

function sleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms))
}

async function fetchOk(
  url: string,
  timeoutMs: number,
): Promise<Response | undefined> {
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) })
    return res.ok ? res : undefined
  } catch {
    return undefined
  }
}

export async function startAndWaitAiahServer(
  options: ServeReadyOptions,
  env: NodeJS.ProcessEnv = process.env,
  root = REPO_ROOT,
): Promise<{ pid: number; readyUrl: string }> {
  const llamaUrl = options.endpoint.replace(/\/v1$/, '')
  const logFd = openSync(options.logFile, 'w')
  const child = spawn(
    process.execPath,
    [
      'src/cli.mts',
      'serve',
      '--backend',
      'llama-server',
      '--port',
      String(options.port),
    ],
    {
      cwd: root,
      env: { ...env, AIAH_LLAMA_URL: llamaUrl },
      detached: true,
      stdio: ['ignore', logFd, logFd],
    },
  )
  closeSync(logFd)
  if (!child.pid) {
    throw new Error('Failed to spawn Aiah serve process.')
  }
  writeFileSync(options.pidFile, `${child.pid}\n`, 'utf8')
  child.unref()

  const baseUrl = `http://127.0.0.1:${options.port}`
  const readyUrl = `${baseUrl}/ready`
  let ready = false
  for (let i = 0; i < options.maxAttempts; i += 1) {
    if (await fetchOk(readyUrl, 2000)) {
      ready = true
      break
    }
    await sleep(options.intervalMs)
  }
  if (!ready) {
    const finalRes = await fetchOk(readyUrl, 5000)
    if (!finalRes) {
      throw new Error(`Aiah server did not become ready at ${readyUrl}.`)
    }
  }

  if (options.verifyModel) {
    const modelsRes = await fetch(`${baseUrl}/v1/models`, {
      signal: AbortSignal.timeout(5000),
    })
    if (!modelsRes.ok) {
      throw new Error(
        `GET ${baseUrl}/v1/models returned HTTP ${modelsRes.status}.`,
      )
    }
    const payload = (await modelsRes.json()) as {
      data?: Array<{ id?: unknown }>
    }
    const hasModel = Boolean(
      payload.data?.some(entry => entry.id === options.verifyModel),
    )
    if (!hasModel) {
      throw new Error(
        `Expected model "${options.verifyModel}" in ${baseUrl}/v1/models response.`,
      )
    }
  }

  return { pid: child.pid, readyUrl }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'CI workflow helper for pullfrog.yml and ship-repair.yml: start Aiah serve in background, wait for /ready, and optionally verify /v1/models.',
  help: 'Usage: node scripts/ci/serve-aiah-ready.mts [--port 8402] [--log-name aiah-serve] [--verify-model llama-server] [--dry-run] [--json]',
  category: 'pullfrog',
  tags: ['ci', 'serve', 'ready', 'pullfrog', 'ship-repair'],
  json: 'native',
  mutates: true,
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      port: { type: 'string', default: '8402' },
      'log-name': { type: 'string', default: 'aiah-serve' },
      'verify-model': { type: 'string' },
      'dry-run': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })
  if (!/^\d+$/.test(values.port)) {
    throw new Error(`Invalid --port "${values.port}"; expected 1..65535.`)
  }
  const port = Number.parseInt(values.port, 10)
  if (!Number.isInteger(port) || port < 1 || port > 65_535) {
    throw new Error(`Invalid --port "${values.port}"; expected 1..65535.`)
  }
  const runnerTemp = process.env.RUNNER_TEMP || '/tmp'
  const logFile = path.join(runnerTemp, `${values['log-name']}.log`)
  const pidFile = path.join(runnerTemp, `${values['log-name']}.pid`)
  const endpoint = process.env.ENDPOINT || process.env.GEMMA_ENDPOINT || ''

  if (values['dry-run']) {
    const payload = {
      ok: true,
      dryRun: true,
      port,
      logFile,
      pidFile,
      ...(values['verify-model']
        ? { verifyModel: values['verify-model'] }
        : {}),
    }
    process.stdout.write(
      values.json
        ? `${JSON.stringify(payload, null, 2)}\n`
        : `[dry-run] Would start Aiah server on port ${port} (${logFile})\n`,
    )
    return 0
  }

  const res = await startAndWaitAiahServer({
    endpoint,
    port,
    logFile,
    pidFile,
    verifyModel: values['verify-model'],
    maxAttempts: 300,
    intervalMs: 50,
  })
  if (values.json) {
    process.stdout.write(`${JSON.stringify({ ok: true, ...res }, null, 2)}\n`)
  }
  return 0
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
