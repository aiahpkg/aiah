/**
 * @file Chrome built-in AI backend (headless bridge). Inside Chrome the
 *   runtime's `LanguageModel` global is used directly. In Node the backend
 *   launches REAL Google Chrome — Chromium builds lack
 *   `optimization_guide_internal` and cannot run the on-device model — with
 *   `--headless=new` via playwright-core and proxies the page's
 *   `LanguageModel` global across `page.evaluate`. Two first-class
 *   provisioning modes: system-Chrome mode clones the machine's
 *   already-downloaded model component into a aiah-owned profile with
 *   copy-on-write — zero weights download, the live Chrome profile is never
 *   written — and CI mode downloads the component once into a cacheable
 *   profile when downloads are explicitly allowed. Provisioning lives in
 *   `chrome-profile.mts`, the page proxy in `chrome-page.mts`.
 */

import {
  getLanguageModel,
  probeBuiltinAvailability,
} from '../builtin-availability.mts'
import {
  createPageBoundFactory,
  STREAM_BINDING_NAME,
  waitForModelReady,
} from './chrome-page.mts'
import { modelUnsupportedReason } from './chrome-models.mts'
import { assertChromeStorage } from './chrome/storage.mts'
import type { ReclaimChromeStorage } from './chrome/storage.mts'
import {
  chromeMissingReason,
  ensureBridgeProfile,
  findModelSource,
  isNodeRuntime,
  pathToFileUrl,
  readChromeMajorVersion,
  resolveBridgeConfig,
} from './chrome-profile.mts'
import type { LanguageModelLike } from '../types.mts'
import type {
  Bridge,
  ChromiumLauncherLike,
  StreamPayload,
  StreamQueue,
} from './chrome-page.mts'
import type { ChromeModelKey } from './chrome-models.mts'
import type { BackendAvailability, AiahBackend } from './types.mts'

export type {
  BrowserContextLike,
  ChromiumLauncherLike,
  PageLike,
} from './chrome-page.mts'
export {
  CHROME_MODELS,
  DEFAULT_CHROME_MODEL,
  AIAH_CHROME_ALLOW_DOWNLOAD_ENV_VAR,
  AIAH_CHROME_ENV_VAR,
  AIAH_CHROME_MODEL_ENV_VAR,
  AIAH_CHROME_USER_DATA_DIR_ENV_VAR,
} from './chrome-models.mts'
export { MODEL_COMPONENT_DIR } from './chrome-profile.mts'

/**
 * Playwright defaults that break the on-device model and must not reach
 * Chrome: `--disable-component-update` blocks local component adoption, and
 * background networking / field-trial config are load-bearing for component
 * plus model delivery.
 */
const IGNORED_DEFAULT_ARGS = [
  '--disable-background-networking',
  '--disable-component-update',
  '--disable-field-trial-config',
]

/**
 * Replacement for playwright's `--disable-features` switch, whose default
 * list includes the model-killing `OptimizationHints`: Chrome honors the last
 * occurrence, so appending this keeps the quiet-automation intent while
 * dropping the kill.
 */
const LAUNCH_ARGS = [
  '--disable-features=DialMediaRouteProvider,GlobalMediaControls,MediaRouter,Translate',
]

export const CHROME_BUILTIN_UNAVAILABLE_REASON =
  'chrome-builtin needs a LanguageModel global that reports available, ' +
  'or a Node runtime with Google Chrome to drive headlessly.'

export interface ChromeBuiltinOptions {
  /**
   * Allow the one-time in-CI model component download when no local model can
   * be cloned. The `AIAH_CHROME_ALLOW_DOWNLOAD` env var (`1`/`true`) is the
   * string form. Off by default: local runs must be zero-download.
   */
  allowDownload?: boolean | undefined
  /**
   * Google Chrome executable. Falls back to the `AIAH_CHROME` env var, then
   * per-OS well-known install paths. Must be real Chrome — Chromium builds
   * cannot run the on-device model.
   */
  chromePath?: string | undefined
  /**
   * Env source, `process.env` by default. Injectable for tests.
   */
  env?: Record<string, string | undefined> | undefined
  /**
   * Playwright-shaped launcher, `playwright-core`'s `chromium` by default.
   * Injectable for tests.
   */
  launcher?: ChromiumLauncherLike | undefined
  /**
   * Which model Chrome should load, defaulting to `geminiNano`. The
   * `AIAH_CHROME_MODEL` env var is the string form. Confirm what actually
   * answered with `detectModelName`.
   */
  model?: ChromeModelKey | undefined
  /**
   * How long to wait for the model to report `available` after launch.
   * Defaults to 2 minutes, or 30 minutes when downloads are allowed.
   */
  readyTimeoutMs?: number | undefined
  /**
   * Optional application-owned cleanup called when the selected profile's
   * filesystem is below Chrome's model floor. Aiah measures again after it
   * returns and launches Chrome only when the floor is met.
   */
  reclaimStorage?: ReclaimChromeStorage | undefined
  /**
   * The system Chrome user-data dir to clone the downloaded model from.
   * Defaults to the per-OS Google Chrome location. Only ever read.
   */
  systemChromeUserDataDir?: string | undefined
  /**
   * The aiah-owned Chrome profile the bridge launches with. Falls back to
   * the `AIAH_CHROME_USER_DATA_DIR` env var, then a per-user cache dir.
   * Persistent on purpose: first activation registers the model component
   * with one small keyless metadata exchange, and later launches work
   * offline.
   */
  userDataDir?: string | undefined
}

export interface ChromeBuiltinBackend extends AiahBackend {
  /**
   * Close the headless Chrome bridge if one was launched.
   */
  close(): Promise<void>
}

export function createChromeBuiltinBackend(
  options?: ChromeBuiltinOptions | undefined,
): ChromeBuiltinBackend {
  const opts = { __proto__: null, ...options } as ChromeBuiltinOptions
  let bridgePromise: Promise<Bridge> | undefined
  return {
    async availability(): Promise<BackendAvailability> {
      const probe = await probeBuiltinAvailability()
      if (probe.available) {
        return { available: true }
      }
      if (getLanguageModel() !== undefined) {
        return {
          available: false,
          reason:
            'the runtime LanguageModel global reports the model is not ' +
            'available on this device.',
        }
      }
      if (!isNodeRuntime()) {
        return { available: false, reason: CHROME_BUILTIN_UNAVAILABLE_REASON }
      }
      const config = await resolveBridgeConfig(opts)
      if (config.chromePath === undefined) {
        return { available: false, reason: chromeMissingReason(config) }
      }
      const unsupported = modelUnsupportedReason(
        config.model,
        await readChromeMajorVersion(config.chromePath),
        config.chromePath,
      )
      if (unsupported !== undefined) {
        return { available: false, reason: unsupported }
      }
      const source = await findModelSource(config)
      if (source.reason !== undefined) {
        return { available: false, reason: source.reason }
      }
      const { reason } = await loadLauncher(opts)
      if (reason !== undefined) {
        return { available: false, reason }
      }
      return { available: true }
    },
    async close(): Promise<void> {
      if (bridgePromise !== undefined) {
        const pending = bridgePromise
        bridgePromise = undefined
        const bridge = await pending.catch(() => undefined)
        await bridge?.close()
      }
    },
    async languageModel(): Promise<LanguageModelLike> {
      const model = getLanguageModel()
      if (model !== undefined) {
        return model
      }
      if (!isNodeRuntime()) {
        throw new Error(CHROME_BUILTIN_UNAVAILABLE_REASON)
      }
      bridgePromise ??= startBridge(opts)
      try {
        return createPageBoundFactory(await bridgePromise)
      } catch (error) {
        bridgePromise = undefined
        throw error
      }
    },
    name: 'chrome-builtin',
  }
}

export async function loadLauncher(options: ChromeBuiltinOptions): Promise<{
  launcher?: ChromiumLauncherLike | undefined
  reason?: string | undefined
}> {
  const opts = { __proto__: null, ...options } as ChromeBuiltinOptions
  if (opts.launcher !== undefined) {
    return { launcher: opts.launcher }
  }
  try {
    const playwright = await import('playwright-core')
    // Structural narrowing: playwright's Page/BrowserContext carry far more
    // surface than the bridge drives.
    return {
      launcher: playwright.chromium as unknown as ChromiumLauncherLike,
    }
  } catch {
    return {
      reason:
        'playwright-core is not installed; add it to drive headless Chrome ' +
        'from Node.',
    }
  }
}

export async function startBridge(
  options: ChromeBuiltinOptions,
): Promise<Bridge> {
  const opts = { __proto__: null, ...options } as ChromeBuiltinOptions
  const config = await resolveBridgeConfig(opts)
  if (config.chromePath === undefined) {
    throw new Error(chromeMissingReason(config))
  }
  const unsupported = modelUnsupportedReason(
    config.model,
    await readChromeMajorVersion(config.chromePath),
    config.chromePath,
  )
  if (unsupported !== undefined) {
    throw new Error(unsupported)
  }
  const source = await findModelSource(config)
  if (source.reason !== undefined) {
    throw new Error(source.reason)
  }
  const { launcher, reason } = await loadLauncher(opts)
  if (launcher === undefined) {
    throw new Error(reason)
  }
  const bridgePagePath = await ensureBridgeProfile(config, source)
  await assertChromeStorage(config.userDataDir, source, opts.reclaimStorage)
  const context = await launcher.launchPersistentContext(config.userDataDir, {
    args: LAUNCH_ARGS,
    executablePath: config.chromePath,
    headless: true,
    ignoreDefaultArgs: IGNORED_DEFAULT_ARGS,
  })
  const streams = new Map<number, StreamQueue>()
  try {
    const page = await context.newPage()
    await page.exposeFunction(STREAM_BINDING_NAME, (payload: StreamPayload) => {
      streams.get(payload.streamId)?.push(payload)
    })
    // file:// is a secure context; the Prompt API is not exposed on
    // about:blank or data: URLs.
    await page.goto(pathToFileUrl(bridgePagePath))
    await waitForModelReady(page, {
      allowDownload: config.allowDownload,
      readyTimeoutMs: opts.readyTimeoutMs,
      userDataDir: config.userDataDir,
    })
    return {
      async close(): Promise<void> {
        for (const [streamId, queue] of streams) {
          queue.close({ error: 'Chrome bridge closed', streamId })
        }
        streams.clear()
        await context.close()
      },
      page,
      streams,
    }
  } catch (error) {
    await context.close().catch(() => undefined)
    throw error
  }
}

export {
  wrapNativeChromeFactory,
  wrapNativeChromeSession,
} from './chrome/native.mts'
