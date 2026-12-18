export type CacheCompressionMethod = 'gzip' | 'zstd-without-long'

export type CacheAccessMode = 'none' | 'read' | 'write' | 'write-only'
export type CacheOperation = 'restore' | 'save'

export interface CacheModeDecision {
  allowed: boolean
  mode: CacheAccessMode | undefined
}

export interface CacheServiceConfig {
  baseUrl: string
  token: string
}

export interface GetCacheEntryDownloadUrlRequest {
  key: string
  restore_keys?: string[] | undefined
  version: string
}

export interface CacheEntryDownloadUrlResult {
  matchedKey: string | undefined
  ok: boolean
  signedDownloadUrl: string | undefined
}

export interface CacheVersionOptions {
  compressionMethod?: CacheCompressionMethod | undefined
  crossOsArchive?: boolean | undefined
  platform?: NodeJS.Platform | undefined
}

export declare const CACHE_DOWNLOAD_TIMEOUT_MS: number

export declare function buildGetCacheEntryDownloadUrlRequest(
  key: string,
  restoreKeys: readonly string[],
  version: string,
): GetCacheEntryDownloadUrlRequest

export declare function cacheArchiveFileName(
  method: CacheCompressionMethod,
): string

export declare function cacheModeSkipReason(
  operation: CacheOperation,
): string | undefined

export declare function cacheTwirpPost(
  config: CacheServiceConfig,
  method: string,
  body: object,
): Promise<unknown>

export declare function cacheVersion(
  paths: readonly string[],
  options?: CacheVersionOptions | undefined,
): string

export declare function cacheWorkingDirectory(
  env?: Record<string, string | undefined>,
): string

export declare function createCacheScratchDirectory(
  env?: Record<string, string | undefined>,
): string

export declare function detectCompressionMethod(
  probeZstd?: (() => Promise<string>) | undefined,
): Promise<CacheCompressionMethod>

export declare function extractCacheArchive(
  archivePath: string,
  method: CacheCompressionMethod,
  paths: readonly string[],
  options?: { workingDirectory?: string; tempDirectory?: string },
): Promise<void>

export declare function isCacheMissResponse(thrown: unknown): boolean

export declare function readCacheServiceConfig(
  env?: Record<string, string | undefined>,
): CacheServiceConfig

export declare function readGetCacheEntryDownloadUrlResponse(
  json: unknown,
): CacheEntryDownloadUrlResult

export declare function removeArchiveQuietly(archivePath: string): void

export declare function resolveCacheMode(
  operation: CacheOperation,
): CacheModeDecision

export declare function restoreCache(
  paths: string[],
  primaryKey: string,
  restoreKeys?: string[] | undefined,
): Promise<string | undefined>

export declare function validateCacheKeySet(keys: readonly string[]): void

export declare function validateCachePaths(paths: readonly string[]): void
