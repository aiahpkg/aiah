/**
 * Runtime re-export shim for `.pulk/scripts/cache/client.mts`.
 *
 * Paired with `pulk-cache-client.d.mts` so `tsconfig.scripts.json` typechecks
 * Aiah's scripts against the cache client's public contract without crawling
 * into vendored `.pulk/scripts/**` internals (kept byte-identical to upstream
 * Pulk).
 */
export {
  CACHE_DOWNLOAD_TIMEOUT_MS,
  buildGetCacheEntryDownloadUrlRequest,
  cacheArchiveFileName,
  cacheModeSkipReason,
  cacheTwirpPost,
  cacheVersion,
  cacheWorkingDirectory,
  createCacheScratchDirectory,
  detectCompressionMethod,
  extractCacheArchive,
  isCacheMissResponse,
  readCacheServiceConfig,
  readGetCacheEntryDownloadUrlResponse,
  removeArchiveQuietly,
  resolveCacheMode,
  restoreCache,
  validateCacheKeySet,
  validateCachePaths,
} from '../../../.pulk/scripts/cache/client.mts'
