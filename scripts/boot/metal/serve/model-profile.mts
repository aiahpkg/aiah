const LOW_RAM_BYTES = 64 * 1024 * 1024
const LOW_RAM_BELOW_4G = 2048 * 1024 * 1024
const CACHE_ALIAS_BYTES = LOW_RAM_BELOW_4G - LOW_RAM_BYTES
const PAGE_BYTES = 4096
const HIGH_MODEL_BASE_BYTES = 0x1_00_00_00_00
const DEFAULT_MODEL_WINDOW_BYTES = 12 * 1024 ** 3
const DEFAULT_DRAFT_MODEL_BASE = 0x4_00_00_00_00
const DEFAULT_DRAFT_CACHE_BASE = 0x4_40_00_00_00

export type ModelFamilyId = 'qwen35' | 'gemma4' | 'moe'

export type Qwen35QuantId = 'q6_k' | 'q5_k_m' | 'q4_k_m'

export interface Qwen35QuantProfile {
  readonly id: Qwen35QuantId
  readonly label: string
  readonly prefixCacheAbi: string
  readonly hfRepo: string
  readonly hfRevision: string
  readonly ggufFilename: string
  readonly ggufFilenamePattern: RegExp
  readonly pinFilename: string
  readonly approxModelBytes: number
  readonly pinnedModelDigest: string | null
  readonly isProductionDefault: boolean
}

export type Qwen35MtpQuantId = 'q6k' | 'q4k_ffn' | 'q4km' | 'q4k'

export interface Qwen35MtpQuantProfile {
  readonly id: Qwen35MtpQuantId
  readonly label: string
  readonly packFlag: '--q6k' | '--q4k-ffn' | '--q4km' | '--q4k'
  readonly weightType: number
  readonly q6kMask: number
  readonly expectedBinBytes: number
  readonly isProductionDefault: boolean
}

export type MoeRouterGating = 'softmax' | 'sigmoid'

export interface MoeProfileConfig {
  readonly numExperts: number
  readonly activeExperts: number
  readonly expertFfnDim: number
  readonly sharedExpertDim: number
  readonly routerGating: MoeRouterGating
  readonly normTopkProb: boolean
  readonly hasRouterBias: boolean
  readonly maxModelBytes: number
}

export interface RamResidentMoeBudgetOptions {
  readonly context?: number | undefined
  readonly modelBytes?: number | undefined
  readonly freeRunnerRamBytes?: number | undefined
  readonly includeDraft?: boolean | undefined
}

export interface RamResidentMoeBudget {
  readonly modelBytes: number
  readonly modelWindowBytes: number
  readonly cacheBytes: number
  readonly draftBytes: number
  readonly totalBytes: number
  readonly fitsModelWindow: boolean
  readonly fitsRunnerRam: boolean
  readonly fits: boolean
  readonly headroomWindowBytes: number
  readonly headroomRunnerRamBytes: number | null
}

export interface MtpProfileConfig {
  readonly hidden: number
  readonly heads: number
  readonly kvHeads: number
  readonly headDim: number
  readonly kvDim: number
  readonly dynSlots: number
  readonly embdRowBytes: number
  readonly bitmapBytes: number
  readonly ramCacheSlots: number
  readonly ramCacheMaxTokens: number
  readonly ramSlotKvStride: number
  readonly ramSlotKvBytes: number
  readonly ramSlotLastHBytes: number
  readonly draftCacheBytes: number
  readonly expectedBinBytes: number
  readonly weightType: number
  readonly q6kMask: number
}

export interface CacheLayoutProfile {
  readonly fullLayers: number
  readonly localLayers: number
  readonly attnHeads: number
  readonly kvHeads: number
  readonly headDim: number
  readonly kvDim: number
  readonly localCheckpointBytes: number
  readonly localStateCopies: number
  readonly specScratchBytes: number
  readonly ramCacheSlots: number
  readonly ramCacheMaxTokens: number
  readonly ramSlotKvStride: number
  readonly ramSlotKvBytes: number
  readonly ramSlotBytes: number
  readonly ramSlotIds: readonly number[]
  readonly headSliceCount: number
  readonly headRowBytes: number
}

export interface ModelFamilyProfile {
  readonly id: ModelFamilyId
  readonly kernelFamilyId: number
  readonly displayName: string
  readonly architectures: readonly string[]
  readonly context: number
  readonly defaultContext: number
  readonly vocabSize: number
  readonly prefixCacheAbi: string
  readonly prefixCheckpointTokens: number
  readonly defaultStopTokenIds: ReadonlySet<number>
  readonly defaultEndoftextTokenId: number
  readonly defaultEndoftextText: string
  readonly thinkStartTag: string | null
  readonly thinkEndTag: string | null
  readonly defaultEndThinkTokenId: number | null
  readonly pinnedModelDigest: string | null
  readonly modelWindowBytes: number
  readonly draftModelBase: number
  readonly draftCacheBase: number
  readonly cache: CacheLayoutProfile
  readonly mtp: MtpProfileConfig | null
  readonly moe: MoeProfileConfig | null
}

const QWEN35_VOCAB = 248_320
const QWEN35_FULL_LAYERS = 8
const QWEN35_LOCAL_LAYERS = 24
const QWEN35_ATTN_HEADS = 16
const QWEN35_KV_HEADS = 4
const QWEN35_HEAD_DIM = 256
const QWEN35_KV_DIM = QWEN35_KV_HEADS * QWEN35_HEAD_DIM
const QWEN35_SSM_CONV_DIM = 8192
const QWEN35_SPEC_ROLLBACK_SLOTS = 12
const QWEN35_LOCAL_CHECKPOINT_BYTES =
  (QWEN35_LOCAL_LAYERS * 32 * 128 * 128 +
    QWEN35_LOCAL_LAYERS * 3 * QWEN35_SSM_CONV_DIM) *
  4
const QWEN35_SPEC_QKV_BYTES =
  QWEN35_LOCAL_LAYERS * QWEN35_SPEC_ROLLBACK_SLOTS * QWEN35_SSM_CONV_DIM * 4
const QWEN35_RAM_CACHE_SLOTS = 8
const QWEN35_RAM_CACHE_MAX_TOKENS = 1024
const QWEN35_RAM_SLOT_KV_STRIDE =
  QWEN35_RAM_CACHE_MAX_TOKENS * QWEN35_KV_DIM * 2
const QWEN35_RAM_SLOT_KV_BYTES =
  QWEN35_FULL_LAYERS * 2 * QWEN35_RAM_SLOT_KV_STRIDE
const QWEN35_RAM_SLOT_BYTES =
  QWEN35_RAM_SLOT_KV_BYTES + QWEN35_LOCAL_CHECKPOINT_BYTES
const QWEN35_MTP_HIDDEN = 2560
const QWEN35_MTP_RAM_SLOT_KV_STRIDE =
  QWEN35_RAM_CACHE_MAX_TOKENS * QWEN35_KV_DIM * 2

export const QWEN35_PROFILE: ModelFamilyProfile = Object.freeze({
  id: 'qwen35',
  kernelFamilyId: 1,
  displayName: 'Qwen3.5-4B',
  architectures: Object.freeze(['qwen35', 'qwen3_5', 'qwen3.5']),
  context: 32_768,
  defaultContext: 4096,
  vocabSize: QWEN35_VOCAB,
  prefixCacheAbi: 'qwen35-4b-q6_k-prefix-v5',
  prefixCheckpointTokens: 16,
  defaultStopTokenIds: new Set([1, 50, 106, 248_044, 248_046]),
  defaultEndoftextTokenId: 248_044,
  defaultEndoftextText: '<|endoftext|>',
  thinkStartTag: '<think>',
  thinkEndTag: '</think>',
  defaultEndThinkTokenId: 248_069,
  pinnedModelDigest:
    'fdedd781c9ce676ab66b018ca247ff78e8a33c98098a822c1e2d5075e7718f66',
  modelWindowBytes: DEFAULT_MODEL_WINDOW_BYTES,
  draftModelBase: DEFAULT_DRAFT_MODEL_BASE,
  draftCacheBase: DEFAULT_DRAFT_CACHE_BASE,
  cache: Object.freeze({
    fullLayers: QWEN35_FULL_LAYERS,
    localLayers: QWEN35_LOCAL_LAYERS,
    attnHeads: QWEN35_ATTN_HEADS,
    kvHeads: QWEN35_KV_HEADS,
    headDim: QWEN35_HEAD_DIM,
    kvDim: QWEN35_KV_DIM,
    localCheckpointBytes: QWEN35_LOCAL_CHECKPOINT_BYTES,
    localStateCopies: 3,
    specScratchBytes: QWEN35_SPEC_QKV_BYTES * 2,
    ramCacheSlots: QWEN35_RAM_CACHE_SLOTS,
    ramCacheMaxTokens: QWEN35_RAM_CACHE_MAX_TOKENS,
    ramSlotKvStride: QWEN35_RAM_SLOT_KV_STRIDE,
    ramSlotKvBytes: QWEN35_RAM_SLOT_KV_BYTES,
    ramSlotBytes: QWEN35_RAM_SLOT_BYTES,
    ramSlotIds: Object.freeze(
      Array.from({ length: QWEN35_RAM_CACHE_SLOTS }, (_, index) => index + 1),
    ),
    headSliceCount: QWEN35_FULL_LAYERS * 2 * QWEN35_KV_HEADS,
    headRowBytes: QWEN35_HEAD_DIM * 2,
  }),
  mtp: Object.freeze({
    hidden: QWEN35_MTP_HIDDEN,
    heads: QWEN35_ATTN_HEADS,
    kvHeads: QWEN35_KV_HEADS,
    headDim: QWEN35_HEAD_DIM,
    kvDim: QWEN35_KV_DIM,
    dynSlots: 1040,
    embdRowBytes: Math.trunc(QWEN35_MTP_HIDDEN / 256) * 210,
    bitmapBytes: Math.floor((QWEN35_VOCAB + 7) / 8),
    ramCacheSlots: QWEN35_RAM_CACHE_SLOTS,
    ramCacheMaxTokens: QWEN35_RAM_CACHE_MAX_TOKENS,
    ramSlotKvStride: QWEN35_MTP_RAM_SLOT_KV_STRIDE,
    ramSlotKvBytes: 2 * QWEN35_MTP_RAM_SLOT_KV_STRIDE,
    ramSlotLastHBytes: QWEN35_MTP_HIDDEN * 2,
    draftCacheBytes: 1024 * 1024 * 1024,
    expectedBinBytes: 98_975_744,
    weightType: 14, // GGML_TYPE_Q6_K
    q6kMask: 0,
  }),
  moe: null,
})

const GEMMA4_FULL_LAYERS = 3
const GEMMA4_LOCAL_LAYERS = 12
const GEMMA4_ATTN_HEADS = 8
const GEMMA4_KV_HEADS = 1
const GEMMA4_HEAD_DIM = 512
const GEMMA4_KV_DIM = GEMMA4_KV_HEADS * GEMMA4_HEAD_DIM
const GEMMA4_LOCAL_WINDOW = 512
const GEMMA4_LOCAL_DIM = 256
const GEMMA4_LOCAL_CHECKPOINT_BYTES =
  2 * GEMMA4_LOCAL_LAYERS * GEMMA4_LOCAL_WINDOW * GEMMA4_LOCAL_DIM * 4

export const GEMMA4_PROFILE: ModelFamilyProfile = Object.freeze({
  id: 'gemma4',
  kernelFamilyId: 2,
  displayName: 'Gemma 4 E2B',
  architectures: Object.freeze(['gemma4', 'gemma4e']),
  context: 32_768,
  defaultContext: 4096,
  vocabSize: 262_144,
  prefixCacheAbi: 'gemma4-e2b-prefix-v1',
  prefixCheckpointTokens: 16,
  defaultStopTokenIds: new Set([1, 50, 106]),
  defaultEndoftextTokenId: 1,
  defaultEndoftextText: '<eos>',
  thinkStartTag: null,
  thinkEndTag: null,
  defaultEndThinkTokenId: null,
  pinnedModelDigest: null,
  modelWindowBytes: DEFAULT_MODEL_WINDOW_BYTES,
  draftModelBase: DEFAULT_DRAFT_MODEL_BASE,
  draftCacheBase: DEFAULT_DRAFT_CACHE_BASE,
  cache: Object.freeze({
    fullLayers: GEMMA4_FULL_LAYERS,
    localLayers: GEMMA4_LOCAL_LAYERS,
    attnHeads: GEMMA4_ATTN_HEADS,
    kvHeads: GEMMA4_KV_HEADS,
    headDim: GEMMA4_HEAD_DIM,
    kvDim: GEMMA4_KV_DIM,
    localCheckpointBytes: GEMMA4_LOCAL_CHECKPOINT_BYTES,
    localStateCopies: 2,
    specScratchBytes: 0,
    ramCacheSlots: 0,
    ramCacheMaxTokens: 0,
    ramSlotKvStride: 0,
    ramSlotKvBytes: 0,
    ramSlotBytes: 0,
    ramSlotIds: Object.freeze([]),
    headSliceCount: GEMMA4_FULL_LAYERS * 2 * GEMMA4_KV_HEADS,
    headRowBytes: GEMMA4_HEAD_DIM * 2,
  }),
  mtp: null,
  moe: null,
})

const MOE_FULL_LAYERS = 16
const MOE_ATTN_HEADS = 16
const MOE_KV_HEADS = 16
const MOE_HEAD_DIM = 128
const MOE_KV_DIM = MOE_KV_HEADS * MOE_HEAD_DIM

export const MOE_PROFILE: ModelFamilyProfile = Object.freeze({
  id: 'moe',
  kernelFamilyId: 3,
  displayName: 'OLMoE-1B-7B / Qwen3-MoE',
  architectures: Object.freeze([
    'olmoe',
    'qwen3moe',
    'qwen3_moe',
    'qwen35moe',
    'moe',
  ]),
  context: 4096,
  defaultContext: 4096,
  vocabSize: 50_304,
  prefixCacheAbi: 'moe-ram-v1',
  prefixCheckpointTokens: 16,
  defaultStopTokenIds: new Set([50_279, 151_645, 151_643]),
  defaultEndoftextTokenId: 50_279,
  defaultEndoftextText: '<|endoftext|>',
  thinkStartTag: null,
  thinkEndTag: null,
  defaultEndThinkTokenId: null,
  pinnedModelDigest: null,
  modelWindowBytes: DEFAULT_MODEL_WINDOW_BYTES,
  draftModelBase: DEFAULT_DRAFT_MODEL_BASE,
  draftCacheBase: DEFAULT_DRAFT_CACHE_BASE,
  cache: Object.freeze({
    fullLayers: MOE_FULL_LAYERS,
    localLayers: 0,
    attnHeads: MOE_ATTN_HEADS,
    kvHeads: MOE_KV_HEADS,
    headDim: MOE_HEAD_DIM,
    kvDim: MOE_KV_DIM,
    localCheckpointBytes: 0,
    localStateCopies: 0,
    specScratchBytes: 0,
    ramCacheSlots: 0,
    ramCacheMaxTokens: 0,
    ramSlotKvStride: 0,
    ramSlotKvBytes: 0,
    ramSlotBytes: 0,
    ramSlotIds: Object.freeze([]),
    headSliceCount: MOE_FULL_LAYERS * 2 * MOE_KV_HEADS,
    headRowBytes: MOE_HEAD_DIM * 2,
  }),
  mtp: null,
  moe: Object.freeze({
    numExperts: 64,
    activeExperts: 8,
    expertFfnDim: 1024,
    sharedExpertDim: 0,
    routerGating: 'softmax',
    normTopkProb: false,
    hasRouterBias: false,
    maxModelBytes: 6 * 1024 ** 3,
  }),
})

export const MODEL_FAMILY_PROFILES: Readonly<
  Record<ModelFamilyId, ModelFamilyProfile>
> = Object.freeze({
  qwen35: QWEN35_PROFILE,
  gemma4: GEMMA4_PROFILE,
  moe: MOE_PROFILE,
})

export const DEFAULT_MODEL_FAMILY_PROFILE: ModelFamilyProfile = QWEN35_PROFILE

const QWEN35_HF_REPO = 'unsloth/Qwen3.5-4B-GGUF'
const QWEN35_HF_REVISION = 'e87f176479d0855a907a41277aca2f8ee7a09523'

export const DEFAULT_QWEN35_QUANT_ID: Qwen35QuantId = 'q6_k'

export const QWEN35_QUANT_PROFILES: Readonly<
  Record<Qwen35QuantId, Qwen35QuantProfile>
> = Object.freeze({
  q6_k: Object.freeze({
    id: 'q6_k',
    label: 'Q6_K',
    prefixCacheAbi: QWEN35_PROFILE.prefixCacheAbi,
    hfRepo: QWEN35_HF_REPO,
    hfRevision: QWEN35_HF_REVISION,
    ggufFilename: 'Qwen3.5-4B-Q6_K.gguf',
    ggufFilenamePattern: /q6_k\.gguf$/i,
    pinFilename: 'model.pin',
    approxModelBytes: 3_565_200_000,
    pinnedModelDigest: QWEN35_PROFILE.pinnedModelDigest,
    isProductionDefault: true,
  }),
  q5_k_m: Object.freeze({
    id: 'q5_k_m',
    label: 'Q5_K_M',
    prefixCacheAbi: 'qwen35-4b-q5_k_m-prefix-v5',
    hfRepo: QWEN35_HF_REPO,
    hfRevision: QWEN35_HF_REVISION,
    ggufFilename: 'Qwen3.5-4B-Q5_K_M.gguf',
    ggufFilenamePattern: /q5_k_m\.gguf$/i,
    pinFilename: 'model.q5_k_m.pin',
    approxModelBytes: 3_143_656_608,
    pinnedModelDigest:
      '8814232b85594dcd46c50e5b8b29324a7efe9e746edbe8a3d1df3d3fce7aad39',
    isProductionDefault: false,
  }),
  q4_k_m: Object.freeze({
    id: 'q4_k_m',
    label: 'Q4_K_M',
    prefixCacheAbi: 'qwen35-4b-q4_k_m-prefix-v5',
    hfRepo: QWEN35_HF_REPO,
    hfRevision: QWEN35_HF_REVISION,
    ggufFilename: 'Qwen3.5-4B-Q4_K_M.gguf',
    ggufFilenamePattern: /q4_k_m\.gguf$/i,
    pinFilename: 'model.q4_k_m.pin',
    approxModelBytes: 2_740_937_888,
    pinnedModelDigest:
      '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4',
    isProductionDefault: false,
  }),
})

export const DEFAULT_QWEN35_MTP_QUANT_ID: Qwen35MtpQuantId = 'q6k'

export const QWEN35_MTP_QUANT_PROFILES: Readonly<
  Record<Qwen35MtpQuantId, Qwen35MtpQuantProfile>
> = Object.freeze({
  q6k: Object.freeze({
    id: 'q6k',
    label: 'Q6_K',
    packFlag: '--q6k',
    weightType: 14, // GGML_TYPE_Q6_K
    q6kMask: 0x00,
    expectedBinBytes: 98_975_744,
    isProductionDefault: true,
  }),
  q4k_ffn: Object.freeze({
    id: 'q4k_ffn',
    label: 'Q4_K FFN + Q6_K Attn/FC',
    packFlag: '--q4k-ffn',
    weightType: 12, // GGML_TYPE_Q4_K
    q6kMask: 0x1f, // bits 0..4 (fc, q, k, v, o) = Q6_K; bits 5..7 (gate, up, down) = Q4_K
    expectedBinBytes: 80_728_064,
    isProductionDefault: false,
  }),
  q4km: Object.freeze({
    id: 'q4km',
    label: 'Q4_K_M',
    packFlag: '--q4km',
    weightType: 12, // GGML_TYPE_Q4_K
    q6kMask: 0x8d,
    expectedBinBytes: 78_700_544,
    isProductionDefault: false,
  }),
  q4k: Object.freeze({
    id: 'q4k',
    label: 'Q4_K',
    packFlag: '--q4k',
    weightType: 12, // GGML_TYPE_Q4_K
    q6kMask: 0x00,
    expectedBinBytes: 67_887_104,
    isProductionDefault: false,
  }),
})

export function tryResolveQwen35MtpQuantProfile(
  quant?: string | null,
): Qwen35MtpQuantProfile | null {
  if (quant === undefined || quant === null) {
    return null
  }
  const normalized = quant.trim().toLowerCase().replaceAll('-', '_')
  if (normalized.length === 0) {
    return null
  }
  if (normalized === 'q6k' || normalized === 'q6_k') {
    return QWEN35_MTP_QUANT_PROFILES.q6k
  }
  if (normalized === 'q4k_ffn' || normalized === 'q4_k_ffn') {
    return QWEN35_MTP_QUANT_PROFILES.q4k_ffn
  }
  if (normalized === 'q4km' || normalized === 'q4_k_m') {
    return QWEN35_MTP_QUANT_PROFILES.q4km
  }
  if (normalized === 'q4k' || normalized === 'q4_k') {
    return QWEN35_MTP_QUANT_PROFILES.q4k
  }
  return null
}

export function resolveQwen35MtpQuantProfile(
  quant?: string | null,
): Qwen35MtpQuantProfile {
  if (quant === undefined || quant === null || quant.trim().length === 0) {
    return QWEN35_MTP_QUANT_PROFILES[DEFAULT_QWEN35_MTP_QUANT_ID]
  }
  const resolved = tryResolveQwen35MtpQuantProfile(quant)
  if (resolved !== null) {
    return resolved
  }
  const supported = Object.keys(QWEN35_MTP_QUANT_PROFILES).join(', ')
  throw new Error(
    `Unsupported Qwen3.5 MTP quant profile: "${quant}" (supported: ${supported})`,
  )
}

export function applyQwen35MtpQuantProfile(
  profile: ModelFamilyProfile,
  mtpQuant?: string | null,
): ModelFamilyProfile {
  if (profile.id !== 'qwen35' || profile.mtp === null) {
    return profile
  }
  const resolved = resolveQwen35MtpQuantProfile(mtpQuant)
  if (
    resolved.weightType === profile.mtp.weightType &&
    resolved.q6kMask === profile.mtp.q6kMask &&
    resolved.expectedBinBytes === profile.mtp.expectedBinBytes
  ) {
    return profile
  }
  return Object.freeze({
    ...profile,
    mtp: Object.freeze({
      ...profile.mtp,
      weightType: resolved.weightType,
      q6kMask: resolved.q6kMask,
      expectedBinBytes: resolved.expectedBinBytes,
    }),
  })
}

export function tryResolveQwen35QuantProfile(
  quant?: string | null,
): Qwen35QuantProfile | null {
  if (quant === undefined || quant === null) {
    return null
  }
  const normalized = quant.trim().toLowerCase().replaceAll('-', '_')
  if (normalized.length === 0) {
    return null
  }
  if (
    normalized === 'q6_k' ||
    normalized === 'q5_k_m' ||
    normalized === 'q4_k_m'
  ) {
    return QWEN35_QUANT_PROFILES[normalized]
  }
  return null
}

export function resolveQwen35QuantProfile(
  quant?: string | null,
): Qwen35QuantProfile {
  if (quant === undefined || quant === null || quant.trim().length === 0) {
    return QWEN35_QUANT_PROFILES[DEFAULT_QWEN35_QUANT_ID]
  }
  const resolved = tryResolveQwen35QuantProfile(quant)
  if (resolved !== null) {
    return resolved
  }
  const supported = Object.keys(QWEN35_QUANT_PROFILES).join(', ')
  throw new Error(
    `Unsupported Qwen3.5 quant profile: "${quant}" (supported: ${supported})`,
  )
}

export function resolveQwen35QuantPinFilename(quant?: string | null): string {
  return resolveQwen35QuantProfile(quant).pinFilename
}

export function applyQwen35QuantProfile(
  profile: ModelFamilyProfile,
  quant?: string | null,
): ModelFamilyProfile {
  if (profile.id !== 'qwen35') {
    return profile
  }
  const resolved = resolveQwen35QuantProfile(quant)
  if (resolved.isProductionDefault) {
    return profile
  }
  return Object.freeze({
    ...profile,
    displayName: `${profile.displayName} (${resolved.label})`,
    prefixCacheAbi: resolved.prefixCacheAbi,
    pinnedModelDigest: resolved.pinnedModelDigest,
  })
}

export function tryResolveModelFamilyProfile(
  familyOrArch?: string | null,
): ModelFamilyProfile | null {
  if (familyOrArch === undefined || familyOrArch === null) {
    return null
  }
  const normalized = familyOrArch.trim().toLowerCase()
  if (normalized.length === 0) {
    return null
  }
  for (const profile of Object.values(MODEL_FAMILY_PROFILES)) {
    if (
      profile.id === normalized ||
      profile.architectures.some(arch => arch.toLowerCase() === normalized)
    ) {
      return profile
    }
  }
  return null
}

export function resolveModelFamilyProfile(
  familyOrArch?: string | null,
): ModelFamilyProfile {
  if (
    familyOrArch === undefined ||
    familyOrArch === null ||
    familyOrArch.trim().length === 0
  ) {
    return DEFAULT_MODEL_FAMILY_PROFILE
  }
  const resolved = tryResolveModelFamilyProfile(familyOrArch)
  if (resolved !== null) {
    return resolved
  }
  const supported = Object.keys(MODEL_FAMILY_PROFILES).join(', ')
  throw new Error(
    `Unsupported metal model family or architecture: "${familyOrArch}" (supported: ${supported})`,
  )
}

export function profileTotalCacheBytes(
  context: number,
  profile: ModelFamilyProfile = DEFAULT_MODEL_FAMILY_PROFILE,
): number {
  const { cache } = profile
  const kvBytes = cache.fullLayers * 2 * context * cache.kvDim * 2
  return (
    kvBytes +
    cache.localCheckpointBytes * cache.localStateCopies +
    cache.attnHeads * context * 4 +
    cache.specScratchBytes
  )
}

export function profileRamSlotStorageOffset(
  context: number,
  slotId: number,
  profile: ModelFamilyProfile = DEFAULT_MODEL_FAMILY_PROFILE,
): number | null {
  const { cache } = profile
  if (
    cache.ramCacheSlots <= 0 ||
    !Number.isInteger(slotId) ||
    slotId < 1 ||
    slotId > cache.ramCacheSlots
  ) {
    return null
  }
  const base = profileTotalCacheBytes(context, profile)
  if (
    base + cache.ramCacheSlots * cache.ramSlotBytes >
    CACHE_ALIAS_BYTES - PAGE_BYTES
  ) {
    return null
  }
  return base + (slotId - 1) * cache.ramSlotBytes
}

function isNonNegativeFinite(value: number): boolean {
  return Number.isFinite(value) && value >= 0
}

function resolveDraftBudgetBytes(
  profile: ModelFamilyProfile,
  includeDraft: boolean | undefined,
): number {
  if (includeDraft === false || profile.mtp === null) {
    return 0
  }
  return profile.mtp.expectedBinBytes + profile.mtp.draftCacheBytes
}

function evaluateRunnerRamFit(
  freeRam: number | undefined,
  totalBytes: number,
  inputsValid: boolean,
): {
  readonly fitsRunnerRam: boolean
  readonly headroomRunnerRamBytes: number | null
} {
  if (freeRam === undefined) {
    return { fitsRunnerRam: true, headroomRunnerRamBytes: null }
  }
  if (!isNonNegativeFinite(freeRam) || !Number.isFinite(totalBytes)) {
    return {
      fitsRunnerRam: false,
      headroomRunnerRamBytes: Number.NEGATIVE_INFINITY,
    }
  }
  return {
    fitsRunnerRam: inputsValid && totalBytes <= freeRam,
    headroomRunnerRamBytes: freeRam - totalBytes,
  }
}

function isValidProfileContext(
  context: number,
  profile: ModelFamilyProfile,
): boolean {
  return Number.isInteger(context) && context >= 1 && context <= profile.context
}

function evaluateModelWindowFit(
  profile: ModelFamilyProfile,
  modelBytes: number,
  inputsValid: boolean,
): {
  readonly fitsModelWindow: boolean
  readonly headroomWindowBytes: number
} {
  const availableGpaWindow = profile.draftModelBase - HIGH_MODEL_BASE_BYTES
  const windowValid =
    profile.modelWindowBytes > 0 &&
    profile.modelWindowBytes <= availableGpaWindow
  const headroomWindowBytes = isNonNegativeFinite(modelBytes)
    ? profile.modelWindowBytes - modelBytes
    : Number.NEGATIVE_INFINITY
  return {
    fitsModelWindow:
      inputsValid && windowValid && modelBytes <= profile.modelWindowBytes,
    headroomWindowBytes,
  }
}

export function computeRamResidentMoeBudget(
  profile: ModelFamilyProfile,
  options: RamResidentMoeBudgetOptions = {},
): RamResidentMoeBudget {
  const context = options.context ?? profile.defaultContext
  const validContext = isValidProfileContext(context, profile)
  const modelBytes = options.modelBytes ?? profile.moe?.maxModelBytes ?? 0
  const validModelBytes = isNonNegativeFinite(modelBytes)
  const inputsValid = validContext && validModelBytes
  const cacheBytes = validContext ? profileTotalCacheBytes(context, profile) : 0
  const draftBytes = resolveDraftBudgetBytes(profile, options.includeDraft)
  const totalBytes = validModelBytes
    ? modelBytes + cacheBytes + draftBytes
    : Number.POSITIVE_INFINITY
  const { fitsModelWindow, headroomWindowBytes } = evaluateModelWindowFit(
    profile,
    modelBytes,
    inputsValid,
  )
  const { fitsRunnerRam, headroomRunnerRamBytes } = evaluateRunnerRamFit(
    options.freeRunnerRamBytes,
    totalBytes,
    inputsValid,
  )

  return {
    modelBytes,
    modelWindowBytes: profile.modelWindowBytes,
    cacheBytes,
    draftBytes,
    totalBytes,
    fitsModelWindow,
    fitsRunnerRam,
    fits: fitsModelWindow && fitsRunnerRam,
    headroomWindowBytes,
    headroomRunnerRamBytes,
  }
}
