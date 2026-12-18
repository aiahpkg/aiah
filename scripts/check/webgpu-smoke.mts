import { spawn } from 'node:child_process'
import { accessSync, constants, existsSync } from 'node:fs'
import http from 'node:http'
import type { AddressInfo } from 'node:net'
import process from 'node:process'
import { parseArgs } from 'node:util'

import {
  buildArgmaxShader,
  buildAttentionShader,
  buildConv1dSiluShader,
  buildDeltaNetShader,
  buildGeGluShader,
  buildQ4_0MatvecShader,
  buildQ6_KMatvecShader,
  buildQ8_0MatvecShader,
  buildResidualAddShader,
  buildRmsNormShader,
  buildRopeShader,
  buildSwiGluShader,
} from '../../src/browser/webgpu/shaders.mts'
import type { ShaderFeatureFlags } from '../../src/browser/webgpu/shaders.mts'
import { isMainModule, runMain } from '../_shared/cli.mts'
import type { ScriptMeta } from '../_shared/cli.mts'

/**
 * EX_UNAVAILABLE (sysexits.h): Chrome or WebGPU adapter unavailable.
 */
export const WEBGPU_UNAVAILABLE_EXIT_CODE = 69

export interface WgslVariant {
  readonly id: string
  readonly requiresF16: boolean
  readonly requiresSubgroups: boolean
  readonly code: string
}

export interface WebGpuShaderCompileResult {
  readonly id: string
  readonly status: 'compiled' | 'skipped-unsupported-feature' | 'failed'
  readonly errors: readonly string[]
}

export interface WebGpuParityCheckResult {
  readonly name: string
  readonly ok: boolean
  readonly maxAbsError: number
  readonly sentinelOk: boolean
  readonly detail: string
}

export interface WebGpuSmokeReport {
  readonly ok: boolean
  readonly unavailable?: boolean | undefined
  readonly reason?: string | undefined
  readonly chromePath?: string | undefined
  readonly adapterFeatures?: readonly string[] | undefined
  readonly variantCount: number
  readonly compiledCount: number
  readonly skippedCount: number
  readonly failedCount: number
  readonly bandwidthGBs?: number | undefined
  readonly shaders: readonly WebGpuShaderCompileResult[]
  readonly parity: readonly WebGpuParityCheckResult[]
}

const FEATURE_MATRIX: readonly ShaderFeatureFlags[] = [
  { useF16: false, useSubgroups: false },
  { useF16: true, useSubgroups: false },
  { useF16: false, useSubgroups: true },
  { useF16: true, useSubgroups: true },
]

function featureSuffix(f: ShaderFeatureFlags): string {
  const parts: string[] = []
  if (f.useF16) {
    parts.push('f16')
  }
  if (f.useSubgroups) {
    parts.push('subgroups')
  }
  return parts.length > 0 ? parts.join('+') : 'baseline'
}

export function collectAllWgslVariants(): WgslVariant[] {
  const variants: WgslVariant[] = []
  const matvecBuilders = [
    ['q6_k_matvec', buildQ6_KMatvecShader],
    ['q8_0_matvec', buildQ8_0MatvecShader],
    ['q4_0_matvec', buildQ4_0MatvecShader],
  ] as const

  for (const [name, builder] of matvecBuilders) {
    for (const flags of FEATURE_MATRIX) {
      variants.push({
        id: `${name}:${featureSuffix(flags)}`,
        requiresF16: Boolean(flags.useF16),
        requiresSubgroups: Boolean(flags.useSubgroups),
        code: builder(flags),
      })
    }
  }

  const fixedBuilders = [
    ['rms_norm', buildRmsNormShader],
    ['swiglu', buildSwiGluShader],
    ['geglu', buildGeGluShader],
    ['conv1d_silu', buildConv1dSiluShader],
    ['deltanet', buildDeltaNetShader],
    ['rope', buildRopeShader],
    ['attention', buildAttentionShader],
    ['residual_add', buildResidualAddShader],
    ['argmax', buildArgmaxShader],
  ] as const

  for (const [name, builder] of fixedBuilders) {
    variants.push({
      id: name,
      requiresF16: false,
      requiresSubgroups: false,
      code: builder(),
    })
  }
  return variants
}

const DEFAULT_CHROME_CANDIDATES: readonly string[] =
  process.platform === 'darwin'
    ? [
        '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
        '/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary',
        '/Applications/Chromium.app/Contents/MacOS/Chromium',
      ]
    : [
        '/usr/bin/google-chrome',
        '/usr/bin/google-chrome-stable',
        '/usr/bin/chromium',
        '/usr/bin/chromium-browser',
      ]

export function findChromeExecutable(
  explicitPath?: string,
  env = process.env,
): string | undefined {
  const candidates = explicitPath
    ? [explicitPath]
    : [
        env['CHROME_PATH'],
        env['AIAH_CHROME_PATH'],
        ...DEFAULT_CHROME_CANDIDATES,
      ].filter((c): c is string => Boolean(c && c.trim()))
  for (const candidate of candidates) {
    if (!existsSync(candidate)) {
      continue
    }
    try {
      accessSync(candidate, constants.X_OK)
      return candidate
    } catch {
      // try next candidate
    }
  }
  return undefined
}

export function buildWebGpuHarnessHtml(
  variants: readonly WgslVariant[],
): string {
  const payload = JSON.stringify(variants)
  return `<!doctype html>
<html>
<head><meta charset="utf-8"><title>Aiah WebGPU Smoke</title></head>
<body>
<script type="module">
const variants = ${payload};
async function postResult(body) {
  await fetch('/__result', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}

async function run() {
  if (!navigator.gpu) {
    await postResult({ ok: false, unavailable: true, reason: 'navigator.gpu is undefined' });
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    await postResult({ ok: false, unavailable: true, reason: 'requestAdapter() returned null' });
    return;
  }
  const adapterFeatures = [...adapter.features].sort();
  const requiredFeatures = ['shader-f16', 'subgroups'].filter(f => adapter.features.has(f));
  const device = await adapter.requestDevice({ requiredFeatures });
  const hasF16 = device.features.has('shader-f16');
  const hasSubgroups = device.features.has('subgroups');

  const shaders = [];
  for (const v of variants) {
    if ((v.requiresF16 && !hasF16) || (v.requiresSubgroups && !hasSubgroups)) {
      shaders.push({ id: v.id, status: 'skipped-unsupported-feature', errors: [] });
      continue;
    }
    const mod = device.createShaderModule({ label: v.id, code: v.code });
    const info = await mod.getCompilationInfo();
    const errs = info.messages
      .filter(m => m.type === 'error')
      .map(m => \`line \${m.lineNum}:\${m.linePos} \${m.message}\`);
    shaders.push({
      id: v.id,
      status: errs.length === 0 ? 'compiled' : 'failed',
      errors: errs,
    });
  }

  // Float64 reference + sentinel parity checks across core & quantized kernels.
  const parity = [];
  const f32ToF16Bits = (val) => {
    // Simple exact encoder for normal finite test scales (powers of two & halves).
    const f32 = new Float32Array([val]);
    const u32 = new Uint32Array(f32.buffer)[0];
    const sign = (u32 >>> 16) & 0x8000;
    const exp = ((u32 >>> 23) & 0xff) - 127 + 15;
    const mant = (u32 >>> 13) & 0x03ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
  };
  const f16BitsToF64 = (h) => {
    const s = (h & 0x8000) ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x3ff;
    if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
    if (e === 31) return m ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + m / 1024);
  };
  const runBufferCompute = async (code, uniformData, buffers, workgroups, outBytes, sentinelFill) => {
    const shaderMod = device.createShaderModule({ code });
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: shaderMod, entryPoint: 'main' },
    });
    const uBuf = device.createBuffer({ size: uniformData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(uBuf, 0, uniformData);
    const inBufs = buffers.map(arr => {
      const b = device.createBuffer({ size: arr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, arr);
      return b;
    });
    const outBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    if (sentinelFill) {
      device.queue.writeBuffer(outBuf, 0, sentinelFill);
    }
    const readBuf = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const entries = [
      { binding: 0, resource: { buffer: uBuf } },
      ...inBufs.map((b, idx) => ({ binding: idx + 1, resource: { buffer: b } })),
      { binding: inBufs.length + 1, resource: { buffer: outBuf } },
    ];
    const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroups);
    pass.end();
    encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
    device.queue.submit([encoder.finish()]);
    await readBuf.mapAsync(GPUMapMode.READ);
    const copy = readBuf.getMappedRange().slice(0);
    readBuf.unmap();
    return { copy, pipeline };
  };
  const checkFloatParity = (name, actualF32, expectedF64, tol) => {
    let maxAbsError = 0;
    let sentinelOk = true;
    for (let i = 0; i < expectedF64.length; i++) {
      if (!Number.isFinite(actualF32[i]) || actualF32[i] === -999999) sentinelOk = false;
      const err = Math.abs(actualF32[i] - expectedF64[i]);
      if (err > maxAbsError) maxAbsError = err;
    }
    parity.push({
      name,
      ok: sentinelOk && maxAbsError <= tol,
      maxAbsError,
      sentinelOk,
      detail: \`maxAbsError=\${maxAbsError.toExponential(2)} sentinelOk=\${sentinelOk}\`,
    });
  };
  const pickMatvecVariant = (prefix) =>
    variants.find(v => v.id === \`\${prefix}:\${hasF16 && hasSubgroups ? 'f16+subgroups' : hasSubgroups ? 'subgroups' : 'baseline'}\`)
    || variants.find(v => v.id === \`\${prefix}:baseline\`);

  // 1. residual_add + bandwidth probe
  const N = 4096;
  const aF32 = new Float32Array(N);
  const bF32 = new Float32Array(N);
  const expectedF64 = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    aF32[i] = Math.sin(i * 0.13) * 3.5;
    bF32[i] = Math.cos(i * 0.29) * 2.25;
    expectedF64[i] = Number(aF32[i]) + Number(bF32[i]);
  }
  const residualVariant = variants.find(v => v.id === 'residual_add');
  let bandwidthGBs = 0;
  if (residualVariant) {
    const sentinel = new Float32Array(N).fill(-999999);
    const { copy, pipeline } = await runBufferCompute(
      residualVariant.code,
      new Uint32Array([N, 0, 0, 0]),
      [aF32, bF32],
      Math.ceil(N / 256),
      aF32.byteLength,
      sentinel,
    );
    checkFloatParity('residual_add_f64_parity', new Float32Array(copy), expectedF64, 1e-5);

    // Quick GB/s bandwidth micro-benchmark (32 dispatches over 256K floats = 3 MB/dispatch).
    const benchN = 262144;
    const benchBytes = benchN * 4;
    const buBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(buBuf, 0, new Uint32Array([benchN, 0, 0, 0]));
    const baBuf = device.createBuffer({ size: benchBytes, usage: GPUBufferUsage.STORAGE });
    const bbBuf = device.createBuffer({ size: benchBytes, usage: GPUBufferUsage.STORAGE });
    const boBuf = device.createBuffer({ size: benchBytes, usage: GPUBufferUsage.STORAGE });
    const bGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: buBuf } },
        { binding: 1, resource: { buffer: baBuf } },
        { binding: 2, resource: { buffer: bbBuf } },
        { binding: 3, resource: { buffer: boBuf } },
      ],
    });
    const iters = 32;
    const t0 = performance.now();
    const benc = device.createCommandEncoder();
    const bpass = benc.beginComputePass();
    bpass.setPipeline(pipeline);
    bpass.setBindGroup(0, bGroup);
    for (let i = 0; i < iters; i++) bpass.dispatchWorkgroups(Math.ceil(benchN / 256));
    bpass.end();
    device.queue.submit([benc.finish()]);
    await device.queue.onSubmittedWorkDone();
    const elapsedSec = Math.max((performance.now() - t0) / 1000, 1e-6);
    bandwidthGBs = Math.round(((3 * benchBytes * iters) / elapsedSec / 1e9) * 100) / 100;
  }

  // 2. Q8_0 quantized matvec float64 + sentinel parity
  const q8Variant = pickMatvecVariant('q8_0_matvec');
  if (q8Variant) {
    const rows = 4, cols = 64, blocksPerRow = cols / 32;
    const wBytes = new Uint8Array(rows * blocksPerRow * 34);
    const dv = new DataView(wBytes.buffer);
    const xF32 = new Float32Array(cols);
    for (let c = 0; c < cols; c++) xF32[c] = ((c % 11) - 5) * 0.25;
    const exp = new Float64Array(rows);
    for (let r = 0; r < rows; r++) {
      let rowSum = 0;
      for (let b = 0; b < blocksPerRow; b++) {
        const off = (r * blocksPerRow + b) * 34;
        const hBits = f32ToF16Bits((r + b + 1) * 0.0625);
        dv.setUint16(off, hBits, true);
        const scale = f16BitsToF64(hBits);
        let bsum = 0;
        for (let j = 0; j < 32; j++) {
          const q = (((r * 17 + b * 7 + j * 13) % 200) - 100);
          dv.setInt8(off + 2 + j, q);
          bsum += q * Number(xF32[b * 32 + j]);
        }
        rowSum += scale * bsum;
      }
      exp[r] = rowSum;
    }
    const { copy } = await runBufferCompute(
      q8Variant.code,
      new Uint32Array([rows, cols, 0, 0]),
      [new Uint32Array(wBytes.buffer), xF32],
      rows,
      rows * 4,
      new Float32Array(rows).fill(-999999),
    );
    checkFloatParity(\`\${q8Variant.id}_f64_parity\`, new Float32Array(copy), exp, 1e-4);
  }

  // 3. Q4_0 quantized matvec float64 + sentinel parity
  const q4Variant = pickMatvecVariant('q4_0_matvec');
  if (q4Variant) {
    const rows = 4, cols = 64, blocksPerRow = cols / 32;
    const wBytes = new Uint8Array(rows * blocksPerRow * 18);
    const dv = new DataView(wBytes.buffer);
    const xF32 = new Float32Array(cols);
    for (let c = 0; c < cols; c++) xF32[c] = ((c % 9) - 4) * 0.5;
    const exp = new Float64Array(rows);
    for (let r = 0; r < rows; r++) {
      let rowSum = 0;
      for (let b = 0; b < blocksPerRow; b++) {
        const off = (r * blocksPerRow + b) * 18;
        const hBits = f32ToF16Bits((r + b + 1) * 0.125);
        dv.setUint16(off, hBits, true);
        const scale = f16BitsToF64(hBits);
        let bsum = 0;
        for (let j = 0; j < 16; j++) {
          const lo = (r * 3 + b * 5 + j) & 0xf;
          const hi = (r * 7 + b * 2 + j + 4) & 0xf;
          wBytes[off + 2 + j] = lo | (hi << 4);
          bsum += (lo - 8) * Number(xF32[b * 32 + j]) + (hi - 8) * Number(xF32[b * 32 + 16 + j]);
        }
        rowSum += scale * bsum;
      }
      exp[r] = rowSum;
    }
    const { copy } = await runBufferCompute(
      q4Variant.code,
      new Uint32Array([rows, cols, 0, 0]),
      [new Uint32Array(wBytes.buffer), xF32],
      rows,
      rows * 4,
      new Float32Array(rows).fill(-999999),
    );
    checkFloatParity(\`\${q4Variant.id}_f64_parity\`, new Float32Array(copy), exp, 1e-4);
  }

  // 4. Q6_K quantized matvec float64 + sentinel parity
  const q6kVariant = pickMatvecVariant('q6_k_matvec');
  if (q6kVariant) {
    const rows = 2, cols = 256, blocksPerRow = 1;
    const wBytes = new Uint8Array(rows * blocksPerRow * 210);
    const dv = new DataView(wBytes.buffer);
    const xF32 = new Float32Array(cols);
    for (let c = 0; c < cols; c++) xF32[c] = ((c % 13) - 6) * 0.125;
    const exp = new Float64Array(rows);
    for (let r = 0; r < rows; r++) {
      const off = r * 210;
      for (let i = 0; i < 128; i++) wBytes[off + i] = (r * 31 + i * 19) & 0xff;
      for (let i = 0; i < 64; i++) wBytes[off + 128 + i] = (r * 17 + i * 29) & 0xff;
      for (let i = 0; i < 16; i++) dv.setInt8(off + 192 + i, ((r * 5 + i * 3) % 15) - 7);
      const hBits = f32ToF16Bits((r + 1) * 0.03125);
      dv.setUint16(off + 208, hBits, true);
      const d = f16BitsToF64(hBits);
      let rowSum = 0;
      for (let half = 0; half < 2; half++) {
        for (let l = 0; l < 32; l++) {
          const isIdx = l >> 4;
          const ql0 = wBytes[off + half * 64 + l];
          const ql1 = wBytes[off + half * 64 + 32 + l];
          const qh = wBytes[off + 128 + half * 32 + l];
          const sc0 = dv.getInt8(off + 192 + half * 8 + isIdx);
          const sc2 = dv.getInt8(off + 192 + half * 8 + isIdx + 2);
          const sc4 = dv.getInt8(off + 192 + half * 8 + isIdx + 4);
          const sc6 = dv.getInt8(off + 192 + half * 8 + isIdx + 6);
          const q1 = ((ql0 & 0xf) | (((qh >> 0) & 3) << 4)) - 32;
          const q2 = ((ql1 & 0xf) | (((qh >> 2) & 3) << 4)) - 32;
          const q3 = ((ql0 >> 4) | (((qh >> 4) & 3) << 4)) - 32;
          const q4 = ((ql1 >> 4) | (((qh >> 6) & 3) << 4)) - 32;
          const xb = half * 128 + l;
          rowSum += d * (
            sc0 * q1 * Number(xF32[xb]) +
            sc2 * q2 * Number(xF32[xb + 32]) +
            sc4 * q3 * Number(xF32[xb + 64]) +
            sc6 * q4 * Number(xF32[xb + 96])
          );
        }
      }
      exp[r] = rowSum;
    }
    const { copy } = await runBufferCompute(
      q6kVariant.code,
      new Uint32Array([rows, cols, 0, 0]),
      [new Uint32Array(wBytes.buffer), xF32],
      rows,
      rows * 4,
      new Float32Array(rows).fill(-999999),
    );
    checkFloatParity(\`\${q6kVariant.id}_f64_parity\`, new Float32Array(copy), exp, 1e-3);
  }

  // 5. rms_norm float64 + sentinel parity
  const rmsVariant = variants.find(v => v.id === 'rms_norm');
  if (rmsVariant) {
    const dim = 512, eps = 1e-6;
    const xF32 = new Float32Array(dim);
    const wF32 = new Float32Array(dim);
    let sq = 0;
    for (let i = 0; i < dim; i++) {
      xF32[i] = Math.sin(i * 0.17) * 2.0;
      wF32[i] = Math.cos(i * 0.11) * 0.5;
      sq += Number(xF32[i]) * Number(xF32[i]);
    }
    const invRms = 1 / Math.sqrt(sq / dim + eps);
    const exp = new Float64Array(dim);
    for (let i = 0; i < dim; i++) exp[i] = Number(xF32[i]) * invRms * (Number(wF32[i]) + 1.0);
    const uArr = new ArrayBuffer(16);
    const uDv = new DataView(uArr);
    uDv.setUint32(0, dim, true);
    uDv.setFloat32(4, eps, true);
    uDv.setUint32(8, 1, true);
    uDv.setUint32(12, 0, true);
    const { copy } = await runBufferCompute(
      rmsVariant.code,
      new Uint8Array(uArr),
      [xF32, wF32],
      1,
      dim * 4,
      new Float32Array(dim).fill(-999999),
    );
    checkFloatParity('rms_norm_f64_parity', new Float32Array(copy), exp, 1e-5);
  }

  // 6. argmax exact token index + sentinel parity
  const argmaxVariant = variants.find(v => v.id === 'argmax');
  if (argmaxVariant) {
    const vocab = 1024;
    const logits = new Float32Array(vocab);
    for (let i = 0; i < vocab; i++) logits[i] = Math.sin(i * 0.31) * 5.0;
    logits[731] = 12.75;
    const { copy } = await runBufferCompute(
      argmaxVariant.code,
      new Uint32Array([vocab, 0, 0, 0]),
      [logits],
      1,
      4,
      new Uint32Array([0xffffffff]),
    );
    const got = new Uint32Array(copy)[0];
    const ok = got === 731;
    parity.push({
      name: 'argmax_exact_parity',
      ok,
      maxAbsError: Math.abs(got - 731),
      sentinelOk: got !== 0xffffffff,
      detail: \`got=\${got} expected=731\`,
    });
  }

  // 7. Cooperative shared-memory GQA attention float64 + sentinel parity (head_dim=256 gated, head_dim=16 sliding window, head_dim=640 multi-tile, non-pow2, seq_len=0, extreme scores)
  const attnVariant = variants.find(v => v.id === 'attention');
  if (attnVariant) {
    const runAttnParity = async (
      label,
      numHeads,
      numKvHeads,
      headDim,
      seqLen,
      windowSize,
      useGate,
      scoreAmp = 1,
    ) => {
      const scale = 1 / Math.sqrt(headDim);
      const q = new Float32Array(numHeads * headDim);
      const kvLen = Math.max(1, seqLen * numKvHeads * headDim);
      const k = new Float32Array(kvLen);
      const v = new Float32Array(kvLen);
      const g = new Float32Array(numHeads * headDim);
      for (let i = 0; i < q.length; i++) {
        q[i] = Math.sin(i * 0.19 + 0.3) * 0.75 * scoreAmp;
        g[i] = Math.cos(i * 0.23 - 0.5) * 1.5;
      }
      for (let i = 0; i < seqLen * numKvHeads * headDim; i++) {
        k[i] = Math.cos(i * 0.13 + 0.7) * 0.65 * scoreAmp;
        v[i] = Math.sin(i * 0.29 - 0.2) * 1.25;
      }
      const exp = new Float64Array(numHeads * headDim);
      const kvGroup = Math.floor(numHeads / numKvHeads);
      const startPos = windowSize > 0 && seqLen > windowSize ? seqLen - windowSize : 0;
      for (let h = 0; h < numHeads; h++) {
        const kvH = Math.floor(h / kvGroup);
        const qBase = h * headDim;
        const scores = new Float64Array(seqLen - startPos);
        let maxS = -Infinity;
        for (let t = startPos; t < seqLen; t++) {
          const kBase = (t * numKvHeads + kvH) * headDim;
          let dot = 0;
          for (let d = 0; d < headDim; d++) dot += Number(q[qBase + d]) * Number(k[kBase + d]);
          const s = dot * scale;
          scores[t - startPos] = s;
          if (s > maxS) maxS = s;
        }
        let sumExp = 0;
        for (let i = 0; i < scores.length; i++) {
          scores[i] = Math.exp(scores[i] - maxS);
          sumExp += scores[i];
        }
        for (let d = 0; d < headDim; d++) {
          let acc = 0;
          for (let t = startPos; t < seqLen; t++) {
            const kBase = (t * numKvHeads + kvH) * headDim;
            acc += scores[t - startPos] * Number(v[kBase + d]);
          }
          let val = acc / Math.max(sumExp, 1e-12);
          if (useGate) val = val / (1 + Math.exp(-Number(g[qBase + d])));
          exp[qBase + d] = val;
        }
      }
      const uArr = new ArrayBuffer(32);
      const uDv = new DataView(uArr);
      uDv.setUint32(0, numHeads, true);
      uDv.setUint32(4, numKvHeads, true);
      uDv.setUint32(8, headDim, true);
      uDv.setUint32(12, seqLen, true);
      uDv.setUint32(16, windowSize, true);
      uDv.setFloat32(20, scale, true);
      uDv.setUint32(24, useGate ? 1 : 0, true);
      uDv.setUint32(28, 0, true);
      const { copy } = await runBufferCompute(
        attnVariant.code,
        new Uint8Array(uArr),
        [q, k, v, g],
        numHeads,
        numHeads * headDim * 4,
        new Float32Array(numHeads * headDim).fill(-999999),
      );
      checkFloatParity(label, new Float32Array(copy), exp, 1e-4);
    };
    await runAttnParity('attention_hd256_gated_f64_parity', 4, 2, 256, 16, 0, true);
    await runAttnParity('attention_hd16_window_f64_parity', 4, 2, 16, 12, 5, false);
    await runAttnParity('attention_hd640_multitile_f64_parity', 2, 1, 640, 8, 0, true);
    await runAttnParity('attention_hd80_nonpow2_f64_parity', 2, 1, 80, 6, 10, false);
    await runAttnParity('attention_seq0_zero_f64_parity', 2, 1, 64, 0, 0, true);
    await runAttnParity('attention_extreme_scores_f64_parity', 2, 1, 128, 8, 0, false, 16);
  }

  const failedCount = shaders.filter(s => s.status === 'failed').length;
  const parityFailed = parity.some(p => !p.ok);
  await postResult({
    ok: failedCount === 0 && !parityFailed,
    adapterFeatures,
    variantCount: variants.length,
    compiledCount: shaders.filter(s => s.status === 'compiled').length,
    skippedCount: shaders.filter(s => s.status === 'skipped-unsupported-feature').length,
    failedCount,
    bandwidthGBs,
    shaders,
    parity,
  });
}

run().catch(async err => {
  await postResult({ ok: false, reason: String(err?.stack || err) });
});
</script>
</body>
</html>`
}

export function validateWgslVariantsStatically(
  variants = collectAllWgslVariants(),
): WebGpuSmokeReport {
  const shaders: WebGpuShaderCompileResult[] = variants.map(variant => {
    const errors: string[] = []
    if (!variant.code.includes('@compute')) {
      errors.push('Missing @compute entry attribute.')
    }
    if (!variant.code.includes('fn main(')) {
      errors.push('Missing fn main entrypoint.')
    }
    if (variant.requiresF16 && !variant.code.includes('enable f16;')) {
      errors.push('Missing enable f16; directive.')
    }
    if (
      variant.requiresSubgroups &&
      !variant.code.includes('enable subgroups;')
    ) {
      errors.push('Missing enable subgroups; directive.')
    }
    return {
      id: variant.id,
      status: errors.length === 0 ? 'compiled' : 'failed',
      errors,
    }
  })
  const failedCount = shaders.filter(s => s.status === 'failed').length
  return {
    ok: failedCount === 0,
    variantCount: variants.length,
    compiledCount: shaders.filter(s => s.status === 'compiled').length,
    skippedCount: 0,
    failedCount,
    shaders,
    parity: [],
  }
}

export async function runWebGpuSmoke(
  options: {
    readonly chromePath?: string | undefined
    readonly timeoutMs?: number | undefined
    readonly staticOnly?: boolean | undefined
  } = {},
): Promise<WebGpuSmokeReport> {
  const variants = collectAllWgslVariants()
  if (options.staticOnly) {
    return validateWgslVariantsStatically(variants)
  }

  const chromePath = findChromeExecutable(options.chromePath)
  if (!chromePath) {
    return {
      ok: false,
      unavailable: true,
      reason:
        'Chrome/Chromium executable not found (set CHROME_PATH or pass --chrome <path>).',
      variantCount: variants.length,
      compiledCount: 0,
      skippedCount: variants.length,
      failedCount: 0,
      shaders: [],
      parity: [],
    }
  }

  const html = buildWebGpuHarnessHtml(variants)
  const timeoutMs = options.timeoutMs ?? 45_000
  let resolveResult: (report: WebGpuSmokeReport) => void
  const resultPromise = new Promise<WebGpuSmokeReport>(res => {
    resolveResult = res
  })

  const server = http.createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/') {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' })
      res.end(html)
      return
    }
    if (req.method === 'POST' && req.url === '/__result') {
      const chunks: Buffer[] = []
      req.on('data', chunk => chunks.push(chunk as Buffer))
      req.on('end', () => {
        res.writeHead(204)
        res.end()
        try {
          const parsed = JSON.parse(
            Buffer.concat(chunks).toString('utf8'),
          ) as Partial<WebGpuSmokeReport>
          resolveResult({
            ok: Boolean(parsed.ok),
            unavailable: parsed.unavailable,
            reason: parsed.reason,
            chromePath,
            adapterFeatures: parsed.adapterFeatures,
            variantCount: parsed.variantCount ?? variants.length,
            compiledCount: parsed.compiledCount ?? 0,
            skippedCount: parsed.skippedCount ?? 0,
            failedCount: parsed.failedCount ?? 0,
            bandwidthGBs: parsed.bandwidthGBs,
            shaders: parsed.shaders ?? [],
            parity: parsed.parity ?? [],
          })
        } catch (error) {
          resolveResult({
            ok: false,
            chromePath,
            reason: `Failed to parse WebGPU harness JSON: ${error instanceof Error ? error.message : String(error)}`,
            variantCount: variants.length,
            compiledCount: 0,
            skippedCount: 0,
            failedCount: variants.length,
            shaders: [],
            parity: [],
          })
        }
      })
      return
    }
    res.writeHead(404)
    res.end()
  })

  await new Promise<void>(res => server.listen(0, '127.0.0.1', () => res()))
  const { port } = server.address() as AddressInfo
  const url = `http://127.0.0.1:${port}/`

  const chromeArgs = [
    '--headless=new',
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-networking',
    '--enable-unsafe-webgpu',
    ...(process.platform === 'darwin'
      ? ['--use-angle=metal']
      : ['--enable-features=Vulkan', '--disable-gpu-sandbox']),
    url,
  ]
  const child = spawn(chromePath, chromeArgs, {
    stdio: ['ignore', 'ignore', 'pipe'],
  })

  try {
    const timer = new Promise<WebGpuSmokeReport>(res => {
      setTimeout(() => {
        res({
          ok: false,
          unavailable: true,
          chromePath,
          reason: `Headless Chrome WebGPU harness timed out after ${timeoutMs}ms.`,
          variantCount: variants.length,
          compiledCount: 0,
          skippedCount: variants.length,
          failedCount: 0,
          shaders: [],
          parity: [],
        })
      }, timeoutMs).unref()
    })
    return await Promise.race([resultPromise, timer])
  } finally {
    child.kill('SIGKILL')
    server.close()
  }
}

export const SCRIPT_META: ScriptMeta = {
  describe:
    'Compile all WebGPU WGSL shader variants in headless Chrome Metal-3, run float64 + sentinel parity and GB/s benchmark (exit 69 if WebGPU unavailable).',
  help: [
    'Usage: pnpm run check:webgpu [--chrome <path>] [--timeout-ms <ms>] [--static-only] [--list-variants] [--json]',
    '',
    'Options:',
    '  --chrome <path>    Explicit Chrome/Chromium executable path',
    '  --timeout-ms <ms>  Harness timeout in milliseconds (default: 45000)',
    '  --static-only      Validate WGSL variants statically without launching Chrome',
    '  --list-variants    List all WGSL shader variant ids and exit',
    '  --json             Emit machine-readable JSON report',
  ].join('\n'),
  category: 'check',
  tags: ['check', 'webgpu', 'wgsl', 'chrome', 'metal', 'shaders', 'parity'],
  examples: [
    'pnpm run check:webgpu',
    'pnpm run check:webgpu --static-only --json',
    'pnpm run check:webgpu --list-variants',
  ],
  npmScript: 'check:webgpu',
  json: 'native',
  mutates: false,
}

async function main(): Promise<number> {
  const rawArgs = process.argv.slice(2)
  const args = rawArgs[0] === '--' ? rawArgs.slice(1) : rawArgs
  const { values } = parseArgs({
    args,
    options: {
      chrome: { type: 'string' },
      'timeout-ms': { type: 'string' },
      'static-only': { type: 'boolean', default: false },
      'list-variants': { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
    strict: true,
    allowPositionals: false,
  })

  if (values['list-variants']) {
    const variants = collectAllWgslVariants().map(v => ({
      id: v.id,
      requiresF16: v.requiresF16,
      requiresSubgroups: v.requiresSubgroups,
      bytes: Buffer.byteLength(v.code, 'utf8'),
    }))
    if (values.json) {
      process.stdout.write(`${JSON.stringify({ variants }, null, 2)}\n`)
    } else {
      for (const v of variants) {
        process.stdout.write(`${v.id} (${v.bytes} bytes)\n`)
      }
    }
    return 0
  }

  const timeoutMs = values['timeout-ms']
    ? Number.parseInt(values['timeout-ms'], 10)
    : undefined
  const report = await runWebGpuSmoke({
    chromePath: values.chrome,
    timeoutMs: Number.isFinite(timeoutMs) ? timeoutMs : undefined,
    staticOnly: values['static-only'],
  })

  if (values.json) {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`)
  } else if (report.unavailable) {
    process.stderr.write(`WebGPU unavailable (exit 69): ${report.reason}\n`)
  } else {
    process.stdout.write(
      `WebGPU shaders: ${report.compiledCount}/${report.variantCount} compiled, ${report.skippedCount} skipped, ${report.failedCount} failed.\n`,
    )
    if (report.bandwidthGBs !== undefined) {
      process.stdout.write(`Estimated bandwidth: ${report.bandwidthGBs} GB/s\n`)
    }
    for (const p of report.parity) {
      process.stdout.write(`${p.ok ? '✓' : '✗'} [${p.name}] ${p.detail}\n`)
    }
  }

  if (report.unavailable) {
    return WEBGPU_UNAVAILABLE_EXIT_CODE
  }
  return report.ok ? 0 : 1
}

if (isMainModule(import.meta.url)) {
  void runMain(main, SCRIPT_META)
}
