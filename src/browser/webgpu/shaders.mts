/**
 * @file WGSL compute shaders for running Aiah's pinned Qwen3.5-4B (`Q6_K` +
 *   `Q8_0`, Gated DeltaNet + Gated GQA + SwiGLU + Partial RoPE) on WebGPU,
 *   along with tree-shakeable Gemma 4 (`Q4_0`, GeGLU) fundamentals.
 *   Mirrors the verified math in `scripts/boot/metal/kernel/` with feature
 *   gating for `shader-f16` and `subgroups`.
 */

export interface ShaderFeatureFlags {
  readonly useF16?: boolean | undefined
  readonly useSubgroups?: boolean | undefined
}

function buildShaderHeader(features: ShaderFeatureFlags): string {
  const directives: string[] = []
  if (features.useF16) {
    directives.push('enable f16;')
  }
  if (features.useSubgroups) {
    directives.push('enable subgroups;')
  }
  return directives.length > 0 ? `${directives.join('\n')}\n\n` : ''
}

const MATVEC_WORKGROUP_SIZE = 32

function buildMatvecEntryParams(features: ShaderFeatureFlags): string {
  return features.useSubgroups
    ? `  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(subgroup_invocation_id) sg_lid: u32,
  @builtin(subgroup_size) sg_size: u32,`
    : `  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,`
}

function buildWorkgroupReduce(features: ShaderFeatureFlags): string {
  const treeReduce = `  var stride = ${MATVEC_WORKGROUP_SIZE / 2}u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) {
      shared_acc[lid] = shared_acc[lid] + shared_acc[lid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (lid == 0u) {
    output[row] = shared_acc[0];
  }`
  return features.useSubgroups
    ? `  let sg_sum = subgroupAdd(acc);
  if (sg_size >= ${MATVEC_WORKGROUP_SIZE}u) {
    if (lid == 0u) {
      output[row] = sg_sum;
    }
    return;
  }
  shared_acc[lid] = select(0.0, sg_sum, sg_lid == 0u);
  workgroupBarrier();
${treeReduce}`
    : `  shared_acc[lid] = acc;
  workgroupBarrier();
${treeReduce}`
}

const WORD_READ_HELPERS = `fn read_u32_aligned2(byte_offset: u32) -> u32 {
  let word_idx = byte_offset >> 2u;
  let lo = weights_u32[word_idx];
  if ((byte_offset & 2u) == 0u) {
    return lo;
  }
  let hi = weights_u32[word_idx + 1u];
  return (lo >> 16u) | (hi << 16u);
}

fn read_f16(byte_offset: u32) -> f32 {
  let pair = unpack2x16float(weights_u32[byte_offset >> 2u]);
  return select(pair.x, pair.y, (byte_offset & 2u) != 0u);
}`

/**
 * Generates the fused `Q6_K` dequantize + matrix-vector multiply WGSL shader.
 * Each `Q6_K` super-block packs 256 6-bit weights into 210 bytes:
 * `ql[128]` (low 4 bits), `qh[64]` (high 2 bits), `scales[16]` (int8),
 * and `d` (IEEE 754 fp16 super-block scale). Uses 32-lane workgroups and
 * 16 quads per super-block with coalesced 32-bit storage loads.
 */
export function buildQ6_KMatvecShader(
  features: ShaderFeatureFlags = {},
): string {
  const header = buildShaderHeader(features)
  const entryParams = buildMatvecEntryParams(features)
  const reduceBlock = buildWorkgroupReduce(features)
  return `${header}struct Uniforms {
  rows: u32,
  cols: u32,
  row_offset: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Uniforms;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> input_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> shared_acc: array<f32, ${MATVEC_WORKGROUP_SIZE}>;

${WORD_READ_HELPERS}

@compute @workgroup_size(${MATVEC_WORKGROUP_SIZE})
fn main(
${entryParams}
) {
  let row = wg_id.x;
  if (row >= params.rows) { return; }
  let lid = local_id.x;
  let blocks_per_row = params.cols / 256u;
  let total_quads = blocks_per_row * 16u;
  let row_base = row * blocks_per_row * 210u;

  var acc: f32 = 0.0;
  var q_idx = lid;
  loop {
    if (q_idx >= total_quads) { break; }
    let b = q_idx >> 4u;
    let quad_in_block = q_idx & 15u;
    let half = quad_in_block >> 3u;
    let quad = quad_in_block & 7u;
    let l_base = quad * 4u;
    let is_idx = quad >> 2u;

    let block_off = row_base + b * 210u;
    let d = read_f16(block_off + 208u);
    let ql_base = block_off + half * 64u;
    let qh_base = block_off + 128u + half * 32u;
    let sc_base = block_off + 192u + half * 8u;
    let x_base = b * 256u + half * 128u + l_base;

    let ql0_w = read_u32_aligned2(ql_base + l_base);
    let ql1_w = read_u32_aligned2(ql_base + 32u + l_base);
    let qh_w = read_u32_aligned2(qh_base + l_base);
    let sc_w0 = i32(read_u32_aligned2(sc_base));
    let sc_w1 = i32(read_u32_aligned2(sc_base + 4u));
    let sc0 = f32(extractBits(sc_w0, is_idx * 8u, 8u));
    let sc2 = f32(extractBits(sc_w0, (is_idx + 2u) * 8u, 8u));
    let sc4 = f32(extractBits(sc_w1, is_idx * 8u, 8u));
    let sc6 = f32(extractBits(sc_w1, (is_idx + 2u) * 8u, 8u));

    var sum0: f32 = 0.0;
    var sum2: f32 = 0.0;
    var sum4: f32 = 0.0;
    var sum6: f32 = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
      let shift = k * 8u;
      let ql0 = (ql0_w >> shift) & 0xffu;
      let ql1 = (ql1_w >> shift) & 0xffu;
      let qh = (qh_w >> shift) & 0xffu;
      let q1 = f32(i32((ql0 & 0xfu) | (((qh >> 0u) & 3u) << 4u)) - 32);
      let q2 = f32(i32((ql1 & 0xfu) | (((qh >> 2u) & 3u) << 4u)) - 32);
      let q3 = f32(i32((ql0 >> 4u) | (((qh >> 4u) & 3u) << 4u)) - 32);
      let q4 = f32(i32((ql1 >> 4u) | (((qh >> 6u) & 3u) << 4u)) - 32);
      sum0 = sum0 + q1 * input_vec[x_base + k + 0u];
      sum2 = sum2 + q2 * input_vec[x_base + k + 32u];
      sum4 = sum4 + q3 * input_vec[x_base + k + 64u];
      sum6 = sum6 + q4 * input_vec[x_base + k + 96u];
    }
    acc = acc + d * (sc0 * sum0 + sc2 * sum2 + sc4 * sum4 + sc6 * sum6);
    q_idx = q_idx + ${MATVEC_WORKGROUP_SIZE}u;
  }

${reduceBlock}
}
`
}

/**
 * Generates the fused `Q8_0` dequantize + matrix-vector multiply WGSL shader.
 * Each `Q8_0` block packs 32 signed int8 weights into 34 bytes: 2-byte fp16
 * scale followed by 32 int8 weights. Uses 32-lane workgroups and 8 quads per
 * block with coalesced 32-bit storage loads.
 */
export function buildQ8_0MatvecShader(
  features: ShaderFeatureFlags = {},
): string {
  const header = buildShaderHeader(features)
  const entryParams = buildMatvecEntryParams(features)
  const reduceBlock = buildWorkgroupReduce(features)
  return `${header}struct Uniforms {
  rows: u32,
  cols: u32,
  row_offset: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Uniforms;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> input_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> shared_acc: array<f32, ${MATVEC_WORKGROUP_SIZE}>;

${WORD_READ_HELPERS}

@compute @workgroup_size(${MATVEC_WORKGROUP_SIZE})
fn main(
${entryParams}
) {
  let row = wg_id.x;
  if (row >= params.rows) { return; }
  let lid = local_id.x;
  let blocks_per_row = params.cols / 32u;
  let total_quads = blocks_per_row * 8u;
  let row_base = row * blocks_per_row * 34u;

  var acc: f32 = 0.0;
  var q_idx = lid;
  loop {
    if (q_idx >= total_quads) { break; }
    let b = q_idx >> 3u;
    let quad = q_idx & 7u;
    let block_off = row_base + b * 34u;
    let scale = read_f16(block_off);
    let col_base = b * 32u + quad * 4u;
    let qs_w = i32(read_u32_aligned2(block_off + 2u + quad * 4u));
    let block_sum =
      f32(extractBits(qs_w, 0u, 8u)) * input_vec[col_base + 0u]
      + f32(extractBits(qs_w, 8u, 8u)) * input_vec[col_base + 1u]
      + f32(extractBits(qs_w, 16u, 8u)) * input_vec[col_base + 2u]
      + f32(extractBits(qs_w, 24u, 8u)) * input_vec[col_base + 3u];
    acc = acc + scale * block_sum;
    q_idx = q_idx + ${MATVEC_WORKGROUP_SIZE}u;
  }

${reduceBlock}
}
`
}

/**
 * Generates the fused `Q4_0` dequantize + matrix-vector multiply WGSL shader
 * (preserved for optional Gemma 4 models; tree-shaken when unused). Uses
 * 32-lane workgroups and 4 quads per block with coalesced 32-bit storage loads.
 */
export function buildQ4_0MatvecShader(
  features: ShaderFeatureFlags = {},
): string {
  const header = buildShaderHeader(features)
  const entryParams = buildMatvecEntryParams(features)
  const reduceBlock = buildWorkgroupReduce(features)
  return `${header}struct Uniforms {
  rows: u32,
  cols: u32,
  row_offset: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Uniforms;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> input_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> shared_acc: array<f32, ${MATVEC_WORKGROUP_SIZE}>;

${WORD_READ_HELPERS}

@compute @workgroup_size(${MATVEC_WORKGROUP_SIZE})
fn main(
${entryParams}
) {
  let row = wg_id.x;
  if (row >= params.rows) { return; }
  let lid = local_id.x;
  let blocks_per_row = params.cols / 32u;
  let total_quads = blocks_per_row * 4u;
  let row_base = row * blocks_per_row * 18u;

  var acc: f32 = 0.0;
  var q_idx = lid;
  loop {
    if (q_idx >= total_quads) { break; }
    let b = q_idx >> 2u;
    let quad = q_idx & 3u;
    let block_off = row_base + b * 18u;
    let scale = read_f16(block_off);
    let col_base = b * 32u + quad * 4u;
    let qs_w = read_u32_aligned2(block_off + 2u + quad * 4u);
    var block_sum: f32 = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
      let packed = (qs_w >> (k * 8u)) & 0xffu;
      let q0 = f32(i32(packed & 0xfu) - 8);
      let q1 = f32(i32(packed >> 4u) - 8);
      block_sum = block_sum
        + q0 * input_vec[col_base + k]
        + q1 * input_vec[col_base + 16u + k];
    }
    acc = acc + scale * block_sum;
    q_idx = q_idx + ${MATVEC_WORKGROUP_SIZE}u;
  }

${reduceBlock}
}
`
}

/**
 * Generates the RMSNorm WGSL shader (`x * rsqrt(mean(x^2) + eps) * (w +
 * bias)`).
 */
export function buildRmsNormShader(): string {
  return `struct NormUniforms {
  dim: u32,
  eps: f32,
  add_one: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: NormUniforms;
@group(0) @binding(1) var<storage, read> input_vec: array<f32>;
@group(0) @binding(2) var<storage, read> weight_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> sq_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) local_id: vec3<u32>) {
  let lid = local_id.x;
  var acc: f32 = 0.0;
  var i = lid;
  loop {
    if (i >= params.dim) { break; }
    let v = input_vec[i];
    acc = acc + v * v;
    i = i + 256u;
  }
  sq_sum[lid] = acc;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride) {
      sq_sum[lid] = sq_sum[lid] + sq_sum[lid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  let inv_rms = inverseSqrt(sq_sum[0] / f32(params.dim) + params.eps);
  let bias = select(0.0, 1.0, params.add_one != 0u);
  i = lid;
  loop {
    if (i >= params.dim) { break; }
    output[i] = input_vec[i] * inv_rms * (weight_vec[i] + bias);
    i = i + 256u;
  }
}
`
}

/**
 * Generates the fused SwiGLU activation WGSL shader (`silu(gate) * up`) used
 * by Qwen3.5 feed-forward layers.
 */
export function buildSwiGluShader(): string {
  return `struct ActUniforms {
  len: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: ActUniforms;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.len) { return; }
  let x = gate[i];
  let silu = x / (1.0 + exp(-x));
  output[i] = silu * up[i];
}
`
}

/**
 * Generates the fused GeGLU activation WGSL shader (`gelu_tanh(gate) * up`)
 * preserved for optional Gemma 4 models.
 */
export function buildGeGluShader(): string {
  return `struct ActUniforms {
  len: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: ActUniforms;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.len) { return; }
  let x = gate[i];
  let inner = 0.7978845608 * (x + 0.044715 * x * x * x);
  let gelu = 0.5 * x * (1.0 + tanh(inner));
  output[i] = gelu * up[i];
}
`
}

/**
 * Generates the causal depthwise conv1d (`k = 4`) + SiLU WGSL shader used by
 * Qwen3.5 Gated DeltaNet linear-attention layers.
 */
export function buildConv1dSiluShader(): string {
  return `struct ConvUniforms {
  channels: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: ConvUniforms;
@group(0) @binding(1) var<storage, read> cur_in: array<f32>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> conv_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let ch = gid.x;
  if (ch >= params.channels) { return; }
  let s0 = conv_state[ch];
  let s1 = conv_state[params.channels + ch];
  let s2 = conv_state[2u * params.channels + ch];
  let cur = cur_in[ch];
  let w_off = ch * 4u;
  let sum = s0 * conv_w[w_off] + s1 * conv_w[w_off + 1u] + s2 * conv_w[w_off + 2u] + cur * conv_w[w_off + 3u];
  conv_state[ch] = s1;
  conv_state[params.channels + ch] = s2;
  conv_state[2u * params.channels + ch] = cur;
  output[ch] = sum / (1.0 + exp(-sum));
}
`
}

/**
 * Generates the Gated DeltaNet recurrent state update + gated RMSNorm WGSL
 * shader (32 value heads, `kh = h % 16`, state matrix `128 x 128` per head).
 */
export function buildDeltaNetShader(): string {
  return `struct DeltaNetUniforms {
  n_k_heads: u32,
  n_v_heads: u32,
  state_dim: u32,
  eps: f32,
  scale: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: DeltaNetUniforms;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> z_gate: array<f32>;
@group(0) @binding(3) var<storage, read> beta_gexp: array<f32>;
@group(0) @binding(4) var<storage, read> norm_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> state_mat: array<f32>;
@group(0) @binding(6) var<storage, read_write> output: array<f32>;

var<workgroup> out_head: array<f32, 128>;
var<workgroup> sq_scratch: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let h = wg_id.x;
  let j = lid.x;
  if (h >= params.n_v_heads) { return; }
  let in_bounds = j < params.state_dim;
  let kh = h % params.n_k_heads;
  let key_dim = params.n_k_heads * params.state_dim;
  let q_off = kh * params.state_dim;
  let k_off = key_dim + kh * params.state_dim;
  let v_off = 2u * key_dim + h * params.state_dim;
  let beta = beta_gexp[h];
  let g_exp = beta_gexp[params.n_v_heads + h];

  var v_scaled: f32 = 0.0;
  if (in_bounds) {
    let row_base = (h * params.state_dim + j) * params.state_dim;
    var pred: f32 = 0.0;
    for (var i = 0u; i < params.state_dim; i = i + 1u) {
      let s = state_mat[row_base + i] * g_exp;
      state_mat[row_base + i] = s;
      pred = pred + s * qkv[k_off + i];
    }
    let delta_j = (qkv[v_off + j] - pred) * beta;
    var out_j: f32 = 0.0;
    for (var i = 0u; i < params.state_dim; i = i + 1u) {
      let s = state_mat[row_base + i] + delta_j * qkv[k_off + i];
      state_mat[row_base + i] = s;
      out_j = out_j + s * qkv[q_off + i];
    }
    v_scaled = out_j * params.scale;
  }
  out_head[j] = v_scaled;
  sq_scratch[j] = v_scaled * v_scaled;
  workgroupBarrier();
  var stride = 64u;
  loop {
    if (stride == 0u) { break; }
    if (j < stride) {
      sq_scratch[j] = sq_scratch[j] + sq_scratch[j + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (in_bounds) {
    let inv_rms = inverseSqrt(sq_scratch[0] / f32(params.state_dim) + params.eps);
    let z = z_gate[h * params.state_dim + j];
    let silu_z = z / (1.0 + exp(-z));
    output[h * params.state_dim + j] = out_head[j] * inv_rms * norm_w[j] * silu_z;
  }
}
`
}

/**
 * Generates the Rotary Position Embedding (RoPE) WGSL shader supporting partial
 * NeoX rotation (`rope_dim <= head_dim`, e.g. 64/256 for Qwen3.5) and full
 * RoPE.
 */
export function buildRopeShader(): string {
  return `struct RopeUniforms {
  head_dim: u32,
  num_heads: u32,
  position: u32,
  rope_dim: u32,
  theta: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: RopeUniforms;
@group(0) @binding(1) var<storage, read_write> tensor: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let rot_dim = select(params.head_dim, params.rope_dim, params.rope_dim > 0u);
  let half_dim = rot_dim / 2u;
  let total_pairs = params.num_heads * half_dim;
  let idx = gid.x;
  if (idx >= total_pairs) { return; }
  let head = idx / half_dim;
  let pair = idx % half_dim;
  let freq = 1.0 / pow(params.theta, f32(2u * pair) / f32(rot_dim));
  let angle = f32(params.position) * freq;
  let c = cos(angle);
  let s = sin(angle);
  let base = head * params.head_dim;
  let x0 = tensor[base + pair];
  let x1 = tensor[base + pair + half_dim];
  tensor[base + pair] = x0 * c - x1 * s;
  tensor[base + pair + half_dim] = x0 * s + x1 * c;
}
`
}

/**
 * Generates the cooperative shared-memory causal Grouped-Query Attention (GQA)
 * WGSL shader supporting optional output sigmoid gating (Qwen3.5) and
 * sliding-window masking. All 64 lanes collaborate on a single `q · k`
 * reduction per token via workgroup memory + online softmax rescaling,
 * eliminating redundant `q · k` recomputes at `head_dim = 256` / `512`.
 */
export function buildAttentionShader(): string {
  return `struct AttnUniforms {
  num_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,
  seq_len: u32,
  window_size: u32,
  scale: f32,
  use_gate: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> params: AttnUniforms;
@group(0) @binding(1) var<storage, read> q_vec: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read> gate_vec: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

var<workgroup> shared_dot: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let head = wg_id.x;
  if (head >= params.num_heads) { return; }
  let lid = local_id.x;
  let kv_group = params.num_heads / params.num_kv_heads;
  let kv_head = head / kv_group;
  let q_base = head * params.head_dim;
  let start_pos = select(0u, params.seq_len - params.window_size, params.window_size > 0u && params.seq_len > params.window_size);

  var q_tile: array<f32, 8>;
  for (var s = 0u; s < 8u; s = s + 1u) {
    let d = s * 64u + lid;
    if (d < params.head_dim) {
      q_tile[s] = q_vec[q_base + d];
    } else {
      q_tile[s] = 0.0;
    }
  }

  for (var d_block = 0u; d_block < params.head_dim; d_block = d_block + 512u) {
    var acc_tile: array<f32, 8>;
    for (var s = 0u; s < 8u; s = s + 1u) {
      acc_tile[s] = 0.0;
    }
    var max_score: f32 = 0.0;
    var sum_exp: f32 = 0.0;

    for (var t = start_pos; t < params.seq_len; t = t + 1u) {
      let k_base = (t * params.num_kv_heads + kv_head) * params.head_dim;
      var partial: f32 = 0.0;
      for (var s = 0u; s < 8u; s = s + 1u) {
        let d = s * 64u + lid;
        if (d < params.head_dim) {
          partial = partial + q_tile[s] * k_cache[k_base + d];
        }
      }
      for (var d = 512u + lid; d < params.head_dim; d = d + 64u) {
        partial = partial + q_vec[q_base + d] * k_cache[k_base + d];
      }
      shared_dot[lid] = partial;
      workgroupBarrier();
      var stride = 32u;
      loop {
        if (stride == 0u) { break; }
        if (lid < stride) {
          shared_dot[lid] = shared_dot[lid] + shared_dot[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
      }
      let score = shared_dot[0] * params.scale;
      workgroupBarrier();

      let is_first = (t == start_pos);
      let new_max = select(max(max_score, score), score, is_first);
      let rescale = select(exp(min(max_score - new_max, 0.0)), 0.0, is_first);
      let w = exp(score - new_max);
      sum_exp = sum_exp * rescale + w;
      max_score = new_max;

      for (var s = 0u; s < 8u; s = s + 1u) {
        let d = d_block + s * 64u + lid;
        if (d < params.head_dim) {
          acc_tile[s] = acc_tile[s] * rescale + w * v_cache[k_base + d];
        }
      }
    }

    let inv_sum = 1.0 / max(sum_exp, 1e-12);
    for (var s = 0u; s < 8u; s = s + 1u) {
      let d = d_block + s * 64u + lid;
      if (d < params.head_dim) {
        var val = acc_tile[s] * inv_sum;
        if (params.use_gate != 0u) {
          let g = gate_vec[q_base + d];
          val = val / (1.0 + exp(-g));
        }
        output[q_base + d] = val;
      }
    }
  }
}
`
}

/**
 * Generates the elementwise residual addition WGSL shader (`out[i] = a[i] +
 * b[i]`).
 */
export function buildResidualAddShader(): string {
  return `struct VecUniforms {
  len: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: VecUniforms;
@group(0) @binding(1) var<storage, read> lhs: array<f32>;
@group(0) @binding(2) var<storage, read> rhs: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.len) { return; }
  output[i] = lhs[i] + rhs[i];
}
`
}

/**
 * Generates the GPU-side parallel argmax WGSL shader over vocab logits.
 */
export function buildArgmaxShader(): string {
  return `struct ArgmaxUniforms {
  vocab_size: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
}

@group(0) @binding(0) var<uniform> params: ArgmaxUniforms;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> best_token: array<u32>;

var<workgroup> wg_val: array<f32, 256>;
var<workgroup> wg_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) local_id: vec3<u32>) {
  let lid = local_id.x;
  var best_v: f32 = -1e30;
  var best_i: u32 = 0u;
  var i = lid;
  loop {
    if (i >= params.vocab_size) { break; }
    let v = logits[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
    i = i + 256u;
  }
  wg_val[lid] = best_v;
  wg_idx[lid] = best_i;
  workgroupBarrier();
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (lid < stride && wg_val[lid + stride] > wg_val[lid]) {
      wg_val[lid] = wg_val[lid + stride];
      wg_idx[lid] = wg_idx[lid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (lid == 0u) {
    best_token[0] = wg_idx[0];
  }
}
`
}
