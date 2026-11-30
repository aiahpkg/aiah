/**
 * @file WGSL compute shaders for running Gemma 4 E2B (`Q4_0`) on WebGPU.
 *   Mirrors the verified math in `scripts/boot/metal/gemma.c` with feature
 *   gating for `shader-f16` and `subgroups` (falling back cleanly to `f32`
 *   workgroup reductions on adapters without optional extensions).
 */

export interface ShaderFeatureFlags {
  readonly useF16?: boolean | undefined
  readonly useSubgroups?: boolean | undefined
}

/**
 * Generates the fused `Q4_0` dequantize + matrix-vector multiply WGSL shader.
 * Each `Q4_0` block packs 32 int4 weights into 18 bytes: 2-byte IEEE 754 f16
 * scale followed by 16 bytes of low/high nibbles (centered by subtracting 8).
 */
export function buildQ4_0MatvecShader(
  features: ShaderFeatureFlags = {},
): string {
  const directives: string[] = []
  if (features.useF16) {
    directives.push('enable f16;')
  }
  if (features.useSubgroups) {
    directives.push('enable subgroups;')
  }
  const header = directives.length > 0 ? `${directives.join('\n')}\n\n` : ''
  const reduceBlock = features.useSubgroups
    ? `  var sum = subgroupAdd(acc);
  if (lid == 0u) {
    output[row] = sum;
  }`
    : `  shared_acc[lid] = acc;
  workgroupBarrier();
  var stride = 128u;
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

var<workgroup> shared_acc: array<f32, 256>;

fn read_u8(byte_offset: u32) -> u32 {
  let word = weights_u32[byte_offset >> 2u];
  return (word >> ((byte_offset & 3u) * 8u)) & 0xffu;
}

fn read_f16(byte_offset: u32) -> f32 {
  let lo = read_u8(byte_offset);
  let hi = read_u8(byte_offset + 1u);
  let bits = lo | (hi << 8u);
  return unpack2x16float(bits).x;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let row = wg_id.x;
  if (row >= params.rows) { return; }
  let lid = local_id.x;
  let blocks_per_row = params.cols / 32u;
  let row_base = row * blocks_per_row * 18u;

  var acc: f32 = 0.0;
  var b = lid;
  loop {
    if (b >= blocks_per_row) { break; }
    let block_off = row_base + b * 18u;
    let scale = read_f16(block_off);
    let col_base = b * 32u;
    var block_sum: f32 = 0.0;
    for (var i = 0u; i < 16u; i = i + 1u) {
      let packed = read_u8(block_off + 2u + i);
      let q0 = f32(i32(packed & 0xfu) - 8);
      let q1 = f32(i32(packed >> 4u) - 8);
      block_sum = block_sum + q0 * input_vec[col_base + i] + q1 * input_vec[col_base + 16u + i];
    }
    acc = acc + scale * block_sum;
    b = b + 256u;
  }

${reduceBlock}
}
`
}

/**
 * Generates the Gemma RMSNorm WGSL shader (`x * rsqrt(mean(x^2) + eps) * (1 +
 * w)`).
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
 * Generates the fused GeGLU activation WGSL shader (`gelu_tanh(gate) * up`).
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
 * Generates the Rotary Position Embedding (RoPE) WGSL shader supporting both
 * sliding-window and global attention theta frequencies.
 */
export function buildRopeShader(): string {
  return `struct RopeUniforms {
  head_dim: u32,
  num_heads: u32,
  position: u32,
  theta: f32,
}

@group(0) @binding(0) var<uniform> params: RopeUniforms;
@group(0) @binding(1) var<storage, read_write> tensor: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let half_dim = params.head_dim / 2u;
  let total_pairs = params.num_heads * half_dim;
  let idx = gid.x;
  if (idx >= total_pairs) { return; }
  let head = idx / half_dim;
  let pair = idx % half_dim;
  let freq = 1.0 / pow(params.theta, f32(2u * pair) / f32(params.head_dim));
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
 * Generates the causal Grouped-Query Attention (GQA) WGSL shader with
 * sliding-window masking over pre-allocated KV-cache storage buffers.
 */
export function buildAttentionShader(): string {
  return `struct AttnUniforms {
  num_heads: u32,
  num_kv_heads: u32,
  head_dim: u32,
  seq_len: u32,
  window_size: u32,
  scale: f32,
  _p0: u32,
  _p1: u32,
}

@group(0) @binding(0) var<uniform> params: AttnUniforms;
@group(0) @binding(1) var<storage, read> q_vec: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let head = wg_id.x;
  let d = lid.x;
  if (head >= params.num_heads || d >= params.head_dim) { return; }
  let kv_group = params.num_heads / params.num_kv_heads;
  let kv_head = head / kv_group;
  let start_pos = select(0u, params.seq_len - params.window_size, params.window_size > 0u && params.seq_len > params.window_size);

  var max_score: f32 = -1e30;
  for (var t = start_pos; t < params.seq_len; t = t + 1u) {
    var dot: f32 = 0.0;
    let k_base = (t * params.num_kv_heads + kv_head) * params.head_dim;
    let q_base = head * params.head_dim;
    for (var i = 0u; i < params.head_dim; i = i + 1u) {
      dot = dot + q_vec[q_base + i] * k_cache[k_base + i];
    }
    let score = dot * params.scale;
    if (score > max_score) { max_score = score; }
  }

  var sum_exp: f32 = 0.0;
  var acc: f32 = 0.0;
  for (var t = start_pos; t < params.seq_len; t = t + 1u) {
    var dot: f32 = 0.0;
    let k_base = (t * params.num_kv_heads + kv_head) * params.head_dim;
    let q_base = head * params.head_dim;
    for (var i = 0u; i < params.head_dim; i = i + 1u) {
      dot = dot + q_vec[q_base + i] * k_cache[k_base + i];
    }
    let w = exp(dot * params.scale - max_score);
    sum_exp = sum_exp + w;
    acc = acc + w * v_cache[k_base + d];
  }
  output[head * params.head_dim + d] = acc / max(sum_exp, 1e-12);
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
