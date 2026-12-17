# 🐦‍🔥 @aiah/browser

<picture><img src="https://raw.githubusercontent.com/aiahpkg/aiah/HEAD/packages/browser/assets/coverage.svg?v=4b7ce6d0e5bf" height="20" alt="Coverage" /></picture>

Browser-safe [`@aiah/core`](../../README.md) bundle with zero Node built-ins and a chunked WebGPU + OPFS Qwen3.5-4B `Q6_K` streaming backend (`createWebGpuBackend`).

## Install

```sh
pnpm install @aiah/browser
```

## Usage

```ts
import { createAiahModel } from '@aiah/core'
import { createWebGpuBackend } from '@aiah/browser'

const backend = createWebGpuBackend({ chunkBytes: 32 * 1024 * 1024 })
const model = await createAiahModel({ backend })
const { raw } = await model.promptStreaming('Summarize WebGPU OPFS streaming.')
console.log(raw)
```

- Streams pinned Qwen3.5-4B `Q6_K` (`3.28 GiB`) GGUF weights in `32–256 MiB` SHA-256-verified chunks cached in OPFS.
- Slices tensors to `maxStorageBufferBindingSize`, supports bounded thinking (`≤256` tokens), and keeps optional Gemma 4 `per_layer_token_embd` in OPFS.
- Zero-WASM GGUF GPT-2 BPE (and SentencePiece) tokenizer and WGSL `Q6_K`/`Q8_0`/DeltaNet/SwiGLU shaders (plus tree-shakeable Gemma 4 `Q4_0`/GeGLU shaders, `shader-f16`/`subgroups` + `f32`).
