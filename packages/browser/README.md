# 🐦‍🔥 @aiah/browser

<picture><img src="assets/coverage.svg?v=fb3fc4a96186" height="20" alt="Source line coverage" /></picture>

Browser-safe [`@aiah/core`](../../README.md) bundle with zero Node built-ins and a chunked WebGPU + OPFS Gemma streaming backend (`createWebGpuBackend`).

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

- Streams GGUF weights in `32–256 MiB` SHA-256-verified chunks cached in OPFS.
- Slices tensors to `maxStorageBufferBindingSize` and keeps `per_layer_token_embd` in OPFS.
- Zero-WASM GGUF SentencePiece tokenizer and WGSL `Q4_0` shaders (`shader-f16`/`subgroups` + `f32`).
