# Performance practices

Measure package bytes, allocated storage, session setup, and response time separately.
Each measurement answers a different question about `@aiah/core`.

## Measure the package

```sh
pnpm run perf:footprint --output bench/results/footprint.json
pnpm run build
pnpm run check:package
```

The footprint script generates bundles in memory. It does not replace `dist/`.
It records raw bytes, gzip at level 9, and Brotli at quality 11.
It follows static imports and reports additional dynamic chunks separately.
Use the complete import graph when comparing an entry. The small CLI entry also loads shared code.

Runtime dependencies remain part of the application cost even when they are external to the bundle.
The package declares `@sinclair/typebox`. The build keeps value helpers bundled because externalizing them increased measured import cost.
The optional browser benchmark includes the parser needed to check generated JavaScript.
Its bytes do not belong to the normal browser entry.

## Measure local model behavior

Start the pinned Gemma GGUF with `llama-server`, then run the evaluation
against the loopback endpoint.

```sh
pnpm run bench --backend=llama-server --json
pnpm run bench --scenario=lockstep --backend=llama-server --json
```

The lockstep cases cover full and sparse materialization. Keep model identity,
runtime version, and hardware with any comparison. The [performance journal](journal.md)
records earlier experiments.

## Measure disk compression

Use immutable copies in a directory under `os.tmpdir()` when evaluating `decmpfs`.
Record logical and allocated bytes before and after compression, and verify the complete output with SHA256.
Large files need the streaming writer to avoid an additional whole-file buffer.
Remove only the temporary copies after measurement.

Filesystem compression changes allocated disk space. It does not reduce JavaScript input bytes or the model's tensor size.
Record the filesystem, native addon hash, and runtime version with the result.
Copy operations can discard filesystem compression. Verify the destination rather than assuming a clone flag preserved it.

## Check an improvement

Run the affected tests first. Then run types, the build, package checks, and the full test suite.
Avoid running these checks during inference timing. They compete for CPU and memory.
Record the power source and machine state. Use repeated, interleaved comparisons on the same installed model.
Keep rejected experiments in the [journal](journal.md) so they do not become recommendations without new evidence.
