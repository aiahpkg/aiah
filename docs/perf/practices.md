# Performance practices

Measure bundle bytes, disk space, setup time, and reply speed separately. Each number answers a different question about `@aiah/core`.

## Measure the package

```sh
pnpm run perf:footprint --output bench/results/footprint.json
pnpm run build
pnpm run check:package
```

`perf:footprint` builds in memory and does not touch `dist/`. It records raw bytes, gzip level 9, and Brotli level 11. It follows static imports and lists dynamic chunks separately. Compare the full import graph for each entry—the small CLI entry pulls in shared chunks too.

External runtime deps still cost bytes in apps. `@aiah/core` declares `@sinclair/typebox` and bundles its value helpers because externalizing them slowed imports. The optional browser benchmark includes the JS parser it needs; those bytes never ship in the main browser entry.

## Measure local model behavior

Start the pinned Gemma GGUF on `llama-server`, then run the benchmarks against localhost:

```sh
pnpm run bench --backend=llama-server --json
pnpm run bench --scenario=lockstep --backend=llama-server --json
```

Lockstep tests cover both full and sparse checkouts. Always record the model name, runtime version, and machine with your numbers. See the [performance journal](journal.md) for past runs.

## Measure disk compression

Test `decmpfs` only on temp copies under `os.tmpdir()`. Record logical and on-disk bytes before and after, and check the full SHA-256. Use the streaming writer for big files so you do not buffer the whole file in RAM. Delete only your temp copies afterward.

Filesystem compression shrinks disk usage, not JS input bytes or tensor RAM size. Record the filesystem, addon hash, and runtime version. File copies can strip compression, so check the copied file instead of assuming a clone flag kept it.

## Check an improvement

Run affected tests first. Then run typecheck, build, package checks, and the full test suite. Do not run checks while timing a model—they fight for CPU and RAM. Record power state and machine load, and alternate runs on the same model. Log rejected ideas in the [journal](journal.md) so nobody retries them without new data.
