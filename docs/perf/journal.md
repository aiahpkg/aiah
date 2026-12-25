# Performance journal

## Shared package chunks

Node and CLI builds now share common chunks while keeping public entry paths the same. That removes duplicate built code, while single imports load about the same amount of code.

| Emitted JavaScript |  Before |  After | Reduction |
| ------------------ | ------: | -----: | --------: |
| Raw                | 10.37MB | 8.93MB |     13.8% |
| gzip               |  2.14MB | 1.85MB |     13.6% |
| Brotli             |  1.29MB | 1.05MB |     18.2% |

Totals cover every emitted JS file, including the optional browser benchmark. Compressed totals sum files compressed one by one, not an npm tarball or installed deps. See the [baseline](../../bench/results/footprint-before.json) (`fdec47e`) and [current report](../../bench/results/footprint.json) for static and dynamic import graphs.

We tried externalizing `@sinclair/typebox/value`. It saved bytes on disk but made imports slower, so we dropped it. See its [size report](../../bench/results/footprint-external-value.json) and [import samples](../../bench/results/imports-external-value.json).

The kept build's [import samples](../../bench/results/imports.json) ran 7 paired fresh Node processes per entry, including deps, and measured heap after GC. Background work ran on the machine, so this does not prove faster startup. Retained heap rose by about 90KB for Node and 18KB for browser.

## Parser payload

The optional browser benchmark embeds about 6.3MB of parser code and base64 data inside a ~6.7MB entry. The regular browser entry does not include it. The [encoding comparison](../../bench/results/parser-encoding.json) compares the same WebAssembly bytes in two forms:

| Parser representation |    Raw |   gzip | Brotli |
| --------------------- | -----: | -----: | -----: |
| Binary WebAssembly    | 4.72MB |  777KB |  400KB |
| Base64                | 6.29MB | 1.31MB |  602KB |

Shipping a separate `.wasm` file could save ~530KB gzip or ~202KB Brotli before loader changes. That stays a future option because the parser currently starts synchronously and would need an async init step. This test only measured byte size, not download time, startup, or memory.

## Filesystem compression

Copy tests show optional APFS cache compression can save disk space. It does not make inference faster.

| Copied file              | Allocated space saved | Compression time |
| ------------------------ | --------------------: | ---------------: |
| Gemma weights            |  10.53%, about 249MiB |           51.44s |
| Classifier weights       |   17.97%, about 22MiB |            1.14s |
| Chrome Framework         |  53.26%, about 266MiB |            7.36s |
| Three JavaScript entries |       69.72% combined |       6–8ms each |

Every copy matched its source SHA-256, and original files were not touched. Large tests used Node 24.10.0; JS and copy tests also used Node 26.8.1. See the [storage report](../../bench/results/storage.json) for addon hash, commits, hardware, and limits. Its JS input came from `8999883`.

The tested native addon was older than the `decmpfs` source we inspected. Header checks saw LZVN for small streams and LZFSE above 64MiB. Full-file outputs were deleted before checking headers, so their exact codec is not claimed here.

On the tested Node builds, `COPYFILE_FICLONE` dropped APFS compression while `cp -c` kept it. Cache exports can keep compression that already exists. Auto-compression stays optional because it adds a native dep and slow write time. The native binary packer does not fit importable JS files.

## Early streaming output

The stream helper used to wait for all chunks before calling the early-field callback. Now it checks each chunk and fires the callback once the target field is valid. It also releases reader locks and stops fast on cancel.

Tests hold a stream open to prove the callback fires before completion, and test cancel races between promise resolve and read. This improves library delivery time, not model token speed. The Chrome bridge forwards aborts to native calls and cleans up readers and controllers.

## Persistent conversation context

<details>
<summary>Native prototype measurements</summary>

In direct Chrome tests across 5 three-turn pairs, both modes recalled the project code on every follow-up. Exact format passed 10/10 on persistent sessions and 9/10 on fresh replays.

| Follow-up measurement                | Fresh replay | Persistent session |
| ------------------------------------ | -----------: | -----------------: |
| Median complete response             |      1,052ms |              439ms |
| Median first output, including setup |        941ms |              347ms |
| Median session setup                 |        645ms |                0ms |
| Median first chunk after prompting   |        308ms |              347ms |

Each mode had 10 follow-ups (setup turns excluded from the table). See the [context report](../../bench/results/context.json). Chrome 153 ran Gemma 4 on an Apple M3 Max (9,216-token native window, ~1,024 used). Other local tasks ran too, so treat these numbers as directional.

Skipping session setup gave the real end-to-end gain; token generation itself was not consistently faster. The [public conversation API](../conversation/practices.md) adds history bounds, recovery, replay, and cleanup on top, and is timed separately below.

</details>

The public API passes deterministic native and replay tests plus packed browser and Node checks. In 5 live pairs through `aiah/node`, all 20 follow-ups recalled the project code. Exact format passed 8/10 persistent turns and 10/10 fresh turns (the other 2 added extra prose or punctuation around the right code).

| Public API follow-up measurement | Fresh replay | Persistent session |
| -------------------------------- | -----------: | -----------------: |
| Median complete response         |        919ms |              423ms |
| Median first output              |        850ms |              328ms |
| Median submitted text            |  4,415 chars |           28 chars |

Each mode had 10 follow-ups on Chrome 153 with Gemma 4 on an Apple M3 Max ([public API context report](../../bench/results/conversation.json)). Persistent sessions cut median reply time by 54% and sent 99% less text after turn 1.

`aiah setup` prepared the profile, downloaded the component, verified Gemma 4, and closed Chrome in 7.0s once the model was on disk. Repo setup checks for at least 22GiB of free space before launching Chrome; free space by hand if below that floor. Library callers get the same check via a `reclaimStorage` callback so Aiah never guesses what app data to delete.

See the [API footprint report](../../bench/results/footprint-conversation.json) for the size of the added conversation and lockstep code.

## Full and sparse lockstep evaluation

Generated patches now include context lines and proper final-newline markers. Integration tests apply them with Git on full and partial files. The scorer parses the changed code and checks both the exported value and an active regression test. Minor formatting and import alias diffs pass; invalid code, dead tests, or wrong values fail.

The [live comparison](../../bench/results/lockstep.json) used the 6 original cases on Gemma 4. Using one shared prompt example cut first-try input by ~20%: from 7,316 to 5,840 chars (full) and 7,332 to 5,856 chars (sparse).

| Materialization | Passed | Attempts | Mean response time |
| --------------- | -----: | -------: | -----------------: |
| Full            |    3/3 |        3 |            2,194ms |
| Sparse          |    3/3 |        3 |            2,197ms |

The [confirmation run](../../bench/results/lockstep-confirmation.json) also passed 6/6 with a 30s per-call cap on Gemma 4. An earlier run stopped after 4 passes when the provider hit its output cap; the runner now logs thrown errors as failures and keeps going. A restored-cache run got 5/6 with no recognized model name and is excluded.

These tests check small value updates, not brand-new upstream ports. An earlier two-example run got 4/6 and needed retries. Because prompt size and run time both changed, this does not prove a timing gain by itself. Preloading stays rejected; normal tasks use fresh isolated sessions.

## Verification

Coverage hit 99.42% executable lines and 99.80% direct types across 1,585 passing tests (2 optional conformance tests skipped). Offline upstream conformance finished with 5 passes, 75 expected failures, and 0 unexpected failures. The repo requires at least 99% executable line coverage. Build, types, packed browser/Node checks, and lint all passed. The public API has 68 behavior tests, plus Chrome tests for cancel, late replies, overflow, and storage guards, and mock tests for recovery and cleanup errors. No coverage exclusions were added. Live model scores remain separate from deterministic checks.
