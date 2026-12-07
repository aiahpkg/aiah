# Metal weights and OCI coupling

The bare-metal Qwen3.5-4B guest ships pre-packed `mtp.bin` (`98.98 MB`) as
uncompressed GHCR OCI Layer 2 (`application/vnd.oci.image.layer.v1.tar`)
alongside `aiah-metal.elf` (Layer 0) and `aiah-metal-tokenizer` (Layer 1).

## Required workflow when weights change

Whenever `scripts/smolmaxxing/model.pin` or `scripts/smolmaxxing/mtp.pin` is
updated, you **must**:

1. Dispatch the `Boot Gemma on metal` workflow with `sweep=publish-metal` so
   `release.mts` repacks `mtp.bin` from the pinned BF16 shards and
   `publish-oci.mts` publishes a new GHCR manifest with updated Layer 0
   (`model.sha256`, `mtp.sha256`, `mtp.pin.sha256`) and Layer 2 (`mtp.bin`).
2. Update `scripts/boot/metal/guest.pin` with the emitted 6-field pin line:
   `ghcr.io/<repo>@sha256:<manifest> <elf> <model> <tokenizer> <mtp> <mtp_pin>`.
3. Verify the runtime pull before merging.

## Code-as-law enforcement

Do not attempt to reuse a stale GHCR Layer 2 `mtp.bin` after changing either
weight pin:

- `scripts/boot/metal/publish-oci.mts` requires `mtp.bin` (`MTP1` magic) and
  `mtp.pin.sha256` by default (unless `--no-mtp`), embeds `mtp.sha256` and
  `mtp.pin.sha256` in Layer 0 and OCI manifest annotations, and emits the
  6-field `guest.pin`.
- `scripts/boot/metal/stage.mts` exports `verifyWeightPinCoupling()`, which
  throws `PinCouplingError` if `model.pin` or `mtp.pin` diverges from
  `scripts/boot/metal/guest.pin`.
- `scripts/boot/metal/guest.mts` calls `verifyWeightPinCoupling()` before
  staging and verifies Layer 0 `mtp.pin.sha256` content and Layer 2 `mtp.bin`
  SHA-256 on pull.
