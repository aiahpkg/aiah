# Metal weights and OCI coupling

The bare-metal Qwen3.5-4B guest ships `mtp.bin` as uncompressed GHCR OCI Layer 2 (`application/vnd.oci.image.layer.v1.tar`). Layer 0 holds `aiah-metal.elf` and Layer 1 holds `aiah-metal-codec`.

Default `mtp.bin` is uniform `Q6_K` (`98.98 MB`). Opt-in `AIAH_METAL_MTP_QUANT` modes:

- `q4k_ffn` (`80.73 MB`): `Q4_K` FFN `gate/up/down` + `Q6_K` attention/fc (`q6k_mask=0x1f`)
- `q4km` (`78.70 MB`)
- `q4k` (`67.89 MB`)

## Steps when weights change

When you change `scripts/smolmaxxing/model.pin`, `scripts/smolmaxxing/mtp.pin`, or the default `mtp_quant`:

1. Run the `Boot Gemma on metal` workflow with `sweep=publish-metal` (and `mtp_quant=q6k|q4k_ffn|q4km|q4k` if needed). A non-default `mtp_quant` skips Layer 2 reuse and repacks `mtp.bin` via `aiah-mtp-pack`. `release.mts` repacks from pinned BF16 shards, and `publish-oci.mts` pushes a new GHCR manifest with fresh Layer 0 hashes (`model.sha256`, `mtp.sha256`, `mtp.pin.sha256`) and Layer 2 (`mtp.bin`).
2. Copy the new 6-field pin line into `scripts/boot/metal/guest.pin`:
   `ghcr.io/<repo>@sha256:<manifest> <elf> <model> <tokenizer> <mtp> <mtp_pin>`.
3. Test the runtime pull before merging.

## Built-in checks

Never reuse an old GHCR Layer 2 `mtp.bin` after changing a weight pin or MTP quant profile:

- `scripts/boot/metal/publish-oci.mts` requires `mtp.bin` (`MTP1` magic) and `mtp.pin.sha256` unless `--no-mtp` is set. It writes both hashes into Layer 0 and manifest tags, then prints the 6-field `guest.pin`.
- `scripts/boot/metal/stage.mts` exports `verifyWeightPinCoupling()` (throws `PinCouplingError` if `model.pin` or `mtp.pin` drifts from `guest.pin`) and `hasValidMtpBin()` (checks `MTP1` `weight_type`, `q6k_mask`, and `total_bytes` against `AIAH_METAL_MTP_QUANT`).
- `scripts/boot/metal/guest.mts` calls `verifyWeightPinCoupling()` before staging, checks Layer 0 `mtp.pin.sha256` and Layer 2 `mtp.bin` SHA-256 + `hasValidMtpBin()` on pull, and repacks with `aiah-mtp-pack` when a non-default `AIAH_METAL_MTP_QUANT` is requested.
