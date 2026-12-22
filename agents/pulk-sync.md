# Pulk sync

Pulk manages repository commands and shared quality configuration. See
[`../.config/repository-commands.md`](../.config/repository-commands.md) and
`.pulk/config.json` before changing that tooling.

To refresh generated Pulk files from a neighboring `pulk` checkout, preview
the plan first:

```sh
node scripts/pulk.mts plan
node scripts/pulk.mts inline repository/commands --dry-run
```

Apply the reviewed update with:

```sh
node scripts/pulk.mts inline repository/commands --apply
pnpm install
pnpm run check
```

## Formatter & Linter Guardrails

- **Never run `oxfmt` on C/C++/asm/patch files** (especially `.inc` files, which `oxfmt` misparses as markup). Always prefer `pnpm run format` / `pnpm run format:check` (scoped by `.config/repository-commands.json` to JS/TS/JSON/MD/YAML/CSS/HTML) over bare `oxfmt .`.
- Keep `ignorePatterns` intact in `.oxfmtrc.json` (`*.c`, `*.h`, `*.cc`, `*.cpp`, `*.cxx`, `*.hh`, `*.hpp`, `*.inc`, `*.s`, `*.S`, `patches/**`, `.config/**`, `.pulk/**`) and `.oxlintrc.json` (`.config/**`, `.pulk/**`, `patches/**`) after any Pulk sync.

## Ecosystem-Gated Publish & Release Workflows

- Pulk provides `workflow/publish-npm`, `workflow/publish-cargo`, `workflow/publish-brew`, and `workflow/release-github`.
- `workflow/publish-npm` is gated to repositories with at least one publishable `package.json` (`private !== true`), and `workflow/publish-cargo` is gated to Cargo repositories (`Cargo.toml` with `[package]` and without `publish = false`). Non-Cargo repos like `aiah` cannot adopt `workflow/publish-cargo`.
