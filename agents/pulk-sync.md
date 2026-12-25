# Pulk sync

Pulk manages repo commands and shared check rules. Read [`../.config/repository-commands.md`](../.config/repository-commands.md) and `.pulk/config.json` before changing them.

Preview updates from a nearby `pulk` checkout first:

```sh
node scripts/pulk.mts plan
node scripts/pulk.mts inline repository/commands --dry-run
```

Apply the reviewed update:

```sh
node scripts/pulk.mts inline repository/commands --apply
pnpm install
pnpm run check
```

## Format & lint guards

- **Never run `oxfmt` on C/C++/asm/patch files** (especially `.inc` files, which `oxfmt` misreads as markup). Always use `pnpm run format` or `pnpm run format:check` instead of bare `oxfmt .`.
- Keep `ignorePatterns` intact in `.oxfmtrc.json` (`*.c`, `*.h`, `*.cc`, `*.cpp`, `*.cxx`, `*.hh`, `*.hpp`, `*.inc`, `*.s`, `*.S`, `patches/**`, `.config/**`, `.pulk/**`) and `.oxlintrc.json` (`.config/**`, `.pulk/**`, `patches/**`) after any Pulk sync.

## Ecosystem-gated workflows

- Pulk ships `workflow/publish-npm`, `workflow/publish-cargo`, `workflow/publish-brew`, and `workflow/release-github`.
- `workflow/publish-npm` needs at least one public `package.json` (`private !== true`).
- `workflow/publish-cargo` needs a publishable `Cargo.toml` (`[package]`, without `publish = false`). Non-Cargo repos like `aiah` cannot use it.
