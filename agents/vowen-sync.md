# Vowen sync

Vowen manages repository commands and shared quality configuration. See
[`../.config/repository-commands.md`](../.config/repository-commands.md) and
`.vowen/config.json` before changing that tooling.

To refresh generated Vowen files from a neighboring `vowen` checkout, preview
the plan first:

```sh
node scripts/vowen.mts plan
node scripts/vowen.mts inline repository/commands --dry-run
```

Apply the reviewed update with:

```sh
node scripts/vowen.mts inline repository/commands --apply
pnpm install
pnpm run check
```

## Formatter & Linter Guardrails

- **Never run `oxfmt` on C/C++/asm/patch files** (especially `.inc` files, which `oxfmt` misparses as markup). Always prefer `pnpm run format` / `pnpm run format:check` (scoped by `.config/repository-commands.json` to JS/TS/JSON/MD/YAML/CSS/HTML) over bare `oxfmt .`.
- Keep `ignorePatterns` intact in `.oxfmtrc.json` (`*.c`, `*.h`, `*.cc`, `*.cpp`, `*.cxx`, `*.hh`, `*.hpp`, `*.inc`, `*.s`, `*.S`, `patches/**`, `.config/**`, `.vowen/**`) and `.oxlintrc.json` (`.config/**`, `.vowen/**`, `patches/**`) after any Vowen sync.
