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
