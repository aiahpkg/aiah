# Aiah repository guidance

Vowen manages repository commands and shared quality configuration. See
[`.config/repository-commands.md`](.config/repository-commands.md) and
`.vowen/config.json` before changing that tooling.

To refresh generated Vowen files from a neighboring `vowen` checkout, preview
the plan first:

```sh
node scripts/repo/vowen.mts plan
node scripts/repo/vowen.mts inline repository/commands --dry-run
```

Apply the reviewed update with:

```sh
node scripts/repo/vowen.mts inline repository/commands --apply
pnpm install
pnpm run check
```

Use pnpm from the repository root. Public API changes should update the
matching files under `src/`, `docs/`, and `test/` together. Keep backend names
for backend internals and use Aiah names for public exports, CLI commands,
environment variables, and user-facing documentation.

When planning dependency updates, pass package names from the repository's
pnpm `patchedDependencies` map to `weekly-update`. A matching eligible update
must prompt a review of the patch against the target version: refresh the patch
if the workaround is still needed, or remove it once the unpatched version
satisfies its compatibility contract. Never assume a version bump keeps a patch
valid or necessary.

Check the documented compatibility contract as well as current consumers.
For brace-expansion, retain the default alias in both module formats until an
unpatched candidate provides it. Verify a frozen install and repository checks.
