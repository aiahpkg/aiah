# Dependencies and patches

When planning dependency updates, pass package names from the repository's
pnpm `patchedDependencies` map to `weekly-update`. A matching eligible update
must prompt a review of the patch against the target version: refresh the patch
if the workaround is still needed, or remove it once the unpatched version
satisfies its compatibility contract. Never assume a version bump keeps a patch
valid or necessary.

Check the documented compatibility contract as well as current consumers.
For brace-expansion, retain the default alias in both module formats until an
unpatched candidate provides it. Verify a frozen install and repository checks.
