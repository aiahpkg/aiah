# Dependencies and patches

When you plan updates, pass every package in `patchedDependencies` to `weekly-update`. Check the patch against each new version. Refresh the patch if we still need it, or drop it if upstream fixed the issue. Never assume a patch still works after a bump.

Check both the written contract and real callers. For `brace-expansion`, keep the `default` export in both CJS and ESM until upstream ships it. Run a frozen install and full repo checks before merging.
